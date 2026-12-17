/* Bounded vote-table predictor with a per-expert online combiner, in C (plan.md WP-D).
 *
 * Same design as predictors/votes.py + predictors/combiner.py (default configuration), with two changes that
 * make it deployable: the keyed tables are direct-mapped arrays of fixed size with a 16-bit tag per row
 * instead of unbounded dictionaries, and one lookup (predict + update) costs about a microsecond.
 *
 * One predictor instance serves one lookahead d. For target layer T of a token:
 *   T >= d  inputs: 7 vote tables (pairwise, token, token+top1, token+top2, token+prev, prev-experts,
 *           prev-token) and the cross-layer gate's logits for layer T computed from layer T-d's router input;
 *   T <  d  ("early" layers, predicted while the previous token is still running): 3 vote tables
 *           (prev-token, prev-two-tokens, prev-experts), no gate.
 * Each expert e gets s_e = w[T,e] . x_e + b[T,e]; the prediction is the experts ranked by s. When the true set
 * is known, w and b take one SGD step on the logistic loss and the counters of the true experts go up.
 * All state is partitioned by target layer T: every layer owns its own region of each keyed table (rows / L rows),
 * its own pairwise rows and its own combiner weights. The order in which layers of different T are updated
 * therefore does not matter: predict() can run d layers before update() (inline use) and gives the same result
 * as predict() and update() back to back (offline replay of a trace). (Until 2026-11-30 22:30 the keyed tables
 * were shared by all layers; collisions between layers then made the state depend on update order, and inline
 * predictions differed from the offline replay. Changed before any held-out model was scored.)
 *
 * build: gcc -O3 -march=native -shared -fPIC -o predictors/libfastpred.so predictors/fastpred.c -lm
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NV 7      /* vote columns for T >= d */
#define NE 6      /* vote columns for T < d: the 3 original ones + the cross-boundary pair table (test) */
#define MAXE 128
#define MAXK 16

typedef struct {
    int rows;                 /* total rows; each target layer owns rows / layers of them */
    int per;                  /* rows per target layer */
    uint16_t *tag; uint8_t *cnt;   /* [rows], [rows * E] */
} Table;

typedef struct {
    int tok, prev_tok, pprev_tok;
    int has_prev;             /* prev_set valid */
    uint8_t src[MAXK];        /* experts of layer T-d, best first (T >= d) */
    uint8_t prev_set[MAXK];   /* previous token's experts at layer T */
    int gtok;                 /* TEST: guessed id of this token (T < d), -1 = none */
    uint8_t xsrc[MAXK];       /* TEST: previous token's experts at layer L+T-d (T < d) */
    int has_heur; float heur[MAXE];   /* gate logits for layer T from layer T-d's input */
} Inputs;

typedef struct {
    int valid; int early;
    uint32_t idx[5]; uint16_t tg[5]; uint64_t hh[5];
    Inputs in;
    float X[MAXE * (NV + 1)];
} Pending;

typedef struct {
    int L, E, k, d, cmax, mask; double lr, blr;
    uint8_t *pair, *prev_pair;        /* [L, E, E] */
    Table tab[5];                     /* token, token+top1, token+top2, token+prev, prev-token */
    Table etab[2];                    /* early: prev-token, prev-two-tokens */
    uint8_t *eprev_pair;              /* [min(d,L), E, E] */
    Table gtab[2]; const int32_t *guess;   /* TEST: tables keyed by the guessed token, and by guessed token + previous token */
    uint8_t *xpair; int emask;        /* TEST: cross-boundary pair table [min(d,L), E, E]; which early columns are used */
    float *W, *B;                     /* [L, E, NV+1], [L, E] */
    float *We, *Be;                   /* [TE, E, NE], [TE, E] */
    Pending *pend;                    /* [L] */
} Pred;

static inline uint64_t mix(uint64_t x) { x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); }
static inline uint64_t key4(uint64_t t, uint64_t a, uint64_t b, uint64_t c, uint64_t dd) { return mix(mix(mix(mix(mix(t) ^ a) ^ b) ^ c) ^ dd); }

static void tab_init(Table *t, int log2rows, int E, int layers) {
    t->per = (1 << log2rows) / layers; if (t->per < 1) t->per = 1;
    t->rows = t->per * layers; t->tag = calloc(t->rows, 2); t->cnt = calloc((size_t)t->rows * E, 1);
}
static void tab_free(Table *t) { free(t->tag); free(t->cnt); }

Pred *pred_new(int L, int E, int k, int d, int log2rows, int log2rows_early, double lr, double blr, int cmax, int mask) {
    if (E > MAXE || k > MAXK) return NULL;
    Pred *p = calloc(1, sizeof(Pred));
    p->L = L; p->E = E; p->k = k; p->d = d; p->cmax = cmax; p->mask = mask; p->lr = lr; p->blr = blr;
    int TE = d < L ? d : L;
    p->pair = calloc((size_t)L * E * E, 1); p->prev_pair = calloc((size_t)L * E * E, 1); p->eprev_pair = calloc((size_t)TE * E * E, 1); p->xpair = calloc((size_t)TE * E * E, 1); p->emask = 7;
    for (int i = 0; i < 5; i++) tab_init(&p->tab[i], log2rows, E, L);
    for (int i = 0; i < 2; i++) tab_init(&p->etab[i], log2rows_early, E, TE);
    for (int i = 0; i < 2; i++) tab_init(&p->gtab[i], log2rows, E, TE);
    p->W = malloc(sizeof(float) * L * E * (NV + 1)); p->B = calloc((size_t)L * E, sizeof(float));
    p->We = malloc(sizeof(float) * TE * E * NE); p->Be = calloc((size_t)TE * E, sizeof(float));
    for (int i = 0; i < L * E * (NV + 1); i++) p->W[i] = ((mask >> (i % (NV + 1))) & 1) ? 1.0f : 0.0f;
    for (int i = 0; i < TE * E * NE; i++) p->We[i] = 1.0f;
    p->pend = calloc(L, sizeof(Pending));
    return p;
}

void pred_free(Pred *p) {
    free(p->pair); free(p->prev_pair); free(p->eprev_pair); free(p->xpair);
    for (int i = 0; i < 5; i++) tab_free(&p->tab[i]);
    for (int i = 0; i < 2; i++) tab_free(&p->etab[i]);
    for (int i = 0; i < 2; i++) tab_free(&p->gtab[i]);
    free(p->W); free(p->B); free(p->We); free(p->Be); free(p->pend); free(p);
}

/* bytes of predictor state at 3 bits (cmax 7) per counter, tags included, combiner weights at 4 bytes */
double pred_bytes(const Pred *p, int which) {
    double bits = ceil(log2(p->cmax + 1.0)), E = p->E; int TE = p->d < p->L ? p->d : p->L;
    double tables = 2.0 * p->L * E * E * bits / 8 + 5.0 * p->tab[0].rows * (E * bits / 8 + 2);
    double early = TE * E * E * bits / 8 + 2.0 * p->etab[0].rows * (E * bits / 8 + 2);
    double comb = 4.0 * (p->L * E * (NV + 2) + TE * E * (NE + 1));
    return which == 0 ? tables : which == 1 ? early : comb;
}

static inline void row_votes(const uint8_t *r, int E, float *X, int stride) {
    int mx = 1; for (int e = 0; e < E; e++) if (r[e] > mx) mx = r[e];
    float inv = 1.0f / mx; for (int e = 0; e < E; e++) X[e * stride] = r[e] * inv;
}
static inline void set_votes(const uint8_t *tbl, const uint8_t *set, int k, int E, float *X, int stride) {
    int v[MAXE]; memset(v, 0, sizeof(int) * E);
    for (int j = 0; j < k; j++) { const uint8_t *r = tbl + (size_t)set[j] * E; for (int e = 0; e < E; e++) v[e] += r[e]; }
    int mx = 1; for (int e = 0; e < E; e++) if (v[e] > mx) mx = v[e];
    float inv = 1.0f / mx; for (int e = 0; e < E; e++) X[e * stride] = v[e] * inv;
}
static inline void set_update(uint8_t *tbl, const uint8_t *set, int k, int E, const uint8_t *truth, int cmax) {
    int mx = 0;
    for (int j = 0; j < k; j++) { uint8_t *r = tbl + (size_t)set[j] * E; for (int t = 0; t < k; t++) r[truth[t]]++; }
    for (int j = 0; j < k; j++) { const uint8_t *r = tbl + (size_t)set[j] * E; for (int e = 0; e < E; e++) if (r[e] > mx) mx = r[e]; }
    if (mx >= cmax) for (int j = 0; j < k; j++) { uint8_t *r = tbl + (size_t)set[j] * E; int dup = 0; for (int q = 0; q < j; q++) if (set[q] == set[j]) dup = 1; if (!dup) for (int e = 0; e < E; e++) r[e] >>= 1; }
}
static inline void row_update(Table *t, uint32_t idx, uint16_t tg, int E, const uint8_t *truth, int k, int cmax) {
    uint8_t *r = t->cnt + (size_t)idx * E;
    if (t->tag[idx] != tg) { t->tag[idx] = tg; memset(r, 0, E); }
    int mx = 0;
    for (int j = 0; j < k; j++) r[truth[j]]++;
    for (int e = 0; e < E; e++) if (r[e] > mx) mx = r[e];
    if (mx >= cmax) for (int e = 0; e < E; e++) r[e] >>= 1;
}

static void rank(const float *s, int E, uint8_t *out, int m) {
    uint8_t used[MAXE]; memset(used, 0, E);
    for (int j = 0; j < m; j++) { int b = -1; for (int e = 0; e < E; e++) if (!used[e] && (b < 0 || s[e] > s[b])) b = e; used[b] = 1; out[j] = (uint8_t)b; }
}

/* TEST: row replacement policies.  g_rmode 0 = the original (a different key always takes the row over);
 * 1 = confidence: a row whose largest counter is >= g_thr is not taken over, its counters are halved instead;
 * 2 = two candidate rows per key, the weaker one (smaller counter sum) is replaced;  3 = both. */
static int g_rmode = 0, g_thr = 2;
void pred_set_rmode(int mode, int thr) { g_rmode = mode; g_thr = thr; }
static inline uint32_t way_idx(const Table *t, int T, uint64_t h, int w) { uint64_t x = w ? mix(h ^ 0xA5A5A5A5A5A5A5A5ull) : h; return (uint32_t)(T * t->per + (int)(x % (uint64_t)t->per)); }
static inline uint16_t tag_of(uint64_t h) { return (uint16_t)((h >> 40) | 1); }
static inline long row_find(const Table *t, int T, uint64_t h) {
    uint16_t tg = tag_of(h); uint32_t i0 = way_idx(t, T, h, 0);
    if (t->tag[i0] == tg) return (long)i0;
    if (g_rmode >= 2) { uint32_t i1 = way_idx(t, T, h, 1); if (t->tag[i1] == tg) return (long)i1; }
    return -1;
}
static inline void row_learn(Table *t, int T, uint64_t h, int E, const uint8_t *truth, int k, int cmax) {
    long ix = row_find(t, T, h);
    if (ix < 0) {
        uint32_t v = way_idx(t, T, h, 0);
        if (g_rmode >= 2) {
            uint32_t i1 = way_idx(t, T, h, 1); int s0 = 0, s1 = 0; const uint8_t *r0 = t->cnt + (size_t)v * E, *r1 = t->cnt + (size_t)i1 * E;
            for (int e = 0; e < E; e++) { s0 += r0[e]; s1 += r1[e]; }
            if (s1 < s0) v = i1;
        }
        uint8_t *r = t->cnt + (size_t)v * E;
        if ((g_rmode & 1) && t->tag[v] != 0) {
            int mx = 0; for (int e = 0; e < E; e++) if (r[e] > mx) mx = r[e];
            if (mx >= g_thr) { for (int e = 0; e < E; e++) r[e] >>= 1; return; }
        }
        t->tag[v] = tag_of(h); memset(r, 0, E); ix = (long)v;
    }
    uint8_t *r = t->cnt + (size_t)ix * E; int mx = 0;
    for (int j = 0; j < k; j++) r[truth[j]]++;
    for (int e = 0; e < E; e++) if (r[e] > mx) mx = r[e];
    if (mx >= cmax) for (int e = 0; e < E; e++) r[e] >>= 1;
}

/* Predict the experts of layer T. `out` receives the m best expert ids, best first. The inputs are kept for update(). */
void pred_predict(Pred *p, int T, const Inputs *in, uint8_t *out, int m) {
    int E = p->E, k = p->k; Pending *q = &p->pend[T];
    float s[MAXE];
    q->valid = 1; q->in = *in;
    if (T < p->d) {                                   /* early layer: previous token only */
        q->early = 1;
        float *X = q->X; memset(X, 0, sizeof(float) * E * NE);
        uint64_t h0 = key4(100, T, (uint32_t)in->prev_tok, 0, 0), h1 = key4(101, T, (uint32_t)in->prev_tok, (uint32_t)in->pprev_tok, 0);
        uint64_t hs[2] = {h0, h1};
        for (int i = 0; i < 2; i++) {
            Table *t = &p->etab[i]; q->hh[i] = hs[i]; long ix = row_find(t, T, hs[i]);
            if (ix >= 0) row_votes(t->cnt + (size_t)ix * E, E, X + i, NE);
        }
        set_votes(p->eprev_pair + (size_t)T * E * E, in->prev_set, k, E, X + 2, NE);
        if (p->emask & 8) set_votes(p->xpair + (size_t)T * E * E, in->xsrc, k, E, X + 3, NE);
        if ((p->emask & 48) && in->gtok >= 0) {
            uint64_t gh[2] = {key4(200, T, (uint32_t)in->gtok, 0, 0), key4(201, T, (uint32_t)in->gtok, (uint32_t)in->prev_tok, 0)};
            for (int i = 0; i < 2; i++) { Table *t = &p->gtab[i]; long ix = row_find(t, T, gh[i]);
                if (ix >= 0) row_votes(t->cnt + (size_t)ix * E, E, X + 4 + i, NE); }
        }
        const float *W = p->We + (size_t)T * E * NE, *B = p->Be + (size_t)T * E;
        for (int e = 0; e < E; e++) { float a_ = 0; for (int i = 0; i < NE; i++) if ((p->emask >> i) & 1) a_ += W[e * NE + i] * X[e * NE + i]; s[e] = a_ + B[e]; }
        rank(s, E, out, m);
        return;
    }
    q->early = 0;
    float *X = q->X; memset(X, 0, sizeof(float) * E * (NV + 1));
    int st = NV + 1, top1 = in->src[0], a = in->src[0], b = in->src[1];
    if (a > b) { int t_ = a; a = b; b = t_; }
    uint64_t hs[5] = {key4(1, T, (uint32_t)in->tok, 0, 0), key4(2, T, (uint32_t)in->tok, top1, 0), key4(3, T, (uint32_t)in->tok, a, b),
                      key4(4, T, (uint32_t)in->tok, (uint32_t)in->prev_tok, 0), key4(5, T, (uint32_t)in->prev_tok, 0, 0)};
    static const int col[5] = {1, 2, 3, 4, 6};
    set_votes(p->pair + (size_t)T * E * E, in->src, k, E, X + 0, st);
    for (int i = 0; i < 5; i++) {
        Table *t = &p->tab[i]; q->hh[i] = hs[i]; long ix = row_find(t, T, hs[i]);
        if (ix >= 0) row_votes(t->cnt + (size_t)ix * E, E, X + col[i], st);
    }
    if (in->has_prev) set_votes(p->prev_pair + (size_t)T * E * E, in->prev_set, k, E, X + 5, st);
    if (in->has_heur) {                               /* standardise with the mean / std of the top 2k logits */
        float tmp[MAXE]; memcpy(tmp, in->heur, sizeof(float) * E);
        int n2 = 2 * k < E ? 2 * k : E; double mu = 0, var = 0;
        for (int j = 0; j < n2; j++) { int bst = j; for (int e = j + 1; e < E; e++) if (tmp[e] > tmp[bst]) bst = e; float t_ = tmp[j]; tmp[j] = tmp[bst]; tmp[bst] = t_; mu += tmp[j]; }
        mu /= n2; for (int j = 0; j < n2; j++) var += (tmp[j] - mu) * (tmp[j] - mu);
        float sd = (float)sqrt(var / n2) + 1e-6f;
        for (int e = 0; e < E; e++) X[e * st + NV] = (in->heur[e] - (float)mu) / sd;
    }
    const float *W = p->W + (size_t)T * E * st, *B = p->B + (size_t)T * E;
    for (int e = 0; e < E; e++) {
        float acc = B[e]; const float *w = W + e * st, *x = X + e * st;
        for (int i = 0; i < st; i++) if ((p->mask >> i) & 1) acc += w[i] * x[i];
        s[e] = acc;
    }
    rank(s, E, out, m);
}

/* The true experts of layer T are known: learn. Needs the matching pred_predict(T) before it. */
void pred_update(Pred *p, int T, const uint8_t *truth) {
    int E = p->E, k = p->k; Pending *q = &p->pend[T];
    if (!q->valid) return;
    q->valid = 0;
    uint8_t y[MAXE]; memset(y, 0, E); for (int j = 0; j < k; j++) y[truth[j]] = 1;
    if (q->early) {
        float *W = p->We + (size_t)T * E * NE, *B = p->Be + (size_t)T * E; const float *X = q->X;
        for (int e = 0; e < E; e++) {
            float s = 0; for (int i = 0; i < NE; i++) if ((p->emask >> i) & 1) s += W[e * NE + i] * X[e * NE + i]; s += B[e];
            if (s > 30) s = 30; if (s < -30) s = -30;
            float g = 1.0f / (1.0f + expf(-s)) - y[e];
            for (int i = 0; i < NE; i++) if ((p->emask >> i) & 1) W[e * NE + i] -= (float)p->lr * g * X[e * NE + i];
            B[e] -= (float)p->blr * g;
        }
        for (int i = 0; i < 2; i++) row_learn(&p->etab[i], T, q->hh[i], E, truth, k, p->cmax);
        set_update(p->eprev_pair + (size_t)T * E * E, q->in.prev_set, k, E, truth, p->cmax);
        if (p->emask & 8) set_update(p->xpair + (size_t)T * E * E, q->in.xsrc, k, E, truth, p->cmax);
        if (p->emask & 48) {
            uint64_t gh[2] = {key4(200, T, (uint32_t)q->in.tok, 0, 0), key4(201, T, (uint32_t)q->in.tok, (uint32_t)q->in.prev_tok, 0)};
            for (int i = 0; i < 2; i++) row_learn(&p->gtab[i], T, gh[i], E, truth, k, p->cmax);
        }
        return;
    }
    int st = NV + 1; float *W = p->W + (size_t)T * E * st, *B = p->B + (size_t)T * E; const float *X = q->X;
    for (int e = 0; e < E; e++) {
        float s = B[e]; float *w = W + e * st; const float *x = X + e * st;
        for (int i = 0; i < st; i++) if ((p->mask >> i) & 1) s += w[i] * x[i];
        if (s > 30) s = 30; if (s < -30) s = -30;
        float g = 1.0f / (1.0f + expf(-s)) - y[e];
        for (int i = 0; i < st; i++) if ((p->mask >> i) & 1) w[i] -= (float)p->lr * g * x[i];
        B[e] -= (float)p->blr * g;
    }
    set_update(p->pair + (size_t)T * E * E, q->in.src, k, E, truth, p->cmax);
    if (q->in.has_prev) set_update(p->prev_pair + (size_t)T * E * E, q->in.prev_set, k, E, truth, p->cmax);
    for (int i = 0; i < 5; i++) row_learn(&p->tab[i], T, q->hh[i], E, truth, k, p->cmax);
}

/* Offline replay of a trace: predict + update at every (token, layer), in trace order.
 *   tk   [N, L, k] true experts (any order)        rk  [N, L, k] the same, best first
 *   tok, seq [N]                                   heur [N, L, E] float16 gate logits for THIS lookahead at the
 *                                                  SOURCE layer index (row [n, T-d]), or NULL
 *   out  [N, L, m] ranked predictions (255 = none)
 *   train_until: tokens with index < train_until only warm the predictor... they are replayed like the rest
 *                (prediction then update); the caller decides which tokens to score.
 */
void pred_run(Pred *p, long N, const uint8_t *tk, const uint8_t *rk, const int32_t *tok, const int32_t *seq, const uint16_t *heur, uint8_t *out, int m, int update) {
    int L = p->L, E = p->E, k = p->k, d = p->d;
    Inputs in;
    memset(out, 255, (size_t)N * L * m);
    for (long n = 0; n < N; n++) {
        int same = n > 0 && seq[n - 1] == seq[n];
        memset(&in, 0, sizeof(in));
        in.tok = tok[n]; in.prev_tok = same ? tok[n - 1] : -1; in.pprev_tok = (n > 1 && seq[n - 2] == seq[n]) ? tok[n - 2] : -1;
        in.has_prev = same;
        for (int T = 0; T < L; T++) {
            const uint8_t *truth = tk + ((size_t)n * L + T) * k;
            if (same) memcpy(in.prev_set, tk + ((size_t)(n - 1) * L + T) * k, k);
            if (T < d) {
                if (!same) continue;
                memcpy(in.xsrc, tk + ((size_t)(n - 1) * L + (L + T - d)) * k, k);
                in.gtok = p->guess ? p->guess[(size_t)(n - 1) * L + (L + T - d)] : -1;
                pred_predict(p, T, &in, out + ((size_t)n * L + T) * m, m);
            } else {
                memcpy(in.src, rk + ((size_t)n * L + (T - d)) * k, k);
                in.has_heur = heur != NULL;
                if (heur) { const _Float16 *h = (const _Float16 *)(heur + ((size_t)n * L + (T - d)) * E); for (int e = 0; e < E; e++) in.heur[e] = (float)h[e]; }
                pred_predict(p, T, &in, out + ((size_t)n * L + T) * m, m);
            }
            if (update) pred_update(p, T, truth); else p->pend[T].valid = 0;
        }
    }
}

int pred_sizeof_inputs(void) { return (int)sizeof(Inputs); }
void pred_set_emask(Pred *p, int emask) { p->emask = emask; }
void pred_set_guess(Pred *p, const int32_t *g) { p->guess = g; }

/* Prefill inside a real run: the N prompt tokens of a new sequence reach layer T together. Predict + update for
 * each token in order (no lead). Because state is partitioned by T this leaves the predictor exactly as the
 * token-by-token replay (pred_run) does.  tok [N]; truth [N, k] experts at layer T; src [N, k] experts at layer
 * T-d best first (ignored for T < d); heur [N, E] float16 gate logits for layer T from layer T-d, or NULL. */
void pred_prefill_layer(Pred *p, int T, int N, const int32_t *tok, const uint8_t *truth, const uint8_t *src, const uint16_t *heur) {
    int E = p->E, k = p->k, d = p->d; Inputs in; uint8_t out[MAXK];
    for (int n = 0; n < N; n++) {
        memset(&in, 0, sizeof(in));
        in.tok = tok[n]; in.prev_tok = n > 0 ? tok[n - 1] : -1; in.pprev_tok = n > 1 ? tok[n - 2] : -1; in.has_prev = n > 0;
        if (n > 0) memcpy(in.prev_set, truth + (size_t)(n - 1) * k, k);
        if (T < d) { if (n == 0) continue; }
        else {
            memcpy(in.src, src + (size_t)n * k, k);
            in.has_heur = heur != NULL;
            if (heur) { const _Float16 *h = (const _Float16 *)(heur + (size_t)n * E); for (int e = 0; e < E; e++) in.heur[e] = (float)h[e]; }
        }
        pred_predict(p, T, &in, out, k);
        pred_update(p, T, truth + (size_t)n * k);
    }
}
