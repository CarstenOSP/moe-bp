"""Summed vote tables: a perceptron / GEHL-style history predictor for expert sets.

Several tables, each indexed by a different feature of the lookup. A row holds one saturating counter per
expert; after the true set is known, the counters of the true experts in every indexed row go up by one
(rows are halved when a counter reaches cmax, so recent behaviour dominates; cmax = 7, i.e. 3-bit counters,
was the best of 3 / 7 / 15 / 31 / 127: up to ~1 point over 31 at long lookahead, and 40% smaller rows). A prediction reads one row
per table and hands the normalised votes to the combiner, which sums them per expert with learned weights.
This replaces "one stored set per entry, longest match wins" (tage.py): every table contributes graded
evidence on every lookup, so there is no all-or-nothing tag match.

Tables (target layer T, lookahead d):
  same-token   pairwise          each expert used at layer T-d votes (rows: layer x source expert)
               token             (T, token id)
               token+top1        (T, token id, top-1 expert at layer T-d)
               token+top2        (T, token id, top-2 experts at layer T-d)
  cross-token  token+prev        (T, token id, previous token id)
               prev-experts      each expert the previous token used at layer T votes (rows: layer x expert)
               prev-token        (T, previous token id)
The cross-token tables and `token` need nothing from the current token's layers, so they are available at
any lead time, including for the first layers of a token where no heuristic exists.

Rows are unbounded here (a dict per keyed table): this measures what the design can reach, not what fits a
fixed budget. `rows()` / `mb()` report the size actually used.
"""
import numpy as np

NAMES = ["pairwise", "token", "token+top1", "token+top2", "token+prev", "prev-experts", "prev-token"]
_KEYED = (1, 2, 3, 4, 6)   # tables stored as dicts of rows; 0 and 5 are dense [L, E, E]


class VoteTables:
    def __init__(self, L, E, cmax=7):
        self.L, self.E, self.cmax = L, E, cmax
        self.pair = np.zeros((L, E, E), dtype=np.int32)
        self.prev_pair = np.zeros((L, E, E), dtype=np.int32)
        self.rows_ = [dict() for _ in NAMES]

    def keys(self, T, token, prev_token, ranked_src):
        """ranked_src: expert ids at the source layer, best first. prev_token: -1 at the start of a sequence."""
        top1 = int(ranked_src[0]); top2 = tuple(sorted(int(e) for e in ranked_src[:2]))
        return [None, (T, token), (T, token, top1), (T, token) + top2, (T, token, prev_token), None, (T, prev_token)]

    def votes(self, T, keys, src_set, prev_set):
        """[E, len(NAMES)] votes, each column scaled to [0, 1]. prev_set: the previous token's experts at layer T, or None."""
        X = np.zeros((self.E, len(NAMES)))
        v = self.pair[T, src_set].sum(0).astype(np.float64); X[:, 0] = v / max(v.max(), 1)
        for i in _KEYED:
            r = self.rows_[i].get(keys[i])
            if r is not None:
                X[:, i] = r / max(r.max(), 1)
        if prev_set is not None:
            v = self.prev_pair[T, prev_set].sum(0).astype(np.float64); X[:, 5] = v / max(v.max(), 1)
        return X

    def update(self, T, keys, src_set, prev_set, true_set):
        for table, idx in ((self.pair, src_set), (self.prev_pair, prev_set)):
            if idx is None:
                continue
            sub = table[T, idx]; sub[:, true_set] += 1
            if sub.max() >= self.cmax:
                sub //= 2
            table[T, idx] = sub
        for i in _KEYED:
            r = self.rows_[i].get(keys[i])
            if r is None:
                r = self.rows_[i][keys[i]] = np.zeros(self.E, dtype=np.int32)
            r[true_set] += 1
            if r.max() >= self.cmax:
                r //= 2

    def rows(self):
        return {nm: (self.L * self.E if i in (0, 5) else len(self.rows_[i])) for i, nm in enumerate(NAMES)}

    def mb(self):
        """Size at the bits per counter that cmax needs (3 for cmax 7), ignoring key storage."""
        bits = int(np.ceil(np.log2(self.cmax + 1)))
        return sum(self.rows().values()) * self.E * bits / 8 / 1e6


EARLY_NAMES = ["prev-token", "prev-two-tokens", "prev-experts"]


class EarlyTables:
    """Vote tables for the first layers of a token.

    To have d layers of lead before layer T < d of a token, the prediction has to be made while the PREVIOUS
    token is still running, before the new token's id is known and before it has any hidden state. What is
    known then: the previous token's id, the token before it, and the previous token's experts at every
    layer. These three tables use exactly that, with the same counters and update rule as VoteTables:
      prev-token        (T, previous token id)
      prev-two-tokens   (T, previous token id, token before it)
      prev-experts      each expert the previous token used at layer T votes (rows: layer x expert)
    """
    def __init__(self, n_layers, E, cmax=7):
        self.n_layers, self.E, self.cmax = n_layers, E, cmax
        self.prev_pair = np.zeros((n_layers, E, E), dtype=np.int32)
        self.rows_ = [dict(), dict()]

    def keys(self, T, prev_token, prev_prev_token):
        return [(T, prev_token), (T, prev_token, prev_prev_token)]

    def votes(self, T, keys, prev_set):
        X = np.zeros((self.E, len(EARLY_NAMES)))
        for i in (0, 1):
            r = self.rows_[i].get(keys[i])
            if r is not None:
                X[:, i] = r / max(r.max(), 1)
        v = self.prev_pair[T, prev_set].sum(0).astype(np.float64); X[:, 2] = v / max(v.max(), 1)
        return X

    def update(self, T, keys, prev_set, true_set):
        sub = self.prev_pair[T, prev_set]; sub[:, true_set] += 1
        if sub.max() >= self.cmax:
            sub //= 2
        self.prev_pair[T, prev_set] = sub
        for i in (0, 1):
            r = self.rows_[i].get(keys[i])
            if r is None:
                r = self.rows_[i][keys[i]] = np.zeros(self.E, dtype=np.int32)
            r[true_set] += 1
            if r.max() >= self.cmax:
                r //= 2

    def rows(self):
        return {"prev-token": len(self.rows_[0]), "prev-two-tokens": len(self.rows_[1]), "prev-experts": self.n_layers * self.E}

    def mb(self):
        bits = int(np.ceil(np.log2(self.cmax + 1)))
        return sum(self.rows().values()) * self.E * bits / 8 / 1e6
