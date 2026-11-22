"""Online correction of the heuristic's logits.

The heuristic for target layer T at lookahead d is layer T-d's router input pushed through layer T's
router. Within the text currently being generated, its error is locally predictable from its own logit
vector. A corrector learns, per (target layer, lookahead), a linear map from the heuristic's E logits to the
true router logits at layer T, and keeps re-fitting it. The labels are free: the true logits are observed as
soon as layer T runs, so the map takes one update per (token, layer) and needs no offline training.

The gain comes from continual adaptation, not from a fixed property of the model. Measured on wikitext with
the map trained on the other two workloads: updated online it lifts recall@8 at d=8 on OLMoE from 0.52 to
0.73; with updates delayed by 256 tokens, to 0.65; frozen, it is no better than the raw heuristic (0.50 for
a least-squares fit, 0.30 for LMS). It is a history learner in linear form and needs the stream to be local.

Two update rules:
  LMSCorrector  normalised LMS on standardised inputs; state = one E x (E+1) matrix per layer.
  RLSCorrector  recursive least squares with forgetting; adds an (E+1) x (E+1) covariance per layer
                (about twice the state) for 0.4-2.4 points more recall alone, 0.2-0.4 with the vote tables.
Both start as the identity, so an untrained corrector reproduces the raw heuristic.
"""
import numpy as np


class LMSCorrector:
    """pred = h + D [z, 1], z = h standardised per (layer, expert) with running mean / variance; D starts at 0."""
    def __init__(self, L, E, step=0.2, stat_rate=0.01):
        self.D = np.zeros((L, E, E + 1)); self.m = np.zeros((L, E)); self.v = np.ones((L, E))
        self.step, self.stat_rate = step, stat_rate

    def _x(self, T, h):
        return np.append((h - self.m[T]) / np.sqrt(self.v[T] + 1e-6), 1.0)

    def predict(self, T, h):
        return h + self.D[T] @ self._x(T, h)

    def update(self, T, h, target, pred):
        x = self._x(T, h)
        self.D[T] += self.step * np.outer(target - pred, x) / (1e-6 + x @ x)
        dlt = h - self.m[T]
        self.m[T] += self.stat_rate * dlt
        self.v[T] += self.stat_rate * (dlt * dlt - self.v[T])

    def numbers_per_layer(self):
        return self.D[0].size + 2 * self.m.shape[1]


class RLSCorrector:
    """pred = W [h, 1]; W starts at the identity. With forget < 1 the covariance is symmetrised and its trace capped
    at the initial value after every update; without the cap the recursion diverges on these traces."""
    def __init__(self, L, E, forget=0.995):
        self.W = np.tile(np.hstack([np.eye(E), np.zeros((E, 1))]), (L, 1, 1))
        self.P = np.tile(np.eye(E + 1), (L, 1, 1))
        self.forget, self.cap = forget, float(E + 1)

    def predict(self, T, h):
        return self.W[T] @ np.append(h, 1.0)

    def update(self, T, h, target, pred):
        x = np.append(h, 1.0); P = self.P[T]; Px = P @ x
        gain = Px / (self.forget + x @ Px)
        self.W[T] += np.outer(target - pred, gain)
        Pn = (P - np.outer(gain, Px)) / self.forget
        if self.forget < 1.0:
            Pn = 0.5 * (Pn + Pn.T); tr = np.trace(Pn)
            if tr > self.cap:
                Pn *= self.cap / tr
        self.P[T] = Pn

    def numbers_per_layer(self):
        return self.W[0].size + self.P[0].size
