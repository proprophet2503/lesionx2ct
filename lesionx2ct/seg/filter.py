"""Component filter of the lesion branch (paper, Section III-E, stage 3).

A HistGradientBoostingClassifier (100 iterations, learning rate 0.05, 15 leaves, L2 1.0) scores each candidate
component. Training label: a component is positive if >= 30 % of its voxels lie in the reference lesion (label > 0).
The threshold tau is chosen from 0.05 to 0.70 (step 0.05) by 3-fold GroupKFold over the training cases, maximizing the
mean per-case Dice of (kept components + cavity mask) against the reference. Components within 2 mm of a cavity are
always kept.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from lesionx2ct.seg.lesion import FEATURE_INDEX

POSITIVE_SHARE = 0.3
TAU_GRID = np.round(np.arange(0.05, 0.71, 0.05), 2)


class Constant:
    """Fallback when every training component has the same label."""

    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


def fit(cases, names, seed):
    """cases[name] = dict(X, n, tp, ref_voxels, cavity_n, cavity_tp) for one candidate configuration."""
    X = np.vstack([cases[k]["X"] for k in names])
    y = np.concatenate([cases[k]["tp"] / np.maximum(cases[k]["n"], 1) >= POSITIVE_SHARE for k in names])
    if y.all() or not y.any():
        return Constant(float(y.all()))
    return HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                          random_state=seed).fit(X, y)


def keep_components(X, prob, tau, cavity_mm=2.0):
    return (prob >= tau) | (X[:, FEATURE_INDEX["dist_cavity_mm"]] <= cavity_mm)


def case_dice(c, keep):
    """Dice of lesion (label > 0) for one case: kept components plus the cavity mask against the reference."""
    return 2 * (c["tp"][keep].sum() + c["cavity_tp"]) / max(c["n"][keep].sum() + c["cavity_n"] + c["ref_voxels"], 1)


def choose_tau(cases, names, seed):
    prob = {}
    folds = min(3, len(names))
    if folds < 2:
        return 0.5
    for tr, te in GroupKFold(n_splits=folds).split(np.zeros(len(names)), groups=names):
        m = fit(cases, [names[i] for i in tr], seed)
        for i in te:
            prob[names[i]] = m.predict_proba(cases[names[i]]["X"])[:, 1] if len(cases[names[i]]["X"]) else np.zeros(0)
    return float(max(TAU_GRID, key=lambda t: np.mean(
        [case_dice(cases[k], keep_components(cases[k]["X"], prob[k], t)) for k in names])))


def predict(model, X):
    return model.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
