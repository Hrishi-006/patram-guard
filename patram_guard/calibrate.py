"""Turn signals into P(correct) and pick the accept threshold with a statistical guarantee.

Threshold selection = fixed-sequence testing (Learn-then-Test style): scan thresholds from strict to
loose; at each, compute the one-sided Clopper-Pearson upper bound on the error rate among accepted
calibration items; stop at the first threshold whose bound exceeds the risk target. The last passing
threshold is used. With probability >= 1 - alpha the true error rate among accepted answers is
<= risk_target (assuming test data are exchangeable with calibration data).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta

FEATURES = [
    "lp_mean", "lp_min", "agree_frac", "n_distinct", "abstain_frac", "json_agree",
    "verify_p_yes", "grounding", "format_ok", "cross_ok", "injection_detected",
    "iq_blur", "iq_contrast", "iq_skew_abs", "answer_len",
]


def vectorize(rows: list[dict], features: list[str] = FEATURES) -> np.ndarray:
    X = np.full((len(rows), len(features)), np.nan)
    for i, r in enumerate(rows):
        for j, f in enumerate(features):
            v = r.get(f)
            if v is None:
                continue
            try:
                X[i, j] = float(v)
            except (TypeError, ValueError):
                pass
    # log-scale the heavy-tailed blur feature
    if "iq_blur" in features:
        j = features.index("iq_blur")
        X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
    return X


def clopper_pearson_upper(errors: int, n: int, alpha: float) -> float:
    if n == 0:
        return 1.0
    if errors >= n:
        return 1.0
    return float(beta.ppf(1 - alpha, errors + 1, n - errors))


@dataclass
class ThresholdChoice:
    threshold: float
    n_accepted: int
    errors: int
    upper_bound: float
    coverage: float
    curve: list[dict] = field(default_factory=list)


def choose_threshold(scores: np.ndarray, correct: np.ndarray, eligible: np.ndarray | None = None,
                     risk_target: float = 0.01, alpha: float = 0.05,
                     grid: np.ndarray | None = None) -> ThresholdChoice:
    """scores: higher = more confident. eligible: items that hard rules allow to be accepted."""
    scores = np.asarray(scores, float)
    correct = np.asarray(correct, bool)
    eligible = np.ones_like(correct) if eligible is None else np.asarray(eligible, bool)
    n_total = len(scores)
    if grid is None:
        finite = scores[np.isfinite(scores)]
        qs = np.quantile(finite, np.linspace(0, 1, 401)) if len(finite) else np.array([])
        grid = np.unique(np.concatenate([qs, [np.inf]]))[::-1]
    else:
        grid = np.sort(np.asarray(grid))[::-1]
    best = ThresholdChoice(threshold=math.inf, n_accepted=0, errors=0, upper_bound=0.0, coverage=0.0)
    curve = []
    failed = False
    # Smallest n for which zero errors could pass the bound. Thresholds accepting fewer items are
    # skipped, not counted as failures. This depends only on the scores (not on the labels), so the
    # order of the tests is still fixed before any label is looked at.
    n_min = math.ceil(math.log(alpha) / math.log(1 - risk_target)) if 0 < risk_target < 1 else 1
    for t in grid:
        acc = eligible & (scores >= t)
        n = int(acc.sum())
        k = int((acc & ~correct).sum())
        ub = clopper_pearson_upper(k, n, alpha)
        curve.append({"threshold": float(t), "n": n, "errors": k, "ub": ub,
                      "coverage": n / max(n_total, 1)})
        if n < n_min:
            continue
        if not failed and ub <= risk_target:
            best = ThresholdChoice(float(t), n, k, ub, n / max(n_total, 1))
        elif ub > risk_target:
            failed = True   # fixed-sequence testing: stop at the first failure
    best.curve = curve
    return best


class Calibrator:
    """L2-regularised logistic regression on signal features -> P(correct)."""

    def __init__(self, features: list[str] = FEATURES, C: float = 1.0):
        self.features = features
        self.C = C
        self.model = None
        self.constant: float | None = None

    def _pipe(self):
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                           keep_empty_features=True),
                             StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))

    def fit(self, rows: list[dict], y: np.ndarray) -> "Calibrator":
        y = np.asarray(y, int)
        if len(set(y.tolist())) < 2:
            self.constant = float(y.mean()) if len(y) else 0.0
            return self
        self.model = self._pipe().fit(vectorize(rows, self.features), y)
        return self

    def predict(self, rows: list[dict]) -> np.ndarray:
        if self.model is None:
            return np.full(len(rows), self.constant if self.constant is not None else 0.0)
        return self.model.predict_proba(vectorize(rows, self.features))[:, 1]

    def out_of_fold(self, rows: list[dict], y: np.ndarray, groups: list[str], k: int = 5) -> np.ndarray:
        """Out-of-fold P(correct), folds split by document so pages never leak across folds."""
        from sklearn.model_selection import GroupKFold

        y = np.asarray(y, int)
        out = np.zeros(len(rows))
        n_groups = len(set(groups))
        if len(set(y.tolist())) < 2 or n_groups < 2:
            return np.full(len(rows), float(y.mean()) if len(y) else 0.0)
        X = vectorize(rows, self.features)
        for tr, te in GroupKFold(n_splits=min(k, n_groups)).split(X, y, groups):
            if len(set(y[tr].tolist())) < 2:
                out[te] = y[tr].mean()
                continue
            out[te] = self._pipe().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return out

    def coefficients(self) -> dict[str, float]:
        if self.model is None:
            return {}
        lr = self.model[-1]
        names = self.features + [f"missing_{f}" for f in
                                 np.array(self.features)[self.model[0].indicator_.features_]]
        return {n: float(c) for n, c in zip(names, lr.coef_[0])}
