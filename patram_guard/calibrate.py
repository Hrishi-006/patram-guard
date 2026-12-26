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
    # Patram's own confidence
    "lp_mean", "lp_min", "verify_p_yes", "verify_logit",
    # agreement between ways of asking / reading
    "agree_frac", "n_distinct", "abstain_frac", "json_agree", "support", "n_candidates",
    "primary_overridden", "restored_agree",
    # grounding in Patram's own transcription
    "grounding", "grounding_exact",
    # deterministic checks
    "format_ok", "cross_ok", "cross_soft_ok", "ident_ok", "ident_exact", "repaired", "tax_rate_ok",
    # attacks
    "injection_detected", "inj_model_p_yes",
    # page quality
    "iq_blur", "iq_contrast", "iq_skew_abs", "iq_bg_unevenness", "iq_blur_aniso", "restored",
    # what is being asked
    "answer_len", "ft_amount", "ft_date", "ft_gstin", "ft_id", "ft_text", "is_qa",
]

# Signal groups for the ablation table (eval.py ablate): drop one group, refit, compare coverage.
FEATURE_GROUPS = {
    "logprob": ["lp_mean", "lp_min"],
    "self_verify": ["verify_p_yes", "verify_logit"],
    "agreement": ["agree_frac", "n_distinct", "abstain_frac", "support", "n_candidates", "primary_overridden"],
    "json": ["json_agree"],
    "restored_reread": ["restored_agree", "restored"],
    "grounding": ["grounding", "grounding_exact"],
    "validators": ["format_ok", "cross_ok", "cross_soft_ok", "ident_ok", "ident_exact", "repaired", "tax_rate_ok"],
    "image_quality": ["iq_blur", "iq_contrast", "iq_skew_abs", "iq_bg_unevenness", "iq_blur_aniso"],
    "field_type": ["ft_amount", "ft_date", "ft_gstin", "ft_id", "ft_text", "is_qa", "answer_len"],
}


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


def n_min_for(errors: int, risk_target: float, alpha: float) -> int:
    """Smallest n for which `errors` errors among n accepted could pass the Clopper-Pearson bound."""
    if not 0 < risk_target < 1:
        return 1
    if errors == 0:
        return math.ceil(math.log(alpha) / math.log(1 - risk_target))
    lo, hi = errors + 1, 10 ** 7
    while lo < hi:
        mid = (lo + hi) // 2
        if clopper_pearson_upper(errors, mid, alpha) <= risk_target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def auto_start_errors(n_eligible: int, risk_target: float, alpha: float, max_k: int = 3,
                      frac: float = 0.5) -> int:
    """Label-free choice of where the fixed sequence starts. Starting at the smallest n where 0 errors
    could pass means ONE unlucky early error ends the scan and the policy accepts nothing, even if the
    scorer is excellent further on. Starting where k errors could pass is just as valid (the start
    depends only on the number of eligible items, never on labels) and far more robust. We take the
    largest k <= max_k whose start point is at most `frac` of the eligible pool."""
    k = 0
    for kk in range(1, max_k + 1):
        if n_min_for(kk, risk_target, alpha) <= frac * n_eligible:
            k = kk
    return k


def choose_threshold(scores: np.ndarray, correct: np.ndarray, eligible: np.ndarray | None = None,
                     risk_target: float = 0.01, alpha: float = 0.05,
                     grid: np.ndarray | None = None, start_errors: int | str = "auto",
                     min_threshold: float = -math.inf) -> ThresholdChoice:
    """scores: higher = more confident. eligible: items that hard rules allow to be accepted.
    start_errors: where the fixed sequence starts (see auto_start_errors); 0 = the original strict start.
    min_threshold: never accept below this score. The guarantee is on the AVERAGE error among accepted
    answers, so without a floor the scan can "spend" the error budget on answers whose own P(correct) is
    0.1. The floor only removes thresholds from the grid (no labels involved), so validity is unchanged."""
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
    grid = grid[grid >= min_threshold]
    best = ThresholdChoice(threshold=math.inf, n_accepted=0, errors=0, upper_bound=0.0, coverage=0.0)
    curve = []
    failed = False
    # Thresholds accepting fewer than n_min items are skipped, not counted as failures. n_min depends
    # only on the number of eligible items (not on the labels), so the order of the tests is still
    # fixed before any label is looked at.
    k0 = auto_start_errors(int(eligible.sum()), risk_target, alpha) if start_errors == "auto" else int(start_errors)
    n_min = n_min_for(k0, risk_target, alpha)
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


def _logreg(C: float):
    """LogisticRegression across sklearn versions (1.10 renamed C to alpha = 1/C)."""
    import inspect

    from sklearn.linear_model import LogisticRegression

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, max_iter=2000)
    return LogisticRegression(C=C, max_iter=2000)


class Calibrator:
    """Signal features -> P(correct).
    kind="logreg" (default): L2 logistic regression; robust with a few hundred calibration items.
    kind="gbdt": monotone-free histogram gradient boosting; learns interactions, needs more data."""

    def __init__(self, features: list[str] = FEATURES, C: float = 1.0, kind: str = "logreg",
                 crossfit: bool = True):
        self.features = list(features)
        self.C = C
        self.kind = kind
        self.crossfit = crossfit
        self.model = None
        self.fold_models: list = []
        self.constant: float | None = None

    def _pipe(self):
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.kind == "gbdt":
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                  min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                           keep_empty_features=True),
                             StandardScaler(), _logreg(self.C))

    def fit(self, rows: list[dict], y: np.ndarray) -> "Calibrator":
        y = np.asarray(y, int)
        if len(set(y.tolist())) < 2:
            self.constant = float(y.mean()) if len(y) else 0.0
            return self
        self.model = self._pipe().fit(vectorize(rows, self.features), y)
        return self

    def predict(self, rows: list[dict]) -> np.ndarray:
        """Cross-fitting (default): average of the K fold models from out_of_fold(). The threshold is
        certified on out-of-fold scores, i.e. on what a fold model says about unseen documents; scoring new
        documents with the same fold models keeps the two score distributions matched. A model refit on
        all calibration data is a different, slightly more confident model, so its scores do not carry the
        certificate exactly."""
        if self.crossfit and self.fold_models:
            X = vectorize(rows, self.features)
            return np.mean([m.predict_proba(X)[:, 1] for m in self.fold_models], axis=0)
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
        self.fold_models = []
        for tr, te in GroupKFold(n_splits=min(k, n_groups)).split(X, y, groups):
            if len(set(y[tr].tolist())) < 2:
                out[te] = y[tr].mean()
                continue
            m = self._pipe().fit(X[tr], y[tr])
            self.fold_models.append(m)
            out[te] = m.predict_proba(X[te])[:, 1]
        return out

    def coefficients(self) -> dict[str, float]:
        if self.model is None or self.kind != "logreg":
            return {}
        lr = self.model[-1]
        names = self.features + [f"missing_{f}" for f in
                                 np.array(self.features)[self.model[0].indicator_.features_]]
        return {n: float(c) for n, c in zip(names, lr.coef_[0])}
