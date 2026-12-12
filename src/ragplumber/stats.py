"""Cluster bootstrap over questions, paired when two configs answered the same questions.

Every metric is reduced to per-question (numerator, denominator) pairs, so one resample of question ids
recomputes micro metrics (sum of numerators over sum of denominators) and macro metrics (mean of
per-question shares) exactly as defined, with claims kept inside their question.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PerQuestion:
    qids: list[str]
    num: np.ndarray
    den: np.ndarray
    kind: str = "micro"  # micro | macro

    def value(self, idx: np.ndarray | None = None) -> float:
        num = self.num if idx is None else self.num[idx]
        den = self.den if idx is None else self.den[idx]
        if self.kind == "micro":
            d = den.sum()
            return float(num.sum() / d) if d else float("nan")
        ok = den > 0
        return float((num[ok] / den[ok]).mean()) if ok.any() else float("nan")

    def align(self, qids: list[str]) -> PerQuestion:
        pos = {q: i for i, q in enumerate(self.qids)}
        num = np.array([self.num[pos[q]] if q in pos else 0.0 for q in qids], dtype=float)
        den = np.array([self.den[pos[q]] if q in pos else 0.0 for q in qids], dtype=float)
        return PerQuestion(list(qids), num, den, self.kind)


def per_question(df, value_col: str, kind: str = "micro") -> PerQuestion:
    """Build per-question sums and counts of a 0/1 (or fractional) column of a ledger."""
    if df is None or len(df) == 0:
        return PerQuestion([], np.zeros(0), np.zeros(0), kind)
    g = df.groupby("qid", sort=True)[value_col]
    s = g.apply(lambda x: x.astype(float).sum())
    c = g.size()
    return PerQuestion([str(q) for q in s.index], s.to_numpy(dtype=float), c.to_numpy(dtype=float), kind)


def _quantiles(samples: np.ndarray, alpha: float) -> tuple[float, float]:
    samples = samples[~np.isnan(samples)]
    if not len(samples):
        return float("nan"), float("nan")
    return float(np.quantile(samples, alpha / 2)), float(np.quantile(samples, 1 - alpha / 2))


def bootstrap_ci(m: PerQuestion, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    n = len(m.qids)
    est = m.value()
    if n == 0:
        return {"value": None, "lo": None, "hi": None, "n_questions": 0}
    samples = np.array([m.value(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = _quantiles(samples, alpha)
    return {"value": _r(est), "lo": _r(lo), "hi": _r(hi), "n_questions": n}


def paired_bootstrap(
    a: PerQuestion, b: PerQuestion, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """Difference b - a on the questions both runs cover, resampling question ids once for both."""
    qids = sorted(set(a.qids) & set(b.qids))
    a, b = a.align(qids), b.align(qids)
    n = len(qids)
    if n == 0:
        return {
            "a": None,
            "b": None,
            "diff": None,
            "lo": None,
            "hi": None,
            "verdict": "no overlap",
            "n_questions": 0,
        }
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = b.value(idx) - a.value(idx)
    lo, hi = _quantiles(diffs, alpha)
    va, vb = a.value(), b.value()
    if np.isnan(lo):
        verdict = "n/a"
    elif lo > 0 or hi < 0:
        verdict = "holds"
    else:
        verdict = "within noise"
    return {
        "a": _r(va),
        "b": _r(vb),
        "diff": _r(vb - va),
        "lo": _r(lo),
        "hi": _r(hi),
        "verdict": verdict,
        "n_questions": n,
    }


def _r(x: float) -> float | None:
    return None if x is None or np.isnan(x) else round(float(x), 4)
