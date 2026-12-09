"""Small-sample statistics for benchmark results.

Golden sets are usually small (the bundled one has 30 questions), so a 0.01
difference in mean nDCG is often one question moving one rank. These helpers
put error bars on means and paired differences, so a "winner" is only called
when the data supports it. Everything is deterministic (fixed seed).
"""

from __future__ import annotations

import numpy as np

N_BOOT = 2000
SEED = 7


def mean_ci(values: list[float], level: float = 0.95) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for the mean."""
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        m = float(x.mean()) if x.size else 0.0
        return m, m
    rng = np.random.default_rng(SEED)
    means = x[rng.integers(0, x.size, size=(N_BOOT, x.size))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_diff_ci(a: list[float], b: list[float], level: float = 0.95) -> tuple[float, float]:
    """Bootstrap CI for mean(b - a) over the same questions."""
    return mean_ci([y - x for x, y in zip(a, b, strict=True)], level)


ALPHA = 0.05
EXACT_LIMIT = 16      # enumerate all 2^n sign flips up to this many changed questions
N_PERMUTATIONS = 20_000


def randomization_test_p(diffs: list[float]) -> float:
    """Two-sided paired randomization (sign-flip permutation) test on per-question differences.

    Under "no real difference", each question's change is equally likely to have gone either way,
    so we flip signs and count how often the mean change is at least as large as the observed one.
    This is the standard significance test for paired IR evaluations (Smucker et al., 2007). It
    uses the size of each change, and is exact for small samples: one changed question gives
    p = 1.0 and two give p = 0.5, so a handful of questions can never look "significant".
    """
    d = np.asarray([x for x in diffs if abs(x) > 1e-12], dtype=float)
    if d.size == 0:
        return 1.0
    observed = abs(d.sum()) - 1e-9  # compare sums (same ordering as means), tolerant to float noise
    if d.size <= EXACT_LIMIT:
        signs = ((np.arange(2 ** d.size)[:, None] >> np.arange(d.size)) & 1).astype(np.int8) * 2 - 1
        return float(min(1.0, (np.abs(signs @ d) >= observed).mean()))
    # Monte Carlo: int8 sign batches keep memory flat for large golden sets; (b + 1) / (N + 1) keeps
    # the estimate valid and never exactly 0
    rng = np.random.default_rng(SEED)
    hits, batch = 0, max(1, min(N_PERMUTATIONS, 4_000_000 // d.size))
    for done in range(0, N_PERMUTATIONS, batch):
        n = min(batch, N_PERMUTATIONS - done)
        signs = rng.integers(0, 2, size=(n, d.size), dtype=np.int8) * 2 - 1
        hits += int((np.abs(signs @ d) >= observed).sum())
    return float(min(1.0, (hits + 1) / (N_PERMUTATIONS + 1)))


def paired_difference(a: list[float], b: list[float]) -> tuple[float, float, float, bool]:
    """Compare per-question scores of B against A: (ci_low, ci_high, p_value, significant).

    The bootstrap CI describes the size of the change; significance comes from the paired
    randomization test (p < 0.05), which, unlike a bootstrap interval, is not overconfident when
    only a few questions changed.
    """
    lo, hi = paired_diff_ci(a, b)
    p = randomization_test_p([y - x for x, y in zip(a, b, strict=True)])
    return lo, hi, p, p < ALPHA


