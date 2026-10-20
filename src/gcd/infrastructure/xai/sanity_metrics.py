"""Weight-randomization diagnostics; constant maps have undefined correlations."""
import numpy as np
from scipy.stats import spearmanr


def map_similarity(reference, candidate, domain, max_samples=200000):
    indices = np.flatnonzero(np.asarray(domain).ravel())
    if len(indices) > max_samples:
        indices = np.random.default_rng(20261007).choice(indices, max_samples, replace=False)
    a, b = reference.ravel()[indices], candidate.ravel()[indices]
    constant = not len(a) or np.ptp(a) <= 1e-7 or np.ptp(b) <= 1e-7
    result = dict(samples=len(indices), pearson=None, spearman=None, top10_iou=None)
    if not constant:
        result.update(pearson=float(np.corrcoef(a, b)[0, 1]),
                      spearman=float(spearmanr(a, b).statistic))
        # Include threshold ties; report actual selected fractions.
        ta, tb = a >= np.quantile(a, .9), b >= np.quantile(b, .9)
        result.update(top10_iou=float((ta & tb).sum() / (ta | tb).sum()),
                      top_fraction_reference=float(ta.mean()), top_fraction_candidate=float(tb.mean()))
    result['mae'] = float(np.mean(np.abs(a - b))) if len(a) else None
    return result
