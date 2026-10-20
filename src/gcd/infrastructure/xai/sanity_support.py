"""Supplemental diagnostics for sparse maps and target-mask imprinting."""
import numpy as np
from .sanity_metrics import map_similarity


def support_diagnostics(reference, candidate, domain):
    """Expose correlations driven by shared zero background or target imprinting."""
    domain = np.asarray(domain, bool)
    a, b = reference > 0, candidate > 0
    union, intersection = (a | b) & domain, (a & b) & domain
    total = int(domain.sum())
    similarity = map_similarity(reference, candidate, union)
    return dict(reference_positive_fraction=float((a & domain).sum()/total) if total else None,
                candidate_positive_fraction=float((b & domain).sum()/total) if total else None,
                shared_zero_fraction=float((~(a | b) & domain).sum()/total) if total else None,
                positive_support_iou=float(intersection.sum()/union.sum()) if union.any() else None,
                active_union_samples=similarity['samples'],
                active_union_spearman=similarity['spearman'],
                active_union_pearson=similarity['pearson'])
