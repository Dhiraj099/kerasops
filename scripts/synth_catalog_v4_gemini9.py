"""v4 training tasks from Gemini's batch 9 (synth_catalog_gemini_9.py), minus the tasks excluded below.

Exclusions follow the existing near-duplicate rule (no training task may be a near-copy of an eval op) and the
held-out v2 rule (no shared non-trivial constant or code overlap above held-out v1's max with a held-out v2 task).
"""
from synth_catalog_gemini_9 import TASKS as _ALL

EXCLUDED = {
    # weighted 2-D Euclidean norms: near-duplicates of the recent-gold eval op `hypot`
    "aniso_elliptic_radius": "hypot", "mahalanobis_2d_pos_cross": "hypot", "mahalanobis_2d_neg_cross": "hypot",
    "bounded_aniso_metric": "hypot", "quartic_root_elliptic": "hypot", "rotated_axis_norm": "hypot",
    "elliptic_sine_wave": "hypot", "aniso_laplace_kernel": "hypot",
    # x / y with 0 where y == 0: literal `divide_no_nan` (recent-gold eval op)
    "inv_difference_guard": "divide_no_nan", "sum_over_diff_guard": "divide_no_nan",
    # mean(a * b): `vdot` / `inner` / `correlate` family (same rule that excluded dot_mean_pair_reduce)
    "dual_dot_over_mean_sq": "vdot/inner",
    # shares the constant 0.149896229 (c / 2e9) with held-out v2 `doppler_radar_velocity`
    "radar_range_km": "held-out v2 doppler_radar_velocity",
}
TASKS = [t for t in _ALL if t["name"] not in EXCLUDED]
