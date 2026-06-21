"""Evaluation modules for the paper's claim tests C1..C6.

Each ``c<N>_*`` submodule and the helper scripts ``dump_predictions``,
``evaluate``, and ``post_hoc_temperature_scaling`` each ship their own
``python -m python.eval.<submodule>`` CLI, so the submodule files are
intentionally retained at their stable import path. The convenience
re-exports below collect the small, well-defined library helpers
(``metrics``, ``stats_utils``, and the pure-function APIs of the C1..C6
modules) so that ``from python.eval import bootstrap_ci`` works
directly.
"""

from python.eval.c1_calibration import (  # noqa: F401
    calibration_report,
    maximum_calibration_error,
    reliability_diagram,
)
from python.eval.c2_5ann_robustness import (  # noqa: F401
    align_predictions_to_subset,
    build_5ann_robustness_report,
)
from python.eval.c2_soft_label_reproduction import (  # noqa: F401
    jsd_per_sample,
    kl_per_sample,
    soft_label_report,
    tv_per_sample,
)
from python.eval.c2s2_two_way_anova import two_way_anova  # noqa: F401
from python.eval.c3_uncertainty_decomposition import (  # noqa: F401
    category_rho_report,
    decompose_uncertainty,
    pearson_r,
    per_category_uncertainty,
    spearman_rho,
    uncertainty_report,
)
from python.eval.c5_selective_prediction import (  # noqa: F401
    aurc,
    ause,
    coverage_at_risk,
    risk_coverage_curve,
    selective_prediction_report,
)
from python.eval.c6_ood_detection import (  # noqa: F401
    detection_accuracy_at_best_threshold,
    fpr_at_tpr,
    ood_aupr,
    ood_auroc,
    ood_detection_report,
)
from python.eval.metrics import (  # noqa: F401
    accuracy,
    brier_multiclass,
    compute_all_metrics,
    expected_calibration_error,
    jensen_shannon_divergence,
    macro_f1,
    nll_multiclass,
)
from python.eval.post_hoc_temperature_scaling import (  # noqa: F401
    FitResult,
    fit_temperature,
)
from python.eval.stats_utils import (  # noqa: F401
    BootstrapResult,
    McNemarResult,
    bootstrap_ci,
    holm_bonferroni,
    mcnemar_test,
    paired_bootstrap_diff_ci,
    two_way_anova_from_frames,
)

__all__ = [
    "calibration_report",
    "maximum_calibration_error",
    "reliability_diagram",
    "align_predictions_to_subset",
    "build_5ann_robustness_report",
    "jsd_per_sample",
    "kl_per_sample",
    "soft_label_report",
    "tv_per_sample",
    "two_way_anova",
    "category_rho_report",
    "decompose_uncertainty",
    "pearson_r",
    "per_category_uncertainty",
    "spearman_rho",
    "uncertainty_report",
    "aurc",
    "ause",
    "coverage_at_risk",
    "risk_coverage_curve",
    "selective_prediction_report",
    "detection_accuracy_at_best_threshold",
    "fpr_at_tpr",
    "ood_aupr",
    "ood_auroc",
    "ood_detection_report",
    "accuracy",
    "brier_multiclass",
    "compute_all_metrics",
    "expected_calibration_error",
    "jensen_shannon_divergence",
    "macro_f1",
    "nll_multiclass",
    "FitResult",
    "fit_temperature",
    "BootstrapResult",
    "McNemarResult",
    "bootstrap_ci",
    "holm_bonferroni",
    "mcnemar_test",
    "paired_bootstrap_diff_ci",
    "two_way_anova_from_frames",
]
