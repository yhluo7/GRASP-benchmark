"""Model-term recovery and Monte Carlo summaries used by the benchmark."""

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

PREDICTION_METRICS = ("auroc", "auprc", "brier", "log_loss", "fit_seconds")


def prediction_metrics(y_true, probabilities):
    return dict(auroc=float(roc_auc_score(y_true, probabilities)),
                auprc=float(average_precision_score(y_true, probabilities)),
                brier=float(brier_score_loss(y_true, probabilities)),
                log_loss=float(log_loss(y_true, probabilities, labels=[0, 1])))

RECOVERY_FIELDS = (
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "support_f1",
    "exact_recovery",
)
SUPPORT_METRICS = (
    "n_groups",
    "n_columns",
    *RECOVERY_FIELDS,
    "any_selection",
    "variable_reduction",
    "selection_seconds",
    "budget_exhausted",
    "lambda_boundary",
)


def support_recovery(selected_terms, true_terms, total_terms=None):
    selected, truth = set(selected_terms), set(true_terms)
    if not truth or (total_terms is not None and len(selected | truth) > total_terms):
        raise ValueError("Invalid support sets or total number of model terms")
    tp, fp, fn = len(selected & truth), len(selected - truth), len(truth - selected)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn),
        support_f1=2 * tp / (2 * tp + fp + fn),
        exact_recovery=int(selected == truth),
    )


def mc_interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    mean = float(values.mean()) if n else None
    sd = float(values.std(ddof=1)) if n >= 2 else None
    half = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n >= 2 else None
    # Keep the original t limits, including limits outside the metric's range.
    return dict(
        n=n,
        mean=mean,
        sd=sd,
        ci_low=mean - half if half is not None else None,
        ci_high=mean + half if half is not None else None,
        mcse=sd / np.sqrt(n) if sd is not None else None,
    )


def wilson_interval(successes, n):
    if n == 0:
        return dict(n=0, mean=None, mcse=None, ci_low=None, ci_high=None)
    z = 1.959963984540054
    p, denominator = successes / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return dict(
        n=n,
        mean=p,
        mcse=np.sqrt(p * (1 - p) / n),
        ci_low=center - half,
        ci_high=center + half,
    )


def selection_metrics(result, mapping, truth):
    groups = result.selected_groups
    return dict(
        n_groups=len(groups),
        n_columns=len(result.selected_columns),
        **support_recovery(groups, truth, len(mapping)),
        any_selection=int(bool(groups)),
        variable_reduction=1 - len(groups) / len(mapping),
        selection_seconds=result.elapsed_seconds,
        budget_exhausted=result.budget_exhausted,
        lambda_boundary=result.lambda_boundary,
        solver_status=result.solver_status,
    )


def summarize(selection_df, prediction_df=None, reference_df=None):
    keys = ["series", "scenario", "truth_unit", "method", "readout"]
    summary = []
    prediction = pd.concat([d for d in (prediction_df, reference_df) if d is not None], ignore_index=True) if prediction_df is not None or reference_df is not None else pd.DataFrame()
    for metrics, fields in ((selection_df, SUPPORT_METRICS), (prediction, PREDICTION_METRICS)):
        if metrics.empty:
            continue
        for values, group in metrics.groupby(keys, sort=False):
            identity = dict(zip(keys, values))
            for metric in fields:
                valid = pd.to_numeric(group.loc[group.status == "completed", metric], errors="coerce").dropna()
                estimate = wilson_interval(int(valid.sum()), len(valid)) if metric == "any_selection" else mc_interval(valid)
                summary.append(
                    dict(identity, metric=metric, planned=len(group),
                         succeeded=int(group.status.eq("completed").sum()), **estimate)
                )
    return pd.DataFrame(summary)
