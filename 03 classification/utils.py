import polars as pl
import polars.selectors as cs


def tidy_cv_results(tuned):
    """Mean CV scores of a fitted GridSearchCV (with "r2" and "rmse" scorers) as
    a polars DataFrame: one column per tuned parameter (`params`, given without
    the "param_" prefix), plus `Rsq` and `RMSE` (RMSE made positive)."""
    return (
        pl.DataFrame(tuned.cv_results_)
        .select(cs.starts_with("param_") | cs.starts_with("mean_test_"))
        .unpivot(
            on=cs.starts_with("mean_test_"),
            index=cs.starts_with("param_"),
            variable_name="metric",
            value_name="score",
        )
        .rename(lambda col: col.removeprefix("param_"))
        .with_columns(pl.col("metric").str.replace("mean_test_", ""))
    )


import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    recall_score,
)


def j_index_score(y_true, y_pred):
    # Youden's J statistic = sensitivity + specificity - 1
    return 2 * balanced_accuracy_score(y_true, y_pred) - 1


def specificity_score(
    y_true, y_pred, pos_label=1, average="binary", sample_weight=None, **kwargs
):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = sorted(set(y_true) | set(y_pred))

    if average == "binary":
        neg_label = [c for c in labels if c != pos_label][0]
        return recall_score(
            y_true,
            y_pred,
            pos_label=neg_label,
            average="binary",
            sample_weight=sample_weight,
            **kwargs,
        )

    # Per-class specificity = recall of "not class c"
    per_class = np.array(
        [
            recall_score(
                y_true != c,
                y_pred != c,
                pos_label=True,
                average="binary",
                sample_weight=sample_weight,
                **kwargs,
            )
            for c in labels
        ]
    )

    if average is None:
        return per_class
    if average == "macro":
        return float(np.mean(per_class))
    if average == "weighted":
        # Weight by positive class support (standard sklearn weighted average)
        weights = [np.sum(y_true == c) for c in labels]
        return float(np.average(per_class, weights=weights))
    if average == "micro":
        # Stack all one-vs-rest "not c" comparisons and compute global recall
        y_true_ovr = np.concatenate([y_true != c for c in labels])
        y_pred_ovr = np.concatenate([y_pred != c for c in labels])
        sw_ovr = (
            np.tile(sample_weight, len(labels))
            if sample_weight is not None
            else None
        )
        return recall_score(
            y_true_ovr,
            y_pred_ovr,
            pos_label=True,
            average="binary",
            sample_weight=sw_ovr,
            **kwargs,
        )

    raise ValueError(f"Unsupported average='{average}'")
