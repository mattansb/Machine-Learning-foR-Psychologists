import numpy as np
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


def extract_dr_coef(fit):
    """Coefficients (for the original features) of a fitted pipeline with
    steps "preprocessor" (a RecipeTransformer), a dimension reduction step
    ("PCA", or "PLS" - a PLSRegression) and, for PCA, a "regressor".

    Note the features were all scaled, so these values are partially
    standardized coefficients (they're not scaled with respect to y, only to
    X).
    """
    steps = fit.named_steps
    if "PCA" in steps:
        # The components are linear combinations of the features, so the
        # coefficients of the features are the loadings times the PC coefs.
        beta = steps["PCA"].components_.T @ steps["regressor"].coef_
    else:
        beta = np.ravel(steps["PLS"].coef_)

    return pl.DataFrame(
        {
            "feature": steps["preprocessor"].get_feature_names_out(),
            "coef": beta,
        }
    )


# One-SE rule (same as in lesson 02) --------------------------------------


def _as_dict(cv_results):
    """Convert `cv_results_` (dict), or a pandas / polars frame of it, to a dict
    of numpy arrays."""
    if hasattr(cv_results, "columns"):  # pandas and polars DataFrames
        return {col: np.asarray(cv_results[col]) for col in cv_results.columns}
    return {key: np.ma.getdata(val) for key, val in cv_results.items()}


class OneSERule:
    """
    Select the least complex model within one standard error of the best one.

    An instance is callable, so it can be passed directly as
    `GridSearchCV(refit=...)`.

    Parameters
    ----------
    by : str or list of str
        Columns of `cv_results` (e.g., "param_regressor__n_neighbors") that
        define complexity. Candidates are ordered by them, and the first one is
        taken as the least complex.
    ascending : bool or list of bool
        Sort direction for each of `by`.
    scorer : str, optional
        Name of scorer (`mean_test_{scorer}`). None for a single, unnamed
        scorer.
    greater_is_better : bool
        Is more better? Note that sklearn negates the scores of "loss" scorers
        (e.g., "neg_root_mean_squared_error"), so for these `mean_test_*` is
        already "more is better" and this should be left as True.
    n_fold : int, optional
        Number of folds used. If None, it is inferred from `cv_results`.
    """

    def __init__(
        self,
        by,
        ascending,
        scorer=None,
        greater_is_better=True,
        n_fold=None,
    ):
        self.by = [by] if isinstance(by, str) else list(by)
        self.ascending = (
            [ascending] * len(self.by)
            if isinstance(ascending, bool)
            else list(ascending)
        )
        self.scorer = "score" if scorer is None else scorer
        self.greater_is_better = greater_is_better
        self.n_fold = n_fold

    def _n_fold(self, cv_results):
        if self.n_fold is not None:
            return self.n_fold
        pattern = f"_test_{self.scorer}"
        return sum(
            key.startswith("split") and key.endswith(pattern)
            for key in cv_results
        )

    def threshold(self, cv_results):
        """The lower/upper bound within 1 standard error of the best mean score."""
        cv_results = _as_dict(cv_results)
        means = cv_results[f"mean_test_{self.scorer}"]
        stds = cv_results[f"std_test_{self.scorer}"]

        best = means.argmax() if self.greater_is_better else means.argmin()
        se = stds[best] / np.sqrt(self._n_fold(cv_results))

        return means[best] - se if self.greater_is_better else means[best] + se

    def __call__(self, cv_results):
        """Index of the least complex model within one SE of the best."""
        cv_results = _as_dict(cv_results)
        means = cv_results[f"mean_test_{self.scorer}"]
        threshold = self.threshold(cv_results)

        if self.greater_is_better:
            candidates = np.flatnonzero(means >= threshold)
        else:
            candidates = np.flatnonzero(means <= threshold)

        # Rank each key (works for numbers and strings), flip for descending
        # order, and sort with the first key as the primary one.
        keys = []
        for col, asc in zip(self.by, self.ascending):
            ranks = np.unique(cv_results[col][candidates], return_inverse=True)[
                1
            ]
            keys.append(ranks if asc else -ranks)
        order = np.lexsort(keys[::-1])

        return int(candidates[order[0]])

    def params(self, cv_results):
        """Dict of the `by` values of the selected model."""
        cv_results = _as_dict(cv_results)
        idx = self(cv_results)
        values = {col: cv_results[col][idx] for col in self.by}
        return {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in values.items()
        }
