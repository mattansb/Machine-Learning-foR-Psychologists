import numpy as np
import polars as pl
from mlfeatures import Recipe, RecipeTransformer, StepDrop, StepDummy, StepOther
from mlfeatures import Selectors as s
from mlfeatures.data import hotels
from plotnine import *
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    make_scorer,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

# We will use the hotel_rates dataset:
hotel_rates = hotels.with_columns(
    pl.col(["country", "assigned_room_type"]).cast(pl.Categorical)
)
print(hotel_rates.schema)

# This data has *REPEATED MEASURES* from many countries
print(hotel_rates["country"].n_unique())

# This means we need to take care when splitting the data - both for the initial
# split and any CV/bootstrap.

# For this demo, we'll use data from the first 15 countries:
first_countries = hotel_rates["country"].unique().sort()[:15]
hotel_rates = hotel_rates.filter(
    pl.col("country").is_in(first_countries.implode())
)


# Initial split --------------------------------------------------------------

# PROBLEM: Standard train/test split ignores grouping structure
# Using a standard split:
ht_train_standard, ht_test_standard = train_test_split(
    hotel_rates, train_size=(2 / 3), random_state=111
)

# Check if test countries appear in training set
has_overlap = (
    ht_test_standard["country"]
    .is_in(ht_train_standard["country"].implode())
    .any()
)
print(f"Countries overlap between train and test: {has_overlap}")
# This is a problem! We have data leakage.

# https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_indices.html#sphx-glr-auto-examples-model-selection-plot-cv-indices-py


# SOLUTION: Use grouped split to respect data structure
# GroupShuffleSplit ensures entire groups (countries) are kept together
splitter_grouped = GroupShuffleSplit(
    n_splits=1, train_size=(2 / 3), random_state=111
)

# Get indices for train/test split that respect country grouping
train_idx, test_idx = next(
    splitter_grouped.split(hotel_rates, groups=hotel_rates["country"])
)

# Create train and test sets
ht_train = hotel_rates[train_idx]
ht_test = hotel_rates[test_idx]

# Verify no country overlap
has_overlap_grouped = (
    ht_test["country"].is_in(ht_train["country"].implode()).any()
)
print(f"Countries overlap with grouped split: {has_overlap_grouped}")
# Perfect! No countries in the test set appear in the training set.


# Assessing OOS performance using CV -----------------------------------------
# One way to assess the out-of-sample (oos) performance of a model is to use
# cross-validation. This is done by splitting the data into k-folds, training
# the model on k-1 of the folds and validating on the remaining fold. By doing
# this we can get the mean oos performance, but also the between fold
# variability (as realized in the standard error).

# We will be using a linear regression here, looking at R2 and RMSE, but the
# same principles apply to other models and metrics.


# Pool rare room types (and any room type unseen in training) into "other",
# then dummy code. Without this, a room type that is missing from the training
# folds would give NaNs when predicting on the held-out fold.
recipe = (
    Recipe(
        target="average_daily_rate",
        features=[
            "adults",
            "children",
            "total_of_special_requests",
            "assigned_room_type",
        ],
    )
    .add(StepDrop(~s.has_role("feature") & ~s.has_role("target")))
    .add(StepOther(s.col("assigned_room_type")))
    .add(StepDummy(s.col("children", "assigned_room_type")))
)

linreg_pipe = Pipeline(
    steps=[
        ("preproc", RecipeTransformer(recipe)),
        ("regressor", LinearRegression()),
    ]
)

scorers_reg = {
    "rsq": make_scorer(r2_score),
    "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
}

## Standard CV (IGNORING grouping structure) -----------------------------

# Standard K-Fold CV - doesn't consider grouping
folds_standard = KFold(n_splits=5, shuffle=True, random_state=111)

# Run cross-validation
linreg_cv_standard = cross_validate(
    estimator=linreg_pipe,
    X=ht_train.drop(["average_daily_rate"]),
    y=ht_train["average_daily_rate"],
    cv=folds_standard,
    scoring=scorers_reg,
    return_train_score=False,
    n_jobs=-1,
)
# PROBLEM: Data from each country are scattered across folds
# This can lead to overoptimistic performance estimates

## Grouped CV (RESPECTING grouping structure) -----------------------------

# GroupKFold CV - keeps entire groups together
folds_grouped = GroupKFold(n_splits=5)

# Run cross-validation with grouped folds
linreg_cv_grouped = cross_validate(
    estimator=linreg_pipe,
    X=ht_train.drop(["average_daily_rate"]),
    y=ht_train["average_daily_rate"],
    cv=folds_grouped,
    groups=ht_train["country"],  # Specify the grouping variable
    scoring=scorers_reg,
    return_train_score=False,
    n_jobs=-1,
)
# SOLUTION: Each country appears in only one fold
# This gives more realistic performance estimates


## Compare standard vs grouped CV -------------------------------

# Combine results from both CV approaches
cv_standard_df = pl.DataFrame(linreg_cv_standard).with_columns(
    Approach=pl.lit("Grouping Ignored")
)
cv_grouped_df = pl.DataFrame(linreg_cv_grouped).with_columns(
    Approach=pl.lit("Grouping Respected")
)

cv_results = (
    pl.concat([cv_standard_df, cv_grouped_df])
    .group_by("Approach", maintain_order=True)
    .agg(
        pl.col("test_rsq", "test_rmse").mean().name.suffix("_mean"),
        (pl.col("test_rsq", "test_rmse").std() / pl.len().sqrt()).name.suffix(
            "_std_err"
        ),
    )
)

print("\nComparison of CV approaches:")
print(cv_results)
# - Ignoring grouping leads to OVERESTIMATION of model performance
# - Ignoring grouping leads to UNDERESTIMATION of uncertainty (smaller SE)
# - The grouped approach gives more realistic estimates!

# True OOS Performance --------------------------------------------------

# Train models using both splitting approaches
linreg_standard = clone(linreg_pipe).fit(
    ht_train_standard.drop(["average_daily_rate"]),
    ht_train_standard["average_daily_rate"],
)
linreg_grouped = clone(linreg_pipe).fit(
    ht_train.drop(["average_daily_rate"]), ht_train["average_daily_rate"]
)

# Get predictions on the matching test set of each split:
# - the standard split's model is tested on its own (leaky) test set
# - the grouped split's model is tested on its own (countries never seen) test set
y_test_standard = ht_test_standard["average_daily_rate"]
y_pred_standard = linreg_standard.predict(
    ht_test_standard.drop(["average_daily_rate"])
)
y_pred_grouped = linreg_grouped.predict(ht_test.drop(["average_daily_rate"]))

# Calculate performance metrics
print("\nTest set performance (Grouping Ignored):")
print(f"  Rsq: {r2_score(y_test_standard, y_pred_standard):.4f}")
print(
    f"  RMSE: {root_mean_squared_error(y_test_standard, y_pred_standard):.4f}"
)

print("\nTest set performance (Grouping Respected):")
print(f"  Rsq: {r2_score(ht_test['average_daily_rate'], y_pred_grouped):.4f}")
print(
    f"  RMSE: {root_mean_squared_error(ht_test['average_daily_rate'], y_pred_grouped):.4f}"
)
# Again: ignoring grouping overestimates true OOS performance!

# Create dataframe for plotting predictions
pred_df = pl.DataFrame(
    {
        "predicted": np.concatenate([y_pred_standard, y_pred_grouped]),
        "actual": np.concatenate(
            [
                y_test_standard.to_numpy(),
                ht_test["average_daily_rate"].to_numpy(),
            ]
        ),
        "approach": (
            ["Grouping Ignored"] * len(y_pred_standard)
            + ["Grouping Respected"] * len(y_pred_grouped)
        ),
    }
)

p_predictions = (
    ggplot(pred_df, aes(x="actual", y="predicted", color="approach"))
    + geom_point(alpha=0.6, size=2)
    + geom_abline(linetype="dashed", size=1)
    + theme_minimal()
)
p_predictions.draw(show=True)
