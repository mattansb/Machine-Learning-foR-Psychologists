# import sys; sys.path.insert(0, "02 cross validation/")

import numpy as np
import polars as pl
from ISLP import load_data
from mlfeatures import Recipe, RecipeTransformer, StepDummy, StepNormalize
from mlfeatures import Selectors as s
from plotnine import *
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

# Read more about model comparisons using resampling here:
# https://www.tmwr.org/compare
# The basic idea behind model comparison with k-folds, is that we can measure
# the OOS performance of each model on each of the folds. Some folds might (by
# chance) be harder / easier to predict for across models, so these are paired
# measures of fit, but each fold is independent (insofar as they _are_ part of a
# set) so we can use rather standard procedures for comparing models across
# paired samples.

# The data -----------------------------------------------------------

Auto = pl.from_pandas(load_data("Auto")).with_columns(
    pl.col(["cylinders", "origin"]).cast(pl.String).cast(pl.Categorical)
)
display(Auto.schema)


## Data splitting ----------------------------------------

# We will be using the training set for both tuning (within-model comparison) and
# model comparison (between-model comparison). The test set will be used only at
# the end to get a final estimate of selected model performance.

Auto_train, Auto_test = train_test_split(
    Auto, train_size=0.7, random_state=20251202
)

## Get resampled results --------------------------------------------------

y_train = Auto_train["mpg"]
X_train = Auto_train.drop(["mpg"])

### Model 1: Linear regression --------------------------------------------

# Simple linear regression with two predictors

linreg_spec = LinearRegression()
# We don't even need a preprocessor for this simple model...

# (No tuning needed.)

# Split data:
cv_compare = KFold(n_splits=10, shuffle=True, random_state=20251201)
# We will use these folds for ALL the models - then we can compare the models'
# performance on a fold-wise basis!

# These are the metrics we're interested in:
scoring = {
    "r2": make_scorer(r2_score),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
}

# We will use cross_validate() function. This function doesn't actually
# return a fitted model - it just computes a set of performance metrics across
# the resamples.
linreg1_oos = cross_validate(
    linreg_spec,
    X_train.select(["horsepower", "weight"]),
    y_train,
    cv=cv_compare,
    scoring=scoring,
)

print("\nModel 1 (Linear Regression - simple):")
linreg1_results = pl.DataFrame(linreg1_oos).with_columns(
    pl.Series("fold", range(10))
)
display(linreg1_results)

### Model 2: Linear regression --------------------------------------------

# More complex linear regression with all predictors

recipe = Recipe(target="mpg").add(StepDummy(s.categorical_features()))

linreg2_pipeline = Pipeline(
    steps=[
        ("preprocessor", RecipeTransformer(recipe)),
        ("regressor", linreg_spec),
    ]
)

# (No tuning needed.)

linreg2_oos = cross_validate(
    linreg2_pipeline,
    X_train,
    y_train,
    cv=cv_compare,  # We are using the SAME resamples!
    scoring=scoring,
)

print("\nModel 2 (Linear Regression - Complex):")
linreg2_results = pl.DataFrame(linreg2_oos).with_columns(
    pl.Series("fold", range(10))
)
display(linreg2_results)


### Model 3: KNN --------------------------------------------

# Add normalization for numeric features - required for KNN!
recipe3 = recipe.add(StepNormalize(s.numeric_features()))

knn_spec = KNeighborsRegressor()

knn_pipeline = Pipeline(
    steps=[
        ("preprocessor", RecipeTransformer(recipe3)),
        ("regressor", knn_spec),
    ]
)


#### Tune the model --------------------------

param_grid = {"regressor__n_neighbors": [5, 15, 25, 35, 50, 75, 100]}

# Note we're using a different set of splits! This is a single k-fold CV which
# can protect against overfitting during model selection later.
cv_tune = KFold(n_splits=10, shuffle=True, random_state=20251202)

knn_tuner = GridSearchCV(
    knn_pipeline,
    param_grid=param_grid,
    cv=cv_tune,
    scoring=scoring,
    refit="mae",
    n_jobs=-1,
    return_train_score=False,
)

knn_tuner.fit(X_train, y_train)

# Visualize tuning results
results_knn = (
    pl.DataFrame(knn_tuner.cv_results_)
    .unpivot(
        on=["mean_test_r2", "mean_test_mae"],
        index=["param_regressor__n_neighbors"],
        variable_name="metric",
        value_name="score",
    )
    .with_columns(
        # Adjust RMSE and MAE to be positive for plotting
        # (since they were negative for scoring)
        score=pl.when(pl.col("metric").is_in(["mean_test_mae"]))
        .then(-pl.col("score"))
        .otherwise(pl.col("score")),
        # Rename metrics for better labels
        metric=pl.col("metric").replace(
            {
                "mean_test_r2": "Rsq",
                "mean_test_mae": "MAE",
            }
        ),
    )
)

p_tune = (
    ggplot(results_knn, aes(x="param_regressor__n_neighbors", y="score"))
    + geom_line(size=1)
    + geom_point(size=3)
    + facet_wrap("~ metric", scales="free_y")
    + labs(
        x="K (neighbors)", y="Score", title="Tuning Results: Performance vs K"
    )
    + theme_minimal()
    + theme(figure_size=(12, 4))
)
p_tune.show()

# Selecting by the one-SE rule also protects us from overfitting:
from utils import OneSERule

one_se = OneSERule(
    by="param_regressor__n_neighbors",
    ascending=False,
    scorer="mae",
)

params_one_se = one_se.params(knn_tuner.cv_results_)
print(f"\none-SE parameters: {params_one_se}")

#### Get OOS results -----------------------

knn_pipeline.set_params(
    regressor__n_neighbors=params_one_se["param_regressor__n_neighbors"]
)

knn_oos = cross_validate(
    knn_pipeline,
    X_train,
    y_train,
    # Note we're using the same splits as models 1 and 2!
    cv=cv_compare,
    scoring=scoring,
)

print("\nModel 3 (KNN):")
knn_results = pl.DataFrame(knn_oos).with_columns(pl.Series("fold", range(10)))
display(knn_results)


## Compare the resampled performance ------------------------------------------------
# We're actually doing two things with this:
# 1. We are getting CV estimates of the OOS performance of the models.
# 2. Because we used the *same* folds, we can compare the models in a paired
#    fashion!

### Plot -----------------

cv_results = {
    "linear1": linreg1_results,
    "linear2": linreg2_results,
    "knn": knn_results,
}

# Combine all results
cv_results_long = pl.concat(
    [df.with_columns(model=pl.lit(name)) for name, df in cv_results.items()]
).unpivot(
    # Reshape for plotting
    on=["test_r2", "test_mae"],
    index=["fold", "model"],
    variable_name="metric",
    value_name="score",
)


# Summary statistics
cv_summary = cv_results_long.group_by(["model", "metric"]).agg(
    mean=pl.col("score").mean(),
    std_err=pl.col("score").std() / pl.len().sqrt(),
)

# Plot:
p = (
    ggplot(cv_results_long, aes(x="model", y="score"))
    + facet_wrap("~ metric", scales="free_y")
    # fold-data
    + geom_line(
        aes(group="factor(fold)"),
        size=0.5,
    )
    # Summary points with error bars
    + geom_pointrange(
        aes(
            y="mean",
            ymin="mean - std_err",
            ymax="mean + std_err",
            color="model",
        ),
        data=cv_summary,
    )
    + labs(x="Model", y="Value", title="Cross-validation results across folds")
    + theme_minimal()
    + theme(figure_size=(14, 5))
)
p.show()


### Contrast ----------------

# Calculate paired differences
cv_compare_lin2_knn = pl.DataFrame(
    {
        "fold": range(10),
        "r2_linear2": linreg2_results["test_r2"],
        "r2_KNN": knn_results["test_r2"],
        "mae_linear2": linreg2_results["test_mae"],
        "mae_KNN": knn_results["test_mae"],
    }
).with_columns(
    diff_r2=pl.col("r2_linear2") - pl.col("r2_KNN"),
    diff_mae=pl.col("mae_linear2") - pl.col("mae_KNN"),
)


# Summary of differences
print("\n" + "=" * 60)
print("Comparison: Linear2 vs KNN")
print("=" * 60)
for metric in ["r2", "mae"]:
    diff_col = f"diff_{metric}"
    mean_diff = cv_compare_lin2_knn[diff_col].mean()
    se_diff = cv_compare_lin2_knn[diff_col].std() / np.sqrt(
        cv_compare_lin2_knn.height
    )
    lb = mean_diff - 1.96 * se_diff
    ub = mean_diff + 1.96 * se_diff

    print(
        f"A diff of {mean_diff:.4f} in {metric.upper()}, 95% CI[{lb:.4f}, {ub:.4f}]"
    )

# Other uses for the resampled results --------------------------------

# It can often be interesting to see not only which model is better, but also
# where different models fail.

# scikit-learn's cross_validate doesn't return individual predictions by
# default. We can use cross_val_predict to get OOS predictions:

linreg2_predictions = cross_val_predict(
    linreg2_pipeline, X_train, y_train, cv=cv_compare
)

knn_predictions = cross_val_predict(
    knn_pipeline, X_train, y_train, cv=cv_compare
)

## 1. Comparing error distributions --------------------------------

errors_linreg2 = y_train - linreg2_predictions
errors_knn = y_train - knn_predictions

# Create dataframe for plotting
errors_df = pl.concat(
    [
        pl.DataFrame(
            {"error": errors_linreg2, "model": "Linear Reg\n(complex)"}
        ),
        pl.DataFrame({"error": errors_knn, "model": "KNN"}),
    ]
)

p_errors = (
    ggplot(errors_df, aes(x="error", fill="model"))
    + geom_histogram(
        aes(y=after_stat("density")), bins=30, alpha=0.6, position="identity"
    )
    + geom_vline(xintercept=0, color="black", linetype="solid", size=1)
    + labs(
        x="mpg - $\\hat{mpg}$",
        y="Density",
        title="Comparing Error Distributions",
    )
    + scale_fill_manual(
        values={"Linear Reg\n(complex)": "#ff7f0e", "KNN": "#2ca02c"}
    )
    + theme_minimal()
    + theme(figure_size=(10, 6))
)
p_errors.show()
# It seems that the KNN gives more negative errors (tends to overestimate mpg).

# Have we selected a model?
# Time to see how it performs on the test set!
# ...

## 2. Sub-sample performance -------------------------------------
# Slicing / fairness analyses

# We can also look at group performance indices:

# Add the original variables back in:
train_with_preds = X_train.with_columns(
    mpg=y_train,
    pred_linreg2=pl.Series(linreg2_predictions),
    pred_knn=pl.Series(knn_predictions),
).with_columns(
    # Group by origin and high/low mpg
    high_mpg=pl.col("mpg") >= pl.col("mpg").median(),
    error_linreg2=pl.col("mpg") - pl.col("pred_linreg2"),
)

# R^2 = 1 - SSE / SST, computed within each group
group_performance = (
    train_with_preds.group_by(["origin", "high_mpg"])
    .agg(
        r2_linreg2=1
        - (pl.col("error_linreg2") ** 2).sum()
        / ((pl.col("mpg") - pl.col("mpg").mean()) ** 2).sum()
    )
    .sort("r2_linreg2")
)
print("\nRsq by origin and MPG level (Linear Reg 2):")
display(group_performance)

# Visualize errors by group
p_errors_by_group = (
    ggplot(
        train_with_preds, aes(x="origin", y="error_linreg2", fill="high_mpg")
    )
    + geom_violin(alpha=0.7)
    + geom_hline(yintercept=0, color="black", linetype="dashed", size=1)
    + labs(
        x="Origin",
        y="mpg - $\\hat{mpg}$",
        title="Prediction Errors by Origin and MPG Level",
        fill="High MPG",
    )
    + theme_minimal()
    + theme(figure_size=(10, 6))
)

p_errors_by_group.show()
# We can see that the model tends to fail the most for cars from Europe with
# high MPG, and least for American cars with low MPG.

# etc...
# Group by horsepower tertiles
train_with_preds = train_with_preds.with_columns(
    hp_group=pl.col("horsepower").qcut(3, labels=["Low", "Med", "High"])
)
group_performance_hp = (
    train_with_preds.group_by("hp_group")
    .agg(
        r2_linreg2=1
        - (pl.col("error_linreg2") ** 2).sum()
        / ((pl.col("mpg") - pl.col("mpg").mean()) ** 2).sum()
    )
    .sort("hp_group")
)
print("\nRsq by horsepower group (Linear Reg 2):")
display(group_performance_hp)
