# import sys; sys.path.insert(0, "02 cross validation/")

import polars as pl
from ISLP import load_data
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDrop,
    StepDummy,
    StepNormalize,
)
from mlfeatures import Selectors as s
from plotnine import *
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

# The data and problem ----------------------------------------------------

# Wage dataset contains information about wage and other characteristics of 3000
# male workers in the Mid-Atlantic region.
Wage = pl.from_pandas(load_data("Wage"))
display(Wage.schema)

# Data Splitting (70%):
Wage_train, Wage_test = train_test_split(
    Wage, train_size=0.7, random_state=20251201
)

# We'll use KNN - but we will use resampling methods to find K!

# Tuning a KNN model -----------------------------------

## 1) Specify the model -------------------------------------------

# Define the model
# Note: we are setting n_neighbors to a placeholder that will later be tuned.
knn_spec = KNeighborsRegressor()

# Define the preprocessor
recipe = (
    Recipe(target="wage")
    # Remove logwage - we wouldn't want this! (why?)
    # Remove region - it has a single level
    .add(StepDrop(["logwage", "region"]))
    # First, dummy code categorical predictors
    .add(StepDummy(s.nominal_features()))
    # Then, standardize ALL predictors (including dummy coded ones)
    # KNN requires standardization of predictors
    .add(StepNormalize(s.numeric_features()))
)

# Create a pipeline
knn_pipeline = Pipeline(
    steps=[("preprocessor", RecipeTransformer(recipe)), ("regressor", knn_spec)]
)

display(knn_pipeline)


## 2) Tune the hyperparameters --------------------------------------------

# To tune a hyperparameter using resampling methods, we need to define:
# 1) A resampling method
# 2) What metrics to use for validation
# 3) How to search for different values of hyperparameters.

### Resampling and Metrics ----------------------------------
# We will use 10-fold CV.

# Define the resampling method (10-fold CV)
cv_folds = KFold(n_splits=10, shuffle=True, random_state=20251202)
# In each "set" we have 1890 obs. for training, and 210 obs. for validation.

# See more methods:
# https://scikit-learn.org/stable/modules/cross_validation.html

# For each fold we will compute the out-of-sample performance using the
# following metrics: R-squared, RMSE, MAE
scoring = {
    "r2": make_scorer(r2_score),
    "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
}


### Tuning method -------------------------------

# In this course we will be tuning by grid search via GridSearchCV function,
# that requires a grid input - predefined candidate values that will be used for
# model fitting and then validation on the validation set(s).

# Define the tuning grid
param_grid = {"regressor__n_neighbors": [5, 10, 50, 200]}

### Model tuning ----------------------------------

# Running many models can be time consuming. We can use parallel processing to
# speed this up with n_jobs parameter.

# Tune the model
knn_tuned = GridSearchCV(
    knn_pipeline,  # the model to re-fit
    param_grid=param_grid,
    cv=cv_folds,
    scoring=scoring,
    refit="rmse",  # which metric to use for selecting the best model
    n_jobs=-1,  # use all available cores
)

y_train = Wage_train["wage"]
X_train = Wage_train.drop(["wage"])

knn_tuned.fit(X_train, y_train)


#### View results ---------------------

# Extract the OOS results:
results_df = pl.DataFrame(knn_tuned.cv_results_)
print("\nCross-validation results:")
display(
    results_df.select(
        "param_regressor__n_neighbors",
        "mean_test_r2",
        "mean_test_rmse",
        "mean_test_mae",
    )
)

# We can visualize the tuning results more easily
results_long = results_df.unpivot(
    on=["mean_test_r2", "mean_test_rmse", "mean_test_mae"],
    index=["param_regressor__n_neighbors"],
    variable_name="metric",
    value_name="score",
).with_columns(
    # Adjust RMSE and MAE to be positive for plotting
    # (since they were negative for scoring)
    score=pl.when(pl.col("metric").is_in(["mean_test_rmse", "mean_test_mae"]))
    .then(-pl.col("score"))
    .otherwise(pl.col("score")),
    # Rename metrics for better labels
    metric=pl.col("metric").replace(
        {
            "mean_test_r2": "Rsq",
            "mean_test_rmse": "RMSE",
            "mean_test_mae": "MAE",
        }
    ),
)

p = (
    ggplot(
        results_long,
        aes(x="param_regressor__n_neighbors", y="score", group="metric"),
    )
    + geom_line()
    + geom_point()
    + facet_wrap("~ metric", scales="free_y", ncol=3)
    + labs(x="K (neighbors)", y="Metric Value", title="Tuning Results")
    + theme_minimal()
    + theme(figure_size=(15, 4))
)
p.show()


#### Select hyperparameter values ---------------------
# Select best model
print(f"\nBest parameters: {knn_tuned.best_params_}")
print(f"Best RMSE: {-knn_tuned.best_score_:.3f}")

# Or use the one-SE rule--
# The one-SE rule (selecting the simplest model within one standard error of the
# best model) is not directly implemented in scikit-learn - so we need a little
# helper:)
from utils import OneSERule

# This can also be passed to GridSearchCV(refit=one_se)
one_se = OneSERule(
    by="param_regressor__n_neighbors",
    ascending=False,
    scorer="rmse",
)

params_one_se = one_se.params(knn_tuned.cv_results_)
print(f"\none-SE parameters: {params_one_se}")
# See also:
# https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_refit_callable.html


## 3) Fit the final model -------------------------------------
# The final model is already fitted with the best parameters during GridSearchCV
knn_final_fit = knn_tuned.best_estimator_


# We can set the new parameter values:
knn_pipeline.set_params(
    regressor__n_neighbors=params_one_se["param_regressor__n_neighbors"]
)
# And retrain:
knn_pipeline.fit(X_train, y_train)


## 4) Predict and evaluate -------------------------------------------------
# On the test set.

y_test = Wage_test["wage"]
X_test = Wage_test.drop(["wage"])

y_pred_test = knn_final_fit.predict(X_test)

print("\n" + "=" * 60)
print("Test set performance:")
print("=" * 60)
print(f"Rsq: {r2_score(y_test, y_pred_test):.3f}")
print(f"RMSE: {root_mean_squared_error(y_test, y_pred_test):.3f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred_test):.3f}")
# Overall, not amazing...
