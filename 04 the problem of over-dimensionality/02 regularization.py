# import sys; sys.path.insert(0, "04 the problem of over-dimensionality/")

import numpy as np
import polars as pl
from ISLP import load_data
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepInteract,
    StepNormalize,
    StepOneHot,
)
from mlfeatures import Selectors as s
from plotnine import *
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from utils import tidy_cv_results

# Hitters DATA and the PROBLEM ---------------------------------

Hitters = pl.from_pandas(load_data("Hitters")).drop_nulls("Salary")

# Split:
Hitters_train, Hitters_test = train_test_split(
    Hitters, train_size=0.7, random_state=20270101
)
# Our data is REALLY SMALL such that splitting the data to train and test might
# leave us with very small datasets.


recipe = (
    Recipe(target="Salary")
    # For regularization methods, we can use one-hot encoding: each level of the
    # factor gets its own column. Coefficients are interpreted as deviations from
    # the *mean*.
    .add(StepOneHot(s.nominal_features()))
    # Let's add an interaction here:
    # (HmRun by each of the League columns - StepInteract creates all the
    # pairwise products of the columns it gets, so we call it twice)
    .add(StepInteract(["HmRun", "League_A"], keep_original_cols=True))
    .add(StepInteract(["HmRun", "League_N"], keep_original_cols=True))
    # IMPORTANT! scale the variables as part of the pre-processing
    # (StepNormalize centers and scales)
    .add(StepNormalize(s.numeric_features()))
)


# OLS ----------------------------------
# Use for comparison

ols_pipeline = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe)),
        ("regressor", LinearRegression()),
    ]
)

X_train = Hitters_train.drop("Salary")
y_train = Hitters_train["Salary"]

ols_pipeline.fit(X_train, y_train)

# Ridge Regression -------------------------

# We will perform ridge regression and the lasso in order to predict Salary on
# the Hitters data.

# Ofc the lambda parameter here is called... alpha.
help(Ridge)

ridge_pipeline = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe)),
        ("regressor", Ridge()),
    ]
)


## Tune ------------------------------------

# Let's tune the PENALTY.
# Let's choose a range for alpha values.
ridge_grid = {
    "regressor__alpha": np.logspace(-2, 7, 20)  # values on the log10 scale
}

# Using 10-fold CV:
cv_10folds = KFold(n_splits=10, shuffle=True, random_state=20270101)

# Define the metrics to use for validation
scoring = {
    "r2": make_scorer(r2_score),
    "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
}


# Tune the model
ridge_tuned = GridSearchCV(
    ridge_pipeline,
    param_grid=ridge_grid,
    cv=cv_10folds,
    refit="rmse",
    n_jobs=-1,  # use all available cores
    scoring=scoring,
)
ridge_tuned.fit(X_train, y_train)


(
    ggplot(
        tidy_cv_results(ridge_tuned),
        aes(x="regressor__alpha", y="score"),
    )
    + geom_line()
    + geom_point()
    + facet_wrap("~ metric", scales="free_y", ncol=3)
    + labs(x="Alpha (Penalty)", y="Metric Value", title="Tuning Results")
    + scale_x_log10()
    + theme_minimal()
    + theme(figure_size=(15, 4))
).show()

display(ridge_tuned.best_params_)


## The final model ------------------------------------------------------

# The final model is already fitted with the best parameters during GridSearchCV
ridge_fit = ridge_tuned.best_estimator_

# We can extract the model's coefficients:
features_names = ridge_fit.named_steps["preprocessor"].get_feature_names_out()

# Compare the coefficients of the ridge model to those of the OLS model:
pl.DataFrame(
    {
        "feature": features_names,
        "ols coef": ols_pipeline.named_steps["regressor"].coef_,
        "ridge coef": ridge_fit.named_steps["regressor"].coef_,
    }
).show(None)

# (See R code for a demo of how to visualize the coefficients' shrinkage.)

# We can see that the Ridge penalty shrank all coefficients, but didn't set any
# of them exactly to zero. Ridge regression does not perform variable selection!
#
# This may not be a problem for prediction accuracy, but it can create a
# challenge in model interpretation in settings in which the number of variables
# is large.

# The lasso method overcomes this disadvantage...

# The Lasso -------------------------------------

# As with ridge regression, the lasso shrinks the coefficient estimates towards
# zero. However, Lasso's penalty also force some of the coefficient estimates to
# be exactly equal to zero (when alpha is sufficiently large). Hence, performs
# variable selection.

# We will once again train the model, but we will use Lasso instead of Ridge.
# Other than that change, we proceed just as we did in fitting a ridge model.

lasso_pipeline = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe)),
        ("regressor", Lasso(max_iter=100_000)),
    ]
)


## Tune ---------------------------------------------------------

# The lasso penalty is on a different scale than the ridge one - its
# coefficients reach 0 at much smaller values.
lasso_grid = {"regressor__alpha": np.logspace(-2, 3, 20)}

# Tune the model
lasso_tuned = GridSearchCV(
    lasso_pipeline,
    param_grid=ridge_grid,
    cv=cv_10folds,
    refit="rmse",
    n_jobs=-1,  # use all available cores
    scoring=scoring,
)
lasso_tuned.fit(X_train, y_train)

(
    ggplot(
        tidy_cv_results(lasso_tuned),
        aes(x="regressor__alpha", y="score"),
    )
    + geom_line()
    + geom_point()
    + facet_wrap("~ metric", scales="free_y", ncol=3)
    + labs(x="Alpha (Penalty)", y="Metric Value", title="Tuning Results")
    + scale_x_log10()
    + theme_minimal()
    + theme(figure_size=(15, 4))
).show()

display(lasso_tuned.best_params_)


## The final model ------------------------------------------------------

lasso_fit = lasso_tuned.best_estimator_

# We can see that depending on the choice of tuning parameter, more coefficients
# will be EXACTLY equal to zero:
pl.DataFrame(
    {
        "feature": features_names,
        "ols coef": ols_pipeline.named_steps["regressor"].coef_,
        "ridge coef": ridge_fit.named_steps["regressor"].coef_,
        "lasso coef": lasso_fit.named_steps["regressor"].coef_,
    }
).show(None)


# Elastic Net---------------------------------------------------------------

# Elastic Net emerged as a result of critique on lasso, whose variable selection
# can be too dependent on data and thus unstable. The solution is to combine the
# penalties of ridge regression and lasso to get the best of both worlds.
# l1_ratio is the mixing parameter between ridge (l1_ratio=0) and lasso
# (l1_ratio=1). That is, for Elastic Net there are two parameters to tune: alpha
# and l1_ratio.

enet_pipeline = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe)),
        ("regressor", ElasticNet(max_iter=100_000)),
    ]
)


## Tune ---------------------------------------------------------

# (scikit-learn does not recommend an l1_ratio of 0 - use Ridge for that.)
enet_grid = {
    "regressor__alpha": np.logspace(-2, 3, 15),
    "regressor__l1_ratio": np.linspace(0.01, 1, 10),
}

# Tune the model
enet_tuned = GridSearchCV(
    enet_pipeline,
    param_grid=enet_grid,
    cv=cv_10folds,
    scoring=scoring,
    refit="rmse",
    n_jobs=-1,
)
enet_tuned.fit(X_train, y_train)

(
    ggplot(
        tidy_cv_results(enet_tuned),
        aes(
            x="regressor__alpha",
            y="score",
            color="factor(regressor__l1_ratio)",
        ),
    )
    + geom_line()
    + geom_point()
    + facet_wrap("~ metric", scales="free_y", ncol=3)
    + labs(x="Alpha (Penalty)", y="Metric Value", title="Tuning Results")
    + scale_x_log10()
    + theme_minimal()
    + theme(figure_size=(15, 4))
).show()


display(enet_tuned.best_params_)
# What about the one SE rule?


## The final model --------------------------------------------

enet_fit = enet_tuned.best_estimator_

pl.DataFrame(
    {
        "feature": features_names,
        "ols coef": ols_pipeline.named_steps["regressor"].coef_,
        "ridge coef": ridge_fit.named_steps["regressor"].coef_,
        "lasso coef": lasso_fit.named_steps["regressor"].coef_,
        "enet coef": enet_fit.named_steps["regressor"].coef_,
    }
).show(None)


# Compare performance ---------------------------------------------------------

# EVALUATE the performance on the TEST set, associated with each of the models:
X_test = Hitters_test.drop("Salary")
y_test = Hitters_test["Salary"]


for name, fit in {
    "ridge": ridge_fit,
    "lasso": lasso_fit,
    "enet": enet_fit,
    "ols": ols_pipeline,
}.items():
    print(f"\nEvaluating {name} model:")
    y_pred = fit.predict(X_test)
    print(f" R2: {r2_score(y_test, y_pred):.3f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.3f}")
