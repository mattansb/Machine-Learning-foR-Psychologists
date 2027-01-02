import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from abess import LinearRegression as AbessLinearRegression
from ISLP import load_data
from mlfeatures import Recipe, RecipeTransformer, StepDummy
from mlfeatures import Selectors as s
from plotnine import *
from sklearn.base import clone
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import (
    KFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline

# Recommendation: read "Feature Selection Overview" on caret website:
# https://topepo.github.io/caret/feature-selection-overview.html

# Hitters DATA and the PROBLEM ---------------------------------
# (a REGRESSION problem)

# Hitters Dataset: Baseball Data from the 1986 and 1987 seasons
Hitters = pl.from_pandas(load_data("Hitters")).drop_nulls("Salary")
# A data frame with 263 observations of major league players on the following 20
# variables.

print(Hitters.shape)
print(Hitters.columns)
display(Hitters.schema)


# We wish to predict a baseball player's *Salary* on the basis of preformence
# variables in the previous year.
# Which 19 predictors will be best for predicting Salary?

# Split:
Hitters_train, Hitters_test = train_test_split(
    Hitters, train_size=0.7, random_state=20270101
)
# Our data is REALLY SMALL such that splitting the data to train and test might
# leave us with very small datasets.


## Preprocessing:
# The methods below (from a "classic" statistics approach) work with a numeric
# design matrix, so we dummy code the categorical predictors up front.
recipe = Recipe(target="Salary").add(StepDummy(s.nominal_features()))


# Best Subset Selection Method --------------------------------------

# We will see how to fit Best Subset Selection. Best Subset Selection is
# generally better than the stepwise/forward/backward methods since it is less
# biased.

# We can use the {abess} package to preform Best Subset Selection based on CV or
# information criteria (AIC, BIC, etc.). We're doing a linear regression, but
# the package can also be used for logistic regression, and more.
help(AbessLinearRegression)

bss_pipe = Pipeline(
    steps=[
        ("recipe", RecipeTransformer(recipe)),
        (
            "bss",
            AbessLinearRegression(
                support_size=np.arange(19) + 1, ic_type="aic", cv=1
            ),
        ),
    ]
)


X_train = Hitters_train.drop("Salary")
y_train = Hitters_train["Salary"]

bss_pipe = bss_pipe.fit(X_train, y_train)
# (Assigning the result stops the console from displaying the fitted pipeline.
# scikit-learn's HTML display of a pipeline parses the docstring of each model,
# and abess' docstring is malformed, so that raises a ValueError.)

bss_coef_table = pl.DataFrame(
    {
        "Feature": bss_pipe.named_steps["recipe"].get_feature_names_out(),
        "Coef": bss_pipe.named_steps["bss"].coef_,
    }
)
bss_coef_table.show(None)
# Non-zero coefficients are in the selected model.

# How many features were selected?
bss_coef_table.filter(pl.col("Coef") != 0).show(None)
print(
    f"Number of features selected by Best Subset Selection: {np.nonzero(bss_coef_table['Coef'])[0].size}"
)


# We can also visualize the fit as the support size increases:
ic = np.zeros(19)
for s in range(19):
    # Need to clone because the pipeline is modified in place!
    bss_pipe_i = clone(bss_pipe).set_params(bss__support_size=s)
    bss_pipe_i.fit(X_train, y_train)
    ic[s] = bss_pipe_i.named_steps["bss"].eval_loss_

plt.plot(ic, "o-")
plt.xlabel("support_size")
plt.ylabel("AIC")
plt.title("Model selection via AIC")
plt.show()


## Assess performance on test set ---------------------------------

X_test = Hitters_test.drop("Salary")
y_test = Hitters_test["Salary"]

pred_bss = bss_pipe.predict(X_test)

print(f"Test R2 (best subset): {r2_score(y_test, pred_bss):.3f}")
# Not bad!

# Stepwise -----------------------------------------------------------------

# scikit-learn's SequentialFeatureSelector cannot use AIC - it has no idea what
# a "likelihood" is - instead it works with any model and selects based on
# cross-validation: a variable is added (or removed) if it improves the
# out-of-sample performance of the model. (It also only has "forward" and
# "backward" selection).

# For stepwise selection, we need to define:
# - The model. Here, a linear regression.
# - When to stop. With n_features_to_select="auto", the selection stops when
#   the CV score doesn't improve by at least `tol`.
# - The resampling method
# - The metric (here we use RMSE).
# The simplest model is the intercept only, and the most complex model is all
# variables - the columns of X_train.
cv_10folds = KFold(n_splits=10, shuffle=True, random_state=20270101)

## Forward -------------------------------

# We start with an empty model. We add variables as long as the RMSE drops by
# more than 1 (salary is in thousands of dollars).
# The selector converts its input to a plain array, so it can't get the raw
# data (the recipe needs column names). Instead, it goes INSIDE the pipeline,
# after the recipe: it selects from the dummy-coded features, and then the
# final model is fit with only the selected features.
sfs_fwd = SequentialFeatureSelector(
    LinearRegression(),
    direction="forward",
    n_features_to_select="auto",
    tol=1,
    scoring="neg_root_mean_squared_error",
    cv=cv_10folds,
    n_jobs=-1,
)

fwd_pipe = Pipeline(
    steps=[
        ("recipe", RecipeTransformer(recipe)),
        ("selector", sfs_fwd),
        ("linreg", LinearRegression()),
    ]
)
fwd_pipe.fit(X_train, y_train)


## Backward -------------------------------

# We start with the full model. We remove variables as long as the RMSE doesn't
# get worse by more than 1 (for backward selection, tol can be negative).
sfs_bwd = SequentialFeatureSelector(
    LinearRegression(),
    direction="backward",
    n_features_to_select="auto",
    tol=-1,
    scoring="neg_root_mean_squared_error",
    cv=cv_10folds,
    n_jobs=-1,
)

bwd_pipe = Pipeline(
    steps=[
        ("recipe", RecipeTransformer(recipe)),
        ("selector", sfs_bwd),
        ("linreg", LinearRegression()),
    ]
)
bwd_pipe.fit(X_train, y_train)


# Compare ---------------------------------------------------

# using best-subset\ forward\ backward selection, can lead to different results.

print("Featrues selected by each method:")
print("  Best subset selection:")
display(bss_coef_table.filter(pl.col("Coef") != 0)["Feature"].to_list())
print("\n  Forward selection:")
display(list(fwd_pipe.named_steps["selector"].get_feature_names_out()))
print("\n  Backward selection:")
display(list(bwd_pipe.named_steps["selector"].get_feature_names_out()))


# Predict using test data.
pred_fwd = fwd_pipe.predict(X_test)
pred_bwd = bwd_pipe.predict(X_test)

# Assess the test fit for each type of models:
test_r2 = pl.DataFrame(
    {
        "model": ["best subset", "forward", "backward"],
        "r2": [
            r2_score(y_test, pred) for pred in [pred_bss, pred_fwd, pred_bwd]
        ],
    }
)
display(test_r2)
