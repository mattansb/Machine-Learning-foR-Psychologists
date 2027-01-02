# import sys; sys.path.insert(0, "04 the problem of over-dimensionality/")

import matplotlib.pyplot as plt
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
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from utils import OneSERule, tidy_cv_results

# The data ----------------------------------------------------------------

Hitters = pl.from_pandas(load_data("Hitters")).drop_nulls("Salary")

# Split:
Hitters_train, Hitters_test = train_test_split(
    Hitters, train_size=0.7, random_state=20260119
)
# Our data is REALLY SMALL such that splitting the data to train and test might
# leave us with very small datasets.

X_train = Hitters_train.drop("Salary")
y_train = Hitters_train["Salary"]


# PCA --------------------------------------------------------------------

# Before we dive into PCR and PLS, let's do a quick PCA on the data to see
# how it works.
#
# In Python we can perform PCA using sklearn.decomposition.PCA:
help(PCA)


# First we need to prepare the data. PCA is sensitive to the scale of the
# variables, so we need to standardize them:
recipe_pca = (
    Recipe()
    .add(StepOneHot(s.nominal_features()))
    # ! Predictors should all be standardized _prior_ to PCA
    .add(StepNormalize(s.numeric_features()))
)


simple_PCA = Pipeline(
    steps=[
        ("preprocessor", RecipeTransformer(recipe_pca)),
        ("pca", PCA()),
    ]
)
# There are two ways to specify the number of components to keep in PCA:
# 1. An iteger (the number of components)
# 2. A float between 0 and 1 (the proportion of variance to keep)
# The default is to keep all components, which is what we want here for this
# demonstration.


simple_PCA.fit(X_train)


# Our PCA accounts for ~85% of the variance in the first 5 components (of 22!)
plt.figure()
plt.plot(simple_PCA.named_steps["pca"].explained_variance_ratio_.cumsum(), "o-")
plt.xlabel("Components")
plt.axhline(0.85, color="red", linestyle="--")
plt.ylabel("Cumulative Proportion of Variance Explained")
plt.show()


# PCR ---------------------------------------------------------------------
# This is a method that uses PCA as a first step for predicting y.

recipe_pcr = (
    Recipe(target="Salary")
    .add(StepOneHot(s.nominal_features()))
    # Let's add an interaction here:
    # (HmRun by each of the League columns - StepInteract creates all the
    # pairwise products of the columns it gets, so we call it twice)
    .add(StepInteract(["HmRun", "League_A"], keep_original_cols=True))
    .add(StepInteract(["HmRun", "League_N"], keep_original_cols=True))
    .add(StepNormalize(s.numeric_features()))
)
# IMPORTANT! scale the features pre-fitting


pcr_pipeline = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe_pcr)),
        ("PCA", PCA()),
        ("regressor", LinearRegression()),
    ]
)

# We will tune the PCA step!


## Tune ------------------------------------

# Using 10-fold CV:
cv_10folds = KFold(n_splits=10, shuffle=True, random_state=20270102)

scoring = {
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error",
}


# Tunable parameters of a step in a recipe are named:
# <name of pipeline step>__recipe__<id of recipe step>__<parameter>
pcr_grid = {"PCA__n_components": range(1, 10)}

# Tune the model
pcr_tuned = GridSearchCV(
    pcr_pipeline,
    param_grid=pcr_grid,
    cv=cv_10folds,
    scoring=scoring,
    refit="rmse",
    n_jobs=-1,
)
pcr_tuned.fit(X_train, y_train)


(
    ggplot(
        tidy_cv_results(pcr_tuned),
        aes(x="PCA__n_components", y="score"),
    )
    + geom_line()
    + geom_point()
    + facet_wrap("~ metric", scales="free_y", ncol=3)
    + labs(x="# Components", y="Metric Value", title="Tuning Results")
    + theme_minimal()
    + theme(figure_size=(15, 4))
).show()


display(pcr_tuned.best_params_)


## The final model --------------------

# The final model is already fitted with the best parameters during GridSearchCV
pcr_fit = pcr_tuned.best_estimator_

# These are the coefficients of the PCs
pl.DataFrame(
    {
        "feature": pcr_fit.named_steps["PCA"].get_feature_names_out(),
        "coef": pcr_fit.named_steps["regressor"].coef_,
    }
)


# With a little help we can obtain the coefficients of the original features:
from utils import extract_dr_coef

pcr_coef = extract_dr_coef(pcr_fit)
pcr_coef.show(None)
# Note the features were all scaled, so these values are partially standardized
# coefficients (they're not scaled with respect to y, only to X).

# PLS ---------------------------------------------------------------------
# We will now address the same problem using another dimension reduction method-
# PLS (Partial Least Squares). Importantly, PCR is an UNSUPERVISED method and
# PLS is a SUPERVISED method.

# Instead of PCA() + LinearRegression(), we can use PLSRegression() which
# finds the components and fits the regression simultaneously.
# (using y - since this is a supervised dimension reduction method, unlike PCA)
# AND fits the regression on them. The features were already scaled by the
# recipe, so we turn off its own scaling.


pls_pipeline = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe_pcr)),
        (
            "PLS",
            PLSRegression(scale=False),
        ),  # we already scaled the features in the recipe
    ]
)

## Tune ---------------------------------------------

pls_grid = {"PLS__n_components": range(1, 8)}

# Tune the model
pls_tuned = GridSearchCV(
    pls_pipeline,
    param_grid=pls_grid,
    cv=cv_10folds,
    scoring=scoring,
    refit="rmse",
    n_jobs=-1,
)
pls_tuned.fit(X_train, y_train)


(
    ggplot(
        tidy_cv_results(pls_tuned),
        aes(x="PLS__n_components", y="score"),
    )
    + geom_line()
    + geom_point()
    + facet_wrap("~ metric", scales="free_y", ncol=3)
    + labs(x="# Components", y="Metric Value", title="Tuning Results")
    + theme_minimal()
    + theme(figure_size=(15, 4))
).show()

print(pcr_tuned.best_params_)
print(pls_tuned.best_params_)


## The final model --------------------

pls_fit = pls_tuned.best_estimator_

# Here too we need a little help
pls_coef = extract_dr_coef(pls_fit)
pls_coef.show(None)


## Compare ---------------------------

pcr_coef.join(pls_coef, on="feature").rename(
    {"coef": "PCR", "coef_right": "PLS"}
).show(None)

X_test = Hitters_test.drop("Salary")
y_test = Hitters_test["Salary"]

print(f"PCR test R2: {r2_score(y_test, pcr_fit.predict(X_test)):.3f}")
print(f"PLS test R2: {r2_score(y_test, pls_fit.predict(X_test)):.3f}")
# In this case pls out performed pcr.
# (Does it?)


# Using PCA / PLS in other methods ----------------------------------

# What if I want to use KNN??
# We can still use PCA as part of our recipe.

## Tune a PCR KNN --------------------------

knn_pipeline = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe_pcr)),
        ("PCA", PCA()),
        ("regressor", KNeighborsRegressor()),
    ]
)

knn_grid = {
    "PCA__n_components": range(1, 8),
    "regressor__n_neighbors": [1, 2, 5, 10, 20],
}

# Tune the model
knn_tuned = GridSearchCV(
    knn_pipeline,
    param_grid=knn_grid,
    cv=cv_10folds,
    scoring=scoring,
    refit="rmse",
    n_jobs=-1,
)
knn_tuned.fit(X_train, y_train)

knn_results = tidy_cv_results(knn_tuned)

(
    ggplot(
        knn_results,
        aes(
            x="PCA__n_components",
            y="score",
            color="factor(regressor__n_neighbors)",
        ),
    )
    + geom_line()
    + geom_point()
    + facet_wrap("~ metric", scales="free_y", ncol=3)
    + labs(x="# Components", y="Metric Value", title="Tuning Results")
    + theme_minimal()
    + theme(figure_size=(15, 4))
).show()

# These are the top values:
knn_results.filter(pl.col("metric") == "rmse").sort(
    "score", descending=True
).head()

# Which would the One-SE rule select?
# We want the simplest model: the smallest number of components, and the largest
# number of neighbors.
one_se = OneSERule(
    by=[
        "param_PCA__n_components",
        "param_regressor__n_neighbors",
    ],
    ascending=[True, False],
    scorer="rmse",
)
onese_knn = one_se.params(knn_tuned.cv_results_)
print(onese_knn)
# Note this is a different value than
print(pcr_tuned.best_params_, pls_tuned.best_params_)


## The final model --------------------

knn_fit = knn_pipeline.set_params(
    PCA__n_components=onese_knn["param_PCA__n_components"],
    regressor__n_neighbors=onese_knn["param_regressor__n_neighbors"],
).fit(X_train, y_train)


## Compare -------------------

print(f"PCA -> KNN test R2: {r2_score(y_test, knn_fit.predict(X_test)):.3f}")
# KNN with PCA is better than PLS.
# But it is though...?


# (What does this code do?)
def fold_scores(tuned, index, model):
    res = tuned.cv_results_
    return pl.DataFrame(
        {
            "model": model,
            "id": range(cv_10folds.get_n_splits()),
            "rmse": [-res[f"split{i}_test_rmse"][index] for i in range(10)],
            "r2": [res[f"split{i}_test_r2"][index] for i in range(10)],
        }
    )


# (the index of the one-SE model in the KNN grid)
knn_onese_index = one_se(knn_tuned.cv_results_)

oos_metrics = (
    pl.concat(
        [
            fold_scores(pls_tuned, pls_tuned.best_index_, "PLS"),
            fold_scores(pcr_tuned, pcr_tuned.best_index_, "PCR"),
            fold_scores(knn_tuned, knn_onese_index, "PCA \u279c KNN"),
        ]
    )
    .unpivot(
        index=["model", "id"], variable_name="metric", value_name="estimate"
    )
    .with_columns(
        best=pl.col("model")
        .sort_by("estimate", descending=True)
        .first()
        .over(["id", "metric"])
    )
)

(
    ggplot(oos_metrics, aes("model", "estimate"))
    + facet_wrap("~metric", scales="free_y")
    + expand_limits(y=0)
    + geom_line(aes(group="id", color="best"), alpha=0.5)
    + stat_summary(color="red")
).show()
