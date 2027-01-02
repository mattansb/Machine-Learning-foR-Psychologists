# import sys; sys.path.insert(0, "07 explanatory model analysis/")

import dalex as dx
import numpy as np
import polars as pl
from ISLP import load_data
from marginaleffects import datagrid, plot_predictions
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDrop,
    StepDummy,
    StepImputeMean,
    StepImputeMode,
    StepInteract,
    StepNormalize,
)
from mlfeatures import Selectors as s
from palmerpenguins import load_penguins
from plotnine import *
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

# Regression ------------------------------------------------------------------

## Fit a model ---------------------------------------------
# Let's fit a regression model!

Hitters = (
    pl.from_pandas(load_data("Hitters"))
    # Salary has missing values (can't train or evaluate without an outcome):
    .drop_nulls("Salary")
    # dalex perturbs values when profiling, and the recipe is strict about
    # dtypes - so we make all integer columns floats from the start:
    .with_columns(pl.col(pl.Int64).cast(pl.Float64))
)
print(Hitters.schema)

# split the data
Hitters_train, Hitters_test = train_test_split(
    Hitters, train_size=0.7, random_state=20251201
)

# We're converting X,y to pandas for dalex compatibility
X_train = Hitters_train.drop("Salary").to_pandas()
y_train = Hitters_train["Salary"].to_pandas()
X_test = Hitters_test.drop("Salary").to_pandas()
y_test = Hitters_test["Salary"].to_pandas()

# fit a KNN with K=5
recipe = (
    Recipe(target="Salary", features=X_train.columns)
    .add(StepDummy(s.nominal_features()))
    .add(StepInteract(["PutOuts", "Walks"], keep_original_cols=True))
    .add(StepNormalize(s.numeric_features()))
)

knn_spec = KNeighborsRegressor(n_neighbors=5)

knn_pipe = Pipeline(
    [("preprocessor", RecipeTransformer(recipe)), ("model", knn_spec)]
)

# We model log(Salary), and transform predictions back with exp():
knn_model = TransformedTargetRegressor(
    regressor=knn_pipe,
    func=np.log,
    inverse_func=np.exp,
)

knn_model.fit(X_train, y_train)


## Explain the model -----------------------------------------------
# All the methods we'll be using are model agnostic - that means that they work
# for ANY model that can take ANY data and generate a prediction.
# See:
# https://www.tmwr.org/explain
# https://ema.drwhy.ai/

# We first need to setup an explainer.
knn_xplnr = dx.Explainer(
    knn_model,
    label="KNN (K=5)",
    # Pass the data that will be used to explain
    # WITHOUT the outcome variable...
    data=X_train,
    # ... which is passed separately
    y=y_train,
)


### Explain a single prediction ------------------------------
# Models make predictions. For example, we can see what our model predicts for
# obs. 44 in the test set (salary is in 1000s of dollars).
display(knn_model.predict(X_test.iloc[[44]]))


# But why?
# What is it about this row that leads our model to make such a prediction?
print(y_train.mean())


# We will be using SHAP (SHapley Additive exPlanations) to try and answer this
# question SHAP is a method that tries to estimate what each predictor
# contributes to each single prediction - accounting for whatever interactions
# or conditional effects it might have. The ideas are based on game theory -
# really interesting stuff. Lots of math.
#
# In essence, SHAP tries to attribute a predictions deviation from the mean
# prediction to the various predictors.

shap_44 = knn_xplnr.predict_parts(X_test.iloc[[44]], type="shap")
shap_44.plot()
# - The contributions sum to the predicted values over the baseline (mean).
# - The box plots represent the distributions of contributions.
#   See: https://ema.drwhy.ai/shapley.html

shap_44.plot(max_vars=100)  # get more features


# Note that predictions can be attributed differently between predictors
# across different predictions. Let's compare obs. 44 to obs. 34:
print(knn_model.predict(X_test.iloc[[34]]))
shap_34 = knn_xplnr.predict_parts(X_test.iloc[[34]], type="shap")
shap_44.plot(objects=shap_34, max_vars=100)


# Note that SHAP analysis DOES NOT give us any counterfactual information - we
# don't know that if 44 was in a different Division his salary would have been
# higher - just that the model chose to give him a lower prediction because he's
# in division W.
# In other words - we are explaining the model's predictions, but we are not
# explaining the salary! There is no causal information here, we are NOT in
# "explaining mode", we are still in "prediction mode"!

# Alternatives:
# - Local Interpretable Model-agnostic Explanations (LIME):
#   https://ema.drwhy.ai/LIME.html
#   These are useful for models with many (hundreds-thousands+) predictors
# - And more https://ema.drwhy.ai/InstanceLevelExploration.html


### Variable importance ----------------------
# We've already seen model-based variable importance methods - but there are
# also model-agnostic methods, such as Permutation-based variable importance.
# See: https://ema.drwhy.ai/featureImportance.html

# This method assesses a predictors's contribution to a model's predictive
# accuracy by randomly shuffling a predictor's values - breaking its
# relationship with the outcome. The model's performance is then evaluated on
# this new permuted data.
# If the variable has no contribution, permuting it will have little to no
# effect on the model's performance, while variables with larger contributions
# will lead to larger and larger decrease in performance (e.g., larger RMSEs for
# regression).
# This process is repeated multiple times, and the average performance drop is
# used as the importance score, providing a robust measure of each variable's
# contribution.

vi_perm = knn_xplnr.model_parts(
    B=10,  # Number of permutations
    variables=None,  # Specify to only compute for some
)
vi_perm.plot()
# - The vertical line is the baseline RMSE
# - The horizontal bars are the increase in RMSE
# - Box plots are distribution of loss across permutations
vi_perm.plot(max_vars=100)


### Understand a variables contribution ---------

# Partial dependence plots (PDP) visualize the *marginal* effect of one or more
# predictor on the predicted outcome. That is, how the prediction is affected by
# changing the value of variable X while all other *are held constant*
# (_ceteris-paribus_). See:
#
# https://ema.drwhy.ai/partialDependenceProfiles.html
# https://marginaleffects.com/chapters/ml.html

pdp_years = knn_xplnr.model_profile(
    variables=["Years"],
    # default is to plot results of 100 randomly sampled
    # observations.
    N=None,
)
pdp_years.plot()  # average
# Note that this is a KNN model - it has no structure, and yet, this plot is
# fairly easy to understand!
pdp_years.plot(geom="profiles")  # each line is a single outcome

# Division
knn_xplnr.model_profile(
    variables="Division", variable_type="categorical"
).plot()

# Years by Division
knn_xplnr.model_profile(variables="Years", groups="Division").plot()
# Note that we don't have standard errors or confidence intervals.
# Just pure predictions - so these must be taken with a grain of salt.

# If you're not interested in individual profiles, the {marginaleffects}
# package can also be used. It works on models fitted outside of it, but needs
# a little help to do so (see make_me_model() in utils.py):
from utils import make_me_model

knn_me = make_me_model(knn_model, data=X_train)

(
    plot_predictions(
        knn_me,
        by="Years",
        # Define a counterfactual datagrid:
        newdata=datagrid(
            newdata=pl.from_pandas(X_train),
            grid_type="counterfactual",
            Years=X_train["Years"].unique(),
        ),
    )
)

(
    plot_predictions(
        knn_me,
        by="Division",
        newdata=datagrid(
            newdata=pl.from_pandas(X_train),
            grid_type="counterfactual",
            Division=X_train["Division"].cat.categories,
        ),
    )
)
# Note that we don't have standard errors or confidence intervals.
# Just pure predictions - so these must be taken with a grain of salt.

(
    plot_predictions(
        knn_me,
        by=["Years", "Division"],
        newdata=datagrid(
            newdata=pl.from_pandas(X_train),
            grid_type="counterfactual",
            Years=X_train["Years"].unique(),
            Division=X_train["Division"].cat.categories,
        ),
    )
)

# Mean +- 1 SD of Years:
years_mean_sd = [
    round(X_train["Years"].mean() + k * X_train["Years"].std())
    for k in (-1, 0, 1)
]
(
    plot_predictions(
        knn_me,
        by=["Walks", "Years"],
        newdata=datagrid(
            newdata=pl.from_pandas(X_train),
            grid_type="counterfactual",
            Walks=X_train["Walks"].unique(),
            Years=[float(y) for y in years_mean_sd],
        ),
    )
)

# Classification ------------------------------------------------------------
# Let's apply all these methods to a (multi-class, probabilistic) classification
# model.

## Fit a model -------------------------------------
# Let's fit a classification model!

penguins = (
    pl.from_pandas(load_penguins())
    # see note on dalex + dtypes above
    .with_columns(pl.col(pl.Int64).cast(pl.Float64))
)

# split the data
penguins_train, penguins_test = train_test_split(
    penguins, train_size=0.7, random_state=20251201
)

X_train = penguins_train.drop("species").to_pandas()
y_train = penguins_train["species"].to_pandas()
X_test = penguins_test.drop("species").to_pandas()
y_test = penguins_test["species"].to_pandas()

# We'll fit a random forest model:
recipe = (
    Recipe(target="species", features=X_train.columns)
    .add(StepDrop("island"))
    .add(StepImputeMean(s.numeric_features()))
    .add(StepImputeMode(s.nominal_features()))
    # Unlike R's randomForest, sklearn needs numeric inputs
    .add(StepDummy(s.nominal_features()))
)

rf_spec = RandomForestClassifier(
    max_features="sqrt", n_estimators=500, min_samples_leaf=5, random_state=4419
)

rf_pipe = Pipeline(
    [("preprocessor", RecipeTransformer(recipe)), ("model", rf_spec)]
)
rf_pipe.fit(X_train, y_train)


## Explain the model -----------------------------------------------

# dalex does not support multiclass classification, so we need to look at each
# class separately (R gives us all classes at once).
# https://github.com/ModelOriented/DALEX/issues/338

# Takes the same arguments as dx.Explainer(), plus the class to explain.
from utils import make_class_explainer

rf_xplnr = make_class_explainer(
    rf_pipe,
    "Chinstrap",
    label="Random Forest (Chinstrap)",
    data=X_train,
    y=y_train,  # the full multiclass outcome - converted to Chinstrap / not
)


### Explain a single prediction ------------------------------
# Why does the model think that obs 34 has a high chance of being a Chinstrap?
print(rf_pipe.classes_)
print(rf_pipe.predict_proba(X_test.iloc[[34]]))
print(y_train.value_counts(normalize=True))

# We can look at its SHAP values:
shap_34 = rf_xplnr.predict_parts(X_test.iloc[[34]], type="shap")
shap_34.plot()
# Here we only get the SHAP values for the one class we explain.


### Variable importance ----------------------

# Since we're using a random forest model, we can get model-based variable
# importance:
rf_importance = pl.DataFrame(
    {
        "feature": rf_pipe.named_steps["preprocessor"].get_feature_names_out(),
        "importance": rf_pipe.named_steps["model"].feature_importances_,
    }
).sort("importance")

(
    ggplot(
        # plotnine (still) needs pandas
        rf_importance,
        aes("feature", "importance"),
    )
    + scale_x_discrete(limits=rf_importance["feature"])
    + geom_col()
    + coord_flip()
).show()


# But we can still use the permutation method:
vi_perm = rf_xplnr.model_parts(B=10, variables=None)
vi_perm.plot(max_vars=100)
# This should match the plot above fairly well.
# What's going on with year?


### Understand a variables contribution ---------

rf_xplnr.model_profile(
    # dalex's default grid breaks on body_mass_g with pandas 3, so we define the
    # grids ourselves.
    variable_splits={
        col: np.linspace(X_train[col].min(), X_train[col].max(), 50).tolist()
        for col in ["bill_length_mm", "body_mass_g"]
    }
).plot()
# As far as bill length goes, it seems like larger bills predict Chinstrap...

# Let's see if this makes sense...
(
    ggplot(
        penguins_train.to_pandas(),
        aes("bill_length_mm", "body_mass_g", color="species"),
    )
    + geom_point()
).show()


# marginaleffects gives us the probabilities for ALL the classes at once
# (group = class):
rf_me = make_me_model(rf_pipe, data=X_train)

(
    plot_predictions(
        rf_me,
        by=["body_mass_g", "group", "bill_length_mm"],
        newdata=datagrid(
            newdata=pl.from_pandas(X_train),
            grid_type="counterfactual",
            body_mass_g=X_train["body_mass_g"].unique(),
            # five-number summary:
            bill_length_mm=np.nanpercentile(
                X_train["bill_length_mm"], [0, 25, 50, 75, 100]
            ),
        ),
    )
    + coord_cartesian(ylim=(0, 1))
)
