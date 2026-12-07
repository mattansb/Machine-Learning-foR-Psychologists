import dalex as dx
import polars as pl
from ISLP import load_data
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDummy,
    StepInteract,
    StepNormalize,
    StepPolynomial,
)
from mlfeatures import Selectors as s
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Fit a model ---------------------------------------------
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

X_train = Hitters_train.drop("Salary").to_pandas()
y_train = Hitters_train["Salary"].to_pandas()
X_test = Hitters_test.drop("Salary").to_pandas()
y_test = Hitters_test["Salary"].to_pandas()

# fit an RF with mtry = 7
recipe = (
    Recipe(target="Salary", features=X_train.columns)
    # sklearn's RF needs numeric inputs (R's randomForest handles factors)
    .add(StepDummy(s.nominal_features()))
    .add(StepNormalize(s.col("Hits", "Years", "HmRun")))
    .add(StepInteract(s.col("Hits", "Years"), keep_original_cols=True))
    .add(StepPolynomial(s.col("HmRun"), degree=2))
)

rf_spec = RandomForestRegressor(
    n_estimators=500, max_features=7, min_samples_leaf=5, random_state=4419
)

rf_pipe = Pipeline(
    [("preprocessor", RecipeTransformer(recipe)), ("model", rf_spec)]
)
rf_pipe.fit(X_train, y_train)


# Explain predictors  -----------------------------------------------
# This is the default behavior:
# 1. Input to explainer: raw data
# 2. Model builds features and make predictons

rf_xpln_predictors = dx.Explainer(
    rf_pipe,
    label="predictors",
    # Pass the data that will be used to explain
    # WITHOUT the outcome variable...
    data=X_train,
    # ... which is passed separately
    y=y_train,
)

## Explain a single prediction ------------------------------
# Let's explain obs 44 (as in the previous script):
obs_44 = X_test.iloc[[44]]
print(rf_pipe.predict(obs_44))

shap_44_predictors = rf_xpln_predictors.predict_parts(obs_44, type="shap")


### Variable importance ----------------------

vi_perm_predictors = rf_xpln_predictors.model_parts(
    B=10,  # Number of permutations
    variables=None,
)


# Explain features  -----------------------------------------------

# But we can also explain the features:
preprocessor_trained = rf_pipe.named_steps["preprocessor"]
model_trained = rf_pipe.named_steps["model"]

# The processed data (the features) - WITHOUT the outcome variable
X_train_features = preprocessor_trained.transform(X_train)
print(X_train_features.columns)

rf_xpln_features = dx.Explainer(
    model_trained,
    label="features",
    # Pass the processed data that will be used to explain
    data=X_train_features,
    # ... the outcome is passed separately
    y=y_train,
)


## Explain a single prediction ------------------------------
# Let's explain obs 44 again - note that these are (and must!) be the same:
obs_44_features = preprocessor_trained.transform(X_test.iloc[[44]])

print(rf_pipe.predict(obs_44))  # prediction from predictors model
print(model_trained.predict(obs_44_features))  # prediction from features model

shap_44_features = rf_xpln_features.predict_parts(obs_44_features, type="shap")

shap_44_predictors.plot(objects=shap_44_features, max_vars=100)
# Note Hits_x_Years and HmRun_1 / HmRun_2 (the polynomial terms) are features,
# not predictors!


### Variable importance ----------------------

# Note that permutation of features might not make sense in some cases - for
# example, HmRun and HmRun^2 are dependent features, as are Hits_x_Years and
# Hits / Years so permuting one but not the others might not make sense.
vi_perm_features = rf_xpln_features.model_parts(
    B=10,  # Number of permutations
    variables=None,
)

vi_perm_predictors.plot(objects=vi_perm_features, bar_width=5, max_vars=100)
