import numpy as np
import pandas as pd
import patsy
import polars as pl
import statsmodels.formula.api as smf
from ISLP import load_data
from plotnine import *
from scipy.stats import zscore  # noqa

# Data Loading and Initial Preparation ------------------------------------

Auto = load_data("Auto")
# The Auto Dataset contains information about cars.
print(Auto.info())
# For each car, the following vars were recorded:
#  - cylinders
#     Number of cylinders between 4 and 8
# - displacement
#     Engine displacement (cu. inches)
# - horsepower
#     Engine horsepower
# - weight
#     Vehicle weight (lbs.)
# - acceleration
#     Time to accelerate from 0 to 60 mph (sec.)
# - year
#     Model year (modulo 100)
# - origin
#     Origin of car (1. American, 2. European, 3. Japanese)

print(Auto.head())
# We're interested in predicting gas consumption: MPG (miles per gallon).


## Linear Regression (using statsmodels) ----------------------------------
# We'll start with an example of fitting and evaluating a regression model using
# statsmodels. Specifically, we'll fit a *linear regression* model (remember
# that in ML-speak, "regression" is any prediction model with a quantitative
# outcome.)


## 1) Split the data ----------------------------------------------
# We will TRAIN the model (i.e. fit) on the 70% of the observations randomly
# assigned and TEST the model (i.e. predict and assess performance) on the 30%
# that were left.

# because we will use random sampling we need to set a random seed in order to
# replicate the results
np.random.seed(1111)

i = np.random.choice(
    Auto.shape[0], size=int(0.7 * Auto.shape[0]), replace=False
)
mask = np.isin(np.arange(len(Auto)), i)
Auto_train = Auto.loc[mask].reset_index(drop=True)
Auto_test = Auto.loc[~mask].reset_index(drop=True)


## 2) Specify the model and Preprocessing ---------------------------
#  i. What is the outcome? What are the predictors?
#     Does anything need to be transformed or preprocessed somehow?
# ii. How will the predictors be used to predict the outcome?

# In statsmodels.formula.api, step i is typically done with a formula:
f = "mpg ~ C(origin) + zscore(weight) * horsepower"

# Outcome: mpg
# Predictors: origin, weight, horsepower
# Preprocessing:
# - origin is treated as a categorical (C) and will produce dummy variables
# - weight is standardized
# - adding an interaction between (standardized) weight and horsepower

# We can see that all this happens by using the patsy.dmatrices() method:
y_mf, X_mf = patsy.dmatrices(f, Auto_train, return_type="dataframe")
print(X_mf.head())


# The manner the predictors will be used to predict the outcome is determined by
# the fitting function used. Here, we want a linear regression, so we will use
# the lm() function:
help(smf.ols)


## 3) Fitting the model -------------------------------------------
# Fitting, or statistical learning, or training is the process of finding the
# best-fitting model for the data. In the case of linear regression, this means
# finding the coefficients that minimize the sum of squared errors.

# We combine the formula, and data and the fitting function as defined above:
model = smf.ols(
    "mpg ~ C(origin) + zscore(weight) * horsepower", data=Auto_train
).fit()


## 4) Evaluate the model ------------------------------------------
# After fitting the model to the training data set, we can see how well it
# performs on the test set.

# Generate predictions on the test set:
Auto_test["mpg_pred"] = model.predict(Auto_test)


# Plot estimated values vs truth
plot_data = pd.DataFrame(
    {"mpg_pred": Auto_test.mpg_pred, "mpg": Auto_test.mpg.values}
)
p = (
    ggplot(plot_data, aes(x="mpg", y="mpg_pred"))
    + geom_point()
    + geom_abline(linetype="dashed", size=1)
    + labs(x="mpg", y="predicted")
    + theme_minimal()
    + coord_fixed()
)
p.draw(show=True)


# How we assess model performance?
# For regression problems- R-squared, MSE, RMSE, MAE...
r2_model = np.corrcoef(Auto_test.mpg, Auto_test.mpg_pred)[0, 1] ** 2
rmse_model = np.sqrt(np.mean((Auto_test.mpg - Auto_test.mpg_pred) ** 2))

print(f"R-squared: {r2_model:.3f}")
print(f"RMSE: {rmse_model:.3f}")


# Let's do this again, with {Scikit-learn}.


# (Linear) Regression with {scikit-learn} -------------------------------------

# We will be using the scikit-learn (sklearn) library.
# (See: https://scikit-learn.org/stable/index.html)

# Let's load the functions and methods we need:
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDrop,
    StepDummy,
    StepInteract,
    StepNormalize,
)
from mlfeatures import Selectors as s
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# It also provides various tools for model fitting, data preprocessing, model
# selection, model evaluation, and many other utilities...
# However, for preprocessing, we will mostly be using mlfeatures.

# Also, we will use polars for data handling.
Auto = pl.DataFrame(Auto)


## 1) Split the data ----------------------------------------------

Auto_train, Auto_test = train_test_split(
    Auto, train_size=0.7, random_state=1111
)

print(Auto_train.height)
print(Auto_test.height)


## 2) Specify the model and Preprocessing ---------------------------------

### i. Define outcome + predictors --------------------

preprocessor = Recipe(
    target="mpg",
    features=["origin", "weight", "horsepower"],
)

### ii. Preprocessing ---------------------------------

# sklearn provides the ColumnTransformer() function and transformers from the
# sklearn.preprocessing module, however the mlfeatures library provides a tidyer
# way of preprocessing. Both libraries can be used together (as we will see in
# the next script) In mlfeatures we construct a recipe by adding "steps" - how
# should variables be processed *prior* to the model fitting.

# There are many prepossessing "steps" we can take:
# https://tidymodels.github.io/mlfeatures/reference/
# For example, here we want:
preprocessor = (
    preprocessor
    # (drop unused columns)
    .add(StepDrop(~s.has_role("target") & ~s.has_role("feature")))
    # - origin is a categorical variable, so we need to (1) convert it to a
    # factor, and (2) dummy code it
    .add(StepDummy("origin"))
    # - weight is standardized
    .add(StepNormalize("weight"))
    # - adding an interaction between (standardized) weight and horsepower
    # (Note that by default, the original columns are dropped when creating an
    # interaction term. We can keep them by setting keep_original_cols=True.)
    .add(StepInteract(["horsepower", "weight"], keep_original_cols=True))
)

# This is quite verbose compared to the formula interface, but will come in
# handy with more complicated preprocessing steps.

print(preprocessor)
# Right now, the transformer is just a list of general instructions. To get a
# transformer with specific instructions, we need to train the transformer.

# Right now, the recipe is just a list of general instructions. To get a recipe
# with specific instruction steps, we need to train the recipe. That is, we need
# to "fit" the parameters of the recipe using some data:
print(preprocessor.fit(Auto_train))


# We can then use the trained recipe to transform some data into the shape we
# want - remember that steps are applied sequentially!
print(preprocessor.fit(Auto_train).transform(Auto_train))
# Compare this to the model matrix above


### iii. Define the type of model ---------------------

# We want a linear regression model:
reg = LinearRegression(fit_intercept=True)

# Specifying the model type is seperate then fitting the model itself (i.e.,
# finding its paramseters).


# Finally, we can combine the preprocessor and the model type to a pipeline -
# together they tell us how data *should* be used to fit a model.
linreg_pipe = Pipeline(
    # A list of tuples: (name, step)
    steps=[
        ("preprocessor", RecipeTransformer(preprocessor)),
        ("regressor", reg),
    ]
)
print(linreg_pipe)


## 3) Fitting the model -------------------------------------------

X_train = Auto_train.drop("mpg")
y_train = Auto_train["mpg"]

# Fitting the model is as easy as passing training data to the fit() method:
linreg_pipe.fit(X_train, y_train)

# We can extract the underlying model object:
regressor = linreg_pipe.named_steps["regressor"]

coef_table = (
    pl.from_pandas(model.params.reset_index())
    .rename({"0": "statsmodels"})
    .with_columns(
        pl.Series(
            "sklearn",
            np.concatenate(
                # (reordering the coefficients to match)
                [[regressor.intercept_], regressor.coef_[[2, 3, 1, 0, 4]]]
            ),
        )
    )
)
print(coef_table)
# (Why aren't these exactly the same? How is this related to bias or variance?)


### 4) Evaluate the model ------------------------------------------

X_test = Auto_test.drop("mpg")
y_test = Auto_test["mpg"]

# Generate predictions on the prepared test data.
y_pred = linreg_pipe.predict(X_test)
# The test set is preprocessed according to the pipeline, and then predictions
# are made.

# Plot estimated values vs truth
plot_data = pl.DataFrame({"y_pred": y_pred, "y_test": y_test})
p = (
    ggplot(plot_data, aes(x="y_test", y="y_pred"))
    + geom_point()
    + geom_abline(linetype="dashed", size=1)
    + labs(x="mpg", y="predicted")
    + theme_minimal()
    + coord_fixed()
)
p.draw(show=True)


# Assess model performance using R-squared and RMSE:
print(f"R-squared: {r2_score(y_test, y_pred):.3f}")
print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.3f}")
