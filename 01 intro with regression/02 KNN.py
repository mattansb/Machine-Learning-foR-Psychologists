import numpy as np
import polars as pl
from ISLP import load_data
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDrop,
    StepDummy,
)
from mlfeatures import Selectors as s
from plotnine import *
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    PowerTransformer,
    StandardScaler,  # like StepNormalize
)

# Data Loading and Initial Preparation ------------------------------------

Auto = pl.from_pandas(load_data("Auto"))
# The Auto Dataset contains information about cars.
print(Auto.schema)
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

# We're interested in predicting gas consumption: MPG (miles per gallon)

# But this time we won't be using a linear regression model - we're using KNN!

## 1) Split the data ----------------------------------------------

Auto_train, Auto_test = train_test_split(
    Auto, train_size=0.7, random_state=1111
)
print(Auto_train.height)
print(Auto_test.height)


# 2) Specify the model -------------------------------------------

## Model specification ---------------------

# We will be using 5 nearest neighbors:
neigh5 = KNeighborsRegressor(n_neighbors=5)

## Define preprocessor --------------------

# Since KNN identifies neighbors of observations according to their
# **distance**, the scale of the variables matters: large scale -> larger
# distance between the observations on that X.
# So we need to re-scale all variables. And we also need to dummy code our
# factor (origin).

# There are several ways to do this -
# here's one.

rec = (
    Recipe(target="mpg", features=["weight", "origin", "horsepower"])
    .add(StepDrop(~s.has_role("target") & ~s.has_role("feature")))
    .add(StepDummy(s.col("origin")))
)

# The Yeo–Johnson transformation (a generalization of the Box-Cox
# transformation) can be used to make highly skewed variables resemble a more
# normal-like distribution, typically improving the performance of the model.
# https://en.wikipedia.org/wiki/Power_transform#Yeo%E2%80%93Johnson_transformation
# It requires the "training" of a Lambda parameter, which sklearn.preprocessing
# finds for us.
# This transformation isn't (yet) available in mlfeatures, so we use sk-learn's
# ColumnTransformer preprocessing:
yj = ColumnTransformer(
    # A list of tuples: (name (str), transformer, columns (str list)
    transformers=[
        (
            "yj",
            PowerTransformer(method="yeo-johnson", standardize=False),
            ["horsepower"],
        ),
    ],
    # what to do with the other columns?
    remainder="passthrough",  # passthrough = nothing
)

# CHAIN them all together: together they tell us how data *should* be used to
# fit a model.
knn_pipe = Pipeline(
    steps=[
        ("rec", RecipeTransformer(rec)),
        ("yeojohnson", yj),
        # (Note that the ORDER OF STEPS - where we put StepDummy()
        # determines if the dummies will be z-scored!)
        ("zscore", StandardScaler()),
        ("regressor", neigh5),
    ]
)


# Visualize distribution before and after transformation
hp_original = Auto_train["horsepower"]
hp_transformed = yj.fit_transform(Auto_train[["horsepower"]])

plot_df = pl.DataFrame(
    {
        "Horsepower": np.concatenate(
            [
                hp_original,
                hp_transformed.ravel(),
            ]
        ),
        "Type": ["Original"] * len(hp_original)
        + ["Standardized\nYeo-Johnson"] * len(hp_transformed),
    }
)

p = (
    ggplot(plot_df, aes(x="Horsepower", fill="Type"))
    + geom_histogram(bins=30, alpha=0.7, show_legend=False)
    + facet_wrap("~Type", scales="free")
    + scale_fill_manual(values=["skyblue", "pink"])
    + theme_minimal()
    + theme(figure_size=(12, 5))
)
p.draw(show=True)


## 3) Fitting the model -------------------------------------------

# Fitting the model is as easy as passing some data to the pipeline:
X_train = Auto_train.drop("mpg")
y_train = Auto_train["mpg"]

knn_pipe.fit(X_train, y_train)

## 4) Predict and Evaluate the model -------------------------------

X_test = Auto_test.drop("mpg")
y_test = Auto_test["mpg"]

# Generate predictions:
y_pred = knn_pipe.predict(X_test)

plot_data = pl.DataFrame({"y_pred": y_pred, "y_test": y_test})
p = (
    ggplot(plot_data, aes(x="y_test", y="y_pred"))
    + geom_point()
    + geom_abline(linetype="dashed", size=1)
    + labs(x=r"Estimated: $\hat{mpg}$", y="Truth: mpg")
    + theme_minimal()
    + coord_fixed()
)
p.draw(show=True)

# Performance metrics
print(f"R-squared: {r2_score(y_test, y_pred):.3f}")
print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.3f}")


# Compare this to performance on the training set:
y_pred2 = knn_pipe.predict(X_train)
print(f"R-squared: {r2_score(y_train, y_pred2):.3f}")
print(f"RMSE: {root_mean_squared_error(y_train, y_pred2):.3f}")
