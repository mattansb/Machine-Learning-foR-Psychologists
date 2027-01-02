library(tidymodels)

library(abess) # Best Subset Selection (regression, classification, and more)

# Recommendation: read "Feature Selection Overview" on caret website:
# https://topepo.github.io/caret/feature-selection-overview.html

# Hitters DATA and the PROBLEM ---------------------------------
# (a REGRESSION problem)

# Hitters Dataset: Baseball Data from the 1986 and 1987 seasons
data("Hitters", package = "ISLR")
?ISLR::Hitters
Hitters <- Hitters |> drop_na(Salary)
# A data frame with 263 observations of major league players on the following 20
# variables.

dim(Hitters)
names(Hitters)


# We wish to predict a baseball player's *Salary* on the basis of preformence
# variables in the previous year.
# Which 19 predictors will be best for predicting Salary?

# Split:
set.seed(20251201)
splits <- initial_split(Hitters, prop = 0.7)
Hitters.train <- training(splits)
# Our data is REALLY SMALL such that splitting the data to train and test might
# leave us with very small datasets.

## Preprocessing:
# The methods below (from a "classic" statistics approach) work with a numeric
# design matrix, so we dummy code the categorical predictors up front.
rec <- recipe(Salary ~ ., data = Hitters.train) |>
  step_dummy(all_nominal_predictors())

# Best Subset Selection Method --------------------------------------

# We will see how to fit Best Subset Selection. Best Subset Selection is
# generally better than the stepwise/forward/backward methods since it is less
# biased.

# We can use the {abess} package to preform Best Subset Selection based on CV or
# information criteria (AIC, BIC, etc.). We're doing a linear regression, but
# the package can also be used for logistic regression, and more.
?abess


rec_prepped <- prep(rec, training = Hitters.train) # "train" the preprocessing recipe

regfit.full <- abess(
  Salary ~ .,
  data = bake(rec_prepped, new_data = Hitters.train),
  family = "gaussian",
  support.size = 1:19,
  tune.type = "aic"
)

regfit.full

# Outputs the best set of variables for each model size up to the best
# 19-variable model.
# A dot (.) indicates the variable is excluded in the corresponding model.
coef(regfit.full)

# Let's get a closer look on the statistics of this output:
plot(regfit.full, type = "tune")

# How many features were selected?
regfit.full$best.size
coef(regfit.full, support.size = regfit.full$best.size)
# Non-dot coefficients are in the selected model.

## Assess performance on test set ---------------------------------

Hitters.test <- testing(splits)

Hitters.test$pred_bss <- predict(
  regfit.full,
  newx = bake(rec_prepped, new_data = Hitters.test),
  support.size = regfit.full$best.size
)[, 1]

Hitters.test |> rsq(truth = Salary, estimate = pred_bss)
# Not bad!

# Stepwise -----------------------------------------------------------------

?MASS::stepAIC
# Selection is based on AIC (similar to Cp or BIC), and supports a wide range
# of model types.

# For stepwise selection, we need to define the starting model and the scope of
# the search: the simplest model and the most complex model.
scope <- list(
  # The simplest model (intercept only):
  lower = ~1,
  # The most complex model (all variables, but no interactions / polynomials):
  upper = ~ AtBat +
    Hits +
    HmRun +
    Runs +
    RBI +
    Walks +
    Years +
    CAtBat +
    CHits +
    CHmRun +
    CRuns +
    CRBI +
    CWalks +
    League +
    Division +
    PutOuts +
    Assists +
    Errors +
    NewLeague
)

## Forward -------------------------------

# We can start with an empty model:
regfit.none <- lm(Salary ~ 1, data = Hitters.train)

regfit.fwd <- MASS::stepAIC(
  regfit.none,
  direction = "forward",
  scope = scope
)

## Backward -------------------------------

# We can start with the full model:
regfit.all <- lm(Salary ~ ., data = Hitters.train)

regfit.bwd <- MASS::stepAIC(
  regfit.all,
  direction = "backward",
  scope = scope
)

## Both -------------------------------

regfit.both <- MASS::stepAIC(
  regfit.all,
  direction = "both",
  scope = scope
)


# Compare ---------------------------------------------------

# using best-subset\ forward\ backward selection, can lead to different results.

length(insight::find_terms(regfit.fwd)[["conditional"]]) # 6
length(insight::find_terms(regfit.bwd)[["conditional"]]) # 9
length(insight::find_terms(regfit.both)[["conditional"]]) # 9


# Predict using test data.
Hitters.test$pred_bwd <- predict(regfit.fwd, newdata = Hitters.test)
Hitters.test$pred_fwd <- predict(regfit.bwd, newdata = Hitters.test)
Hitters.test$pred_both <- predict(regfit.both, newdata = Hitters.test)

# Assess the test fit for each type of models:
Hitters.test |> rsq(truth = Salary, estimate = pred_bss)
Hitters.test |> rsq(truth = Salary, estimate = pred_bwd)
Hitters.test |> rsq(truth = Salary, estimate = pred_fwd)
Hitters.test |> rsq(truth = Salary, estimate = pred_both)
