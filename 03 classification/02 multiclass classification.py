# import sys; sys.path.insert(0, "03 classification/")

import polars as pl
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDrop,
    StepDummy,
    StepImputeMedian,
    StepImputeMode,
    StepNormalize,
)
from mlfeatures import Selectors as s
from palmerpenguins import load_penguins
from plotnine import *
from sklearn.metrics import (
    accuracy_score,
    make_scorer,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# This script demonstrates how we might assess a multiclass-classification
# model.

# Data and problem ----------------------------------------------------------

penguins = pl.from_pandas(load_penguins())
# This data set contains info on penguins from the Palmer Archipelago,
# Antarctica. We will predict the species of penguins based on their bill length
# and depth, using a KNN model.

penguins_train, penguins_test = train_test_split(
    penguins,
    train_size=0.8,
    random_state=20251201,
    stratify=penguins["species"],
)
# Note: stratify ensures both train and test have similar class distributions

X_train = penguins_train.drop(["species"])
y_train = penguins_train["species"]
X_test = penguins_test.drop(["species"])
y_test = penguins_test["species"]


# Tune ---------------------------------------------------------------------

# We will be tuning the number of neighbors (k) in the KNN model.
knn_spec = KNeighborsClassifier()

# The data contains missing values - we will impute using the median / mode:
# We need to dummy code the factor predictors for KNN
# We need to normalize the predictors for KNN

recipe = (
    Recipe(target="species", features=["body_mass_g", "sex"])
    # Only use the selected features
    .add(StepDrop(~s.has_role("feature") & ~s.has_role("target")))
    .add(StepImputeMedian(s.numeric_features()))
    .add(StepImputeMode(s.nominal_features()))
    .add(StepDummy(s.nominal_features()))
    .add(StepNormalize(s.numeric_features()))
)

knn_pipeline = Pipeline(
    steps=[
        ("preprocessor", RecipeTransformer(recipe)),
        ("classifier", knn_spec),
    ]
)

# Unlike binary classification, we don't typically have a "positive" class, so
# we can't really compute a single sensitivity or specificity (etc.) value.
# Instead, we can use several methods to summarize the performance of a
# multiclass model - with the default being the "macro" method, which simply
# computes the metric for each class, and then averages them.
#
# Note, however that accuracy does not require a "positive" class, and so it can
# be used without issue in multiclass problems.


from utils import specificity_score

scoring = {
    "sensitivity_macro": make_scorer(
        recall_score, average="macro", pos_label=None
    ),
    "specificity_macro": make_scorer(
        specificity_score, average="macro", pos_label=None
    ),
    "accuracy": make_scorer(accuracy_score),
}

# Setup the tuning grid:
param_grid = {"classifier__n_neighbors": [5, 36, 68, 100]}

# Setup 10-fold CV:
cv_folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=20251201)

# Perform the tuning:
tune_results = GridSearchCV(
    knn_pipeline,
    param_grid=param_grid,
    cv=cv_folds,
    scoring=scoring,
    refit="accuracy",
    n_jobs=-1,
)

tune_results.fit(X_train, y_train)

# Visualize tuning results
results_long = (
    pl.DataFrame(tune_results.cv_results_)
    .unpivot(
        on=[
            "mean_test_sensitivity_macro",
            "mean_test_specificity_macro",
            "mean_test_accuracy",
        ],
        index="param_classifier__n_neighbors",
        variable_name="metric",
        value_name="value",
    )
    # Clean up metric names
    .with_columns(pl.col("metric").str.replace("mean_test_", ""))
)

p_tune = (
    ggplot(
        results_long,
        aes(x="param_classifier__n_neighbors", y="value", color="metric"),
    )
    + geom_line(size=1)
    + geom_point(size=3)
    + labs(
        x="K (neighbors)",
        y="Metric Value",
        color="Metric",
        title="Tuning Results",
    )
    + expand_limits(y=[0, 1])
    + theme_minimal()
    + theme(figure_size=(10, 6))
)
p_tune.show()

## Finalize the model ----------------------------------------------------

# What's the best K?
best_k = tune_results.best_params_["classifier__n_neighbors"]
print(f"\nBest K (by accuracy): {best_k}")
# (What would the one-SE rule pick?)

knn_fit = tune_results.best_estimator_


# Predict -----------------------------------------------------------------

y_pred_class = knn_fit.predict(X_test)
y_pred_proba = knn_fit.predict_proba(X_test)

print("\nFirst rows of predictions:")
print(" - Class:")
display(y_pred_class[:5])
print(" - Probs:")
display(y_pred_proba[:5])

# scikit-learn provides 3 averaging methods for dealing with multiclass
# predictions:
# - macro: compute metric for each class, then average (unweighted)
# - weighted: compute metric for each class, then average weighted by class
#   frequency
# - micro: compute metric globally by counting total true positives, false
#   negatives, etc.
# You can read about these here:
# https://scikit-learn.org/stable/modules/model_evaluation.html#multiclass-and-multilabel-classification

## Macro (standard averaging) (default)
sensitivity_macro_test = recall_score(y_test, y_pred_class, average="macro")
specificity_macro_test = specificity_score(
    y_test, y_pred_class, average="macro"
)
accuracy_test = accuracy_score(y_test, y_pred_class)

print("\n" + "=" * 60)
print("Test Set Performance (Macro averaging):")
print("=" * 60)
print(f"Sensitivity: {sensitivity_macro_test:.3f}")
print(f"Specificity: {specificity_macro_test:.3f}")
print(f"Accuracy:    {accuracy_test:.3f}")

## Weighted Macro (weight by class frequency)
sensitivity_weighted = recall_score(y_test, y_pred_class, average="weighted")
specificity_weighted = specificity_score(
    y_test, y_pred_class, average="weighted"
)
print(f"\nSensitivity (weighted): {sensitivity_weighted:.3f}")
print(f"Specificity (weighted): {specificity_weighted:.3f}")

## Micro (sort of observation wise averaging)
sensitivity_micro = recall_score(y_test, y_pred_class, average="micro")
specificity_micro = specificity_score(y_test, y_pred_class, average="micro")
print(f"\nSensitivity (micro):    {sensitivity_micro:.3f}")
print(f"Specificity (micro):    {specificity_micro:.3f}")


# Event-wise metrics (not averaged)
sensitivity_classwise = recall_score(y_test, y_pred_class, average=None)
specificity_classwise = specificity_score(y_test, y_pred_class, average=None)
print("\n" + "=" * 60)
print("Per-Class Metrics:")
print("=" * 60)

classes = knn_fit.classes_

for cls, sens, spec in zip(
    classes, sensitivity_classwise, specificity_classwise
):
    print(f"  {cls}: \tSensitivity = {sens:.3f}, Specificity = {spec:.3f}")
# We can see we have great sensitivity and specificity Gentoo, while having poor
# sensitivity for Chinstrap / specificity for Adelie. This is because the model
# is very good at predicting Gentoo, but not so good at predicting the other
# classes.

# We can get a sense for this using a ROC curve:
# For multiclass, we compute ROC for each class vs rest
roc_curves = []
for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test == cls, y_pred_proba[:, i])
    roc_curves.append(pl.DataFrame({"fpr": fpr, "tpr": tpr, "species": cls}))
roc_df = pl.concat(roc_curves)

p_roc = (
    ggplot(roc_df, aes(x="fpr", y="tpr", color="species"))
    + geom_line(size=1)
    + geom_abline(intercept=0, slope=1, linetype="dashed", color="gray")
    + labs(
        x="False Positive Rate (1 - Specificity)",
        y="True Positive Rate (Sensitivity)",
        color="Class",
        title="ROC Curves (one-vs-rest)",
    )
    + theme_minimal()
    + coord_equal()
    + xlim(0, 1)
    + ylim(0, 1)
)
p_roc.show()

# We can get an "average" AUC:
auc = roc_auc_score(y_test, y_pred_proba, multi_class="ovr")
print(f"AUC (Average) = {auc:.3f}")
