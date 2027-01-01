# import sys; sys.path.insert(0, "03 classification/")

import numpy as np
import polars as pl
from ISLP import load_data
from mlfeatures import Recipe, RecipeTransformer, StepDummy, StepNormalize
from mlfeatures import Selectors as s
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    make_scorer,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    TunedThresholdClassifierCV,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# The Data & Problem --------------------------------------------------------

Default = pl.from_pandas(load_data("Default")).with_columns(
    pl.col("default", "student").cast(pl.String).cast(pl.Categorical)
)
print(Default.schema)

# Data Splitting
Default_train, Default_test = train_test_split(
    Default,
    train_size=0.7,
    random_state=20251202,
    stratify=Default["default"],
)

X_train = Default_train.drop(["default"])
y_train = Default_train["default"]
X_test = Default_test.drop(["default"])
y_test = Default_test["default"]

# Check class distribution
display(y_train.value_counts(normalize=True))


# Fit a model -------------------------------------------------------------

# Preprocessing Spec
recipe = (
    Recipe(target="default")
    # Dummy code the categorical predictors
    .add(StepDummy(s.nominal_features()))
    # Standardize ALL predictors (including dummy coded ones)
    .add(StepNormalize(s.numeric_features()))
)

# Model Spec
knn_spec = KNeighborsClassifier(n_neighbors=15)  # arbitrary choice

knn_pipeline = Pipeline(
    steps=[
        ("preprocessor", RecipeTransformer(recipe)),
        ("classifier", knn_spec),
    ]
)

knn_pipeline.fit(X_train, y_train)


## Evaluate on hold-out set ---------------------------------

y_pred_class_50 = knn_pipeline.predict(X_test)
y_pred_proba_50 = knn_pipeline.predict_proba(X_test)


from utils import j_index_score, specificity_score

metrics = {
    "Sensitivity": lambda y, pred, proba: recall_score(
        y, pred, pos_label="Yes"
    ),
    "Specificity": lambda y, pred, proba: specificity_score(
        y, pred, pos_label="Yes"
    ),
    "Accuracy": lambda y, pred, proba: accuracy_score(y, pred),
    "J-index": lambda y, pred, proba: j_index_score(y, pred),
    "ROC AUC": lambda y, pred, proba: roc_auc_score(y, proba[:, 1]),
}

# Calculate metrics
metrics_default = {
    name: metric(y_test, y_pred_class_50, y_pred_proba_50)
    for name, metric in metrics.items()
}

print("\n" + "=" * 60)
print("Test Set Performance (threshold = 0.50):")
print("=" * 60)
for metric, value in metrics_default.items():
    print(f"{metric + ':':<13}{value:.3f}")
print("=" * 60)

# The model is pretty good, but early detection of Alzheimer's disease is
# important - we want higher sensitivity (at the cost of lower specificity).
# (Note also that the data is imbalanced, but even so...)

# What can we do?

# Find a threshold -----------------------------------------------------------

# To change the threshold, we need to tune it as a hyperparameter:
knn_tuned_tresh = TunedThresholdClassifierCV(
    knn_pipeline,
    # Define metrics to compute during tuning
    scoring=make_scorer(j_index_score, response_method="predict"),
    # Setup tuning grid for threshold
    thresholds=np.linspace(0, 1, 10),
    cv=StratifiedKFold(n_splits=10, shuffle=True, random_state=20251201),
    n_jobs=-1,
)
knn_tuned_tresh.fit(X_train, y_train)

print(f"Cut-off point found at {knn_tuned_tresh.best_threshold_:.3f}")
display(classification_report(y_test, knn_tuned_tresh.predict(X_test)))


# Predict (+ adjust) on test set ---------------------------------

y_pred_class_adjusted = knn_tuned_tresh.predict(X_test)
y_pred_proba_adjusted = knn_tuned_tresh.predict_proba(X_test)

# We can see that the class predictions do not completely agree:
comparison = (
    pl.DataFrame(
        {
            "Default (0.50)": y_pred_class_50,
            "Adjusted (thresh)": y_pred_class_adjusted,
        }
    )
    .group_by("Default (0.50)", "Adjusted (thresh)")
    .len()
    .pivot(on="Adjusted (thresh)", index="Default (0.50)", values="len")
    .fill_null(0)
    .sort("Default (0.50)")
)
print("\nPrediction comparison:")
display(comparison)

# (But note that probabilistic predictions are unaffected by adjustment)
print("\nProbabilistic predictions comparison:")
print(
    f"Correlation: {np.corrcoef(y_pred_proba_50[:, 1], y_pred_proba_adjusted[:, 1])[0, 1]:.4f}"
)

# Calculate metrics
metrics_adjusted = {
    name: metric(y_test, y_pred_class_adjusted, y_pred_proba_adjusted)
    for name, metric in metrics.items()
}

print("\n" + "=" * 60)
print(
    f"{'Metric':<15} {'Default (0.50)':<20} Adjusted ({knn_tuned_tresh.best_threshold_:.2f})"
)
print("=" * 60)
for metric, value_default in metrics_default.items():
    print(f"{metric:<15} {value_default:<20.3f} {metrics_adjusted[metric]:.3f}")
print("=" * 60)


# Final notes ------------------------------------------------

# Thresholds are only applicable to **binary classification** problems. For
# multiclass problems, the predicted class is taken as the one with the highest
# probability (for binary problems, this is equivalent to a threshold of 0.5).
# Custom by-label thresholds are typically hard to justify, and I am not aware
# of any implementations that support them in Python.

# Also note that there is something arbitrary about crossing the threshold:
# crossing the threshold by a small margin may not be meaningful. Often, even
# when interested in hard class predictions, it can be useful to report the
# predicted probabilities instead, or to use them to define a "gray area" of
# uncertainty around the threshold called an "equivocal zone".
# See:
# https://probably.tidymodels.org/articles/equivocal-zones.html

# As we can see, classification is a very very complex topic...
