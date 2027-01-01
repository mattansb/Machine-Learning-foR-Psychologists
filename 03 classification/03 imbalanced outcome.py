# import sys; sys.path.insert(0, "03 classification/")

import polars as pl
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline  # we need a different pipe!
from imblearn.under_sampling import RandomUnderSampler
from ISLP import load_data
from mlfeatures import (
    Recipe,
    RecipeTransformer,
    StepDropZeroVariance,
    StepNormalize,
)
from mlfeatures import Selectors as s
from plotnine import *
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# The Data & Problem --------------------------------------------------------

Caravan = pl.from_pandas(load_data("Caravan")).with_columns(
    pl.col("Purchase").cast(pl.String).cast(pl.Categorical)
)
print(Caravan.shape)


# Data Splitting
Caravan_train, Caravan_test = train_test_split(
    Caravan,
    train_size=0.7,
    random_state=20251202,
    stratify=Caravan["Purchase"],
)

y_train = Caravan_train["Purchase"]
X_train = Caravan_train.drop(["Purchase"])
y_test = Caravan_test["Purchase"]
X_test = Caravan_test.drop(["Purchase"])


display(y_train.value_counts(normalize=True))
# As we can see, the classes are very unbalanced.

# Note we used a stratified split, so that both the train and test set have
# about the ~same distribution of classes. This is particularly important with
# imbalanced data.
display(y_test.value_counts(normalize=True))


# The worst model ---------------------------------------------------------
# The data imbalance means that, technically, we can achieve high accuracy by
# simply predicting "No"....

dummy_model = DummyClassifier().fit(X_train, y_train)
# The dummy model is the worst possible model - it does not use any information
# in X, only the distribution of Y in the training set.
# - For regression, it always predicts mean(Y)
# - For classification, it predicts the frequent class and base rate
#   probabilities.
# These models are good for benchmarking.

# But like a "real" model, it can be used to generate predictions on new data:
y_pred_null = dummy_model.predict(X_test)
y_pred_proba_null = dummy_model.predict_proba(X_test)

# same as:
# y_pred_null = np.array(["No"] * len(y_test))
# y_pred_proba_null = np.tile(
#     y_train.value_counts(normalize=True), (len(y_test), 1)
# )

# Confusion matrix
labels = dummy_model.classes_
cm_null = confusion_matrix(y_test, y_pred_null, labels=labels)
print("\nNull model confusion matrix:")
display(
    pl.DataFrame(cm_null, schema=labels).insert_column(0, pl.Series("", labels))
)


# But as we can see, we have no sensitivity!
from utils import specificity_score

accuracy_null = accuracy_score(y_test, y_pred_null)
sensitivity_null = recall_score(y_test, y_pred_null, pos_label="Yes")
specificity_null = specificity_score(y_test, y_pred_null, pos_label="Yes")

print("\n" + "=" * 60)
print("Null Model Performance:")
print("=" * 60)
print(f"Accuracy:    {accuracy_null:.3f}")
print(f"Sensitivity: {sensitivity_null:.3f}")
print(f"Specificity: {specificity_null:.3f}")
print("=" * 60)


# Training with Imbalance Data --------------------------------------------

# Standardize the predictors (KNN requires it), after dropping any constant
# columns (which cannot be standardized)
recipe = (
    Recipe(target="Purchase")
    .add(StepDropZeroVariance(s.numeric_features()))
    .add(StepNormalize(s.numeric_features()))
)

knn_pipe = Pipeline(
    steps=[
        ("prep", RecipeTransformer(recipe)),
        ("classifier", KNeighborsClassifier(n_neighbors=10)),
    ]
)

knn_pipe.fit(X_train, y_train)


# Up- and Down-Sampling ---------------------------------------------------

# We can also sample our data such that we artificially achieve class balances.
# The main methods are:
# down-sampling:
#   randomly subset all the classes in the training set so that their class
#   frequencies match the least prevalent class.
# up-sampling:
#   randomly sample (with replacement) the minority class(es) to be the same
#   size as the majority class.
# hybrid methods:
#   techniques such as SMOTE and ROSE down-sample the majority class and
#   synthesize new data points in the minority class.
# See https://imbalanced-learn.org/

# We will use up- and down-sampling:

knn_down_pipe = Pipeline(
    steps=[
        ("prep", RecipeTransformer(recipe).set_output(transform="pandas")),
        ("downsamp", RandomUnderSampler(random_state=20251202)),  # added here
        ("classifier", KNeighborsClassifier(n_neighbors=10)),
    ]
)

knn_up_pipe = Pipeline(
    steps=[
        ("prep", RecipeTransformer(recipe).set_output(transform="pandas")),
        ("upsamp", RandomOverSampler(random_state=20251202)),  # added here
        ("classifier", KNeighborsClassifier(n_neighbors=10)),
    ]
)

# Note these are imblearn.pipeline.Pipeline() and NOT
# sklearn.pipeline.Pipeline()!
# (The samplers do not support polars, so the recipe outputs a pandas frame.)

knn_down_pipe.fit(X_train, y_train)
knn_up_pipe.fit(X_train, y_train)


# Importance weights ----------------------------------------------------

# Some models (e.g., decision trees, glm, etc.) can also accept importance
# weights during training. This is another way to handle imbalanced data:
# telling the model that some classes (e.g., the rare, target classes) are more
# important than others.
# (Importance weights can be used for balanced data as well, and even for
# regression tasks, e.g., to# prioritize some cases over others.)

# For example, we can decide that the target class ("Yes") is 10x more important
# than the majority class ("No") (in our training data, the odds are about 1:15,
# so).
# Unfortunately, knn does not support importance weights, so we will use a
# simple logistic regression model instead:
logit_fit = LogisticRegression(penalty=None, class_weight={"Yes": 10, "No": 1})
# Use class_weight="balanced" to automatically use weights that are *inversely*
# proportional to class frequencies.
logit_fit.fit(X_train, y_train)


# Comparing Results -------------------------------------------------------

# Get predictions from all models
models = {
    "NULL": dummy_model,
    "None": knn_pipe,
    "Up": knn_up_pipe,
    "Down": knn_down_pipe,
    "Weights": logit_fit,
}

y_preds = {method: model.predict(X_test) for method, model in models.items()}
y_pred_probas = {
    method: model.predict_proba(X_test) for method, model in models.items()
}


# Calculate metrics for each method
metrics_df = pl.DataFrame(
    {
        "Method": method,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Sensitivity": recall_score(y_test, y_pred, pos_label="Yes"),
        "Specificity": specificity_score(y_test, y_pred),
    }
    for method, y_pred in y_preds.items()
)

print("\n" + "=" * 60)
print("Performance Comparison:")
print("=" * 60)
display(metrics_df)
print("=" * 60)
# As we can see, the accuracy (and specificity) have dropped, but sensitivity is
# higher.


# We can also compare ROC curves and AUCs:
roc_curves = []
for method, y_pred_proba in y_pred_probas.items():
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1], pos_label="Yes")
    roc_curves.append(pl.DataFrame({"fpr": fpr, "tpr": tpr, "Method": method}))
roc_df = pl.concat(roc_curves)

p_roc = (
    ggplot(roc_df, aes(x="fpr", y="tpr", color="Method"))
    + geom_line(size=1)
    + geom_abline(intercept=0, slope=1, linetype="dashed", color="gray")
    + labs(
        x="False Positive Rate (1 - Specificity)",
        y="True Positive Rate (Sensitivity)",
        title="ROC Curves by Sampling Method",
        color="Method",
    )
    + theme_minimal()
    + coord_equal()
    + xlim(0, 1)
    + ylim(0, 1)
)
p_roc.show()

# Calculate AUC for each method
for method, y_pred_proba in y_pred_probas.items():
    auc = roc_auc_score(y_test, y_pred_proba[:, 1])
    print(f"  {method}: {auc:.3f}")
