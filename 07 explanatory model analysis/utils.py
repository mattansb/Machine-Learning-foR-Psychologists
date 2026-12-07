import dalex as dx
import numpy as np
import polars as pl
from marginaleffects.sklearn import ModelSklearn


def make_me_model(model, data):
    """Wrap a fitted sklearn model / pipeline for use with marginaleffects.

    marginaleffects only knows how to fit its own sklearn models (from a
    formula), so to use it with a model we already fitted - e.g., a pipeline
    with a mlfeatures recipe - we wrap it ourselves.

    Parameters
    ----------
    model : fitted sklearn estimator / pipeline that takes the raw data.
    data : polars DataFrame of the data used to fit the model (WITHOUT the
        outcome). Used by marginaleffects to build counterfactual grids.
    """
    if not isinstance(data, pl.DataFrame):
        data = pl.from_pandas(data)

    def prepare(newdata):
        # marginaleffects' datagrid() turns Categoricals into Enums, but our
        # recipe was trained on Categoricals - so we convert back.
        if not isinstance(newdata, pl.DataFrame):
            newdata = pl.from_pandas(newdata)
        return None, newdata.with_columns(
            pl.col(pl.Enum).cast(pl.String).cast(pl.Categorical)
        )

    return ModelSklearn(
        model,
        {
            "formula": prepare,
            "modeldata": data,
            "package": "sklearn",
            "engine_running": model,
            "original_columns": data.columns,
        },
    )


def make_class_explainer(model, class_name, data, y, label=None, **kwargs):
    """Create a dalex Explainer for the predicted probability of ONE class.

    dalex does not support multiclass classification, so we explain each class
    separately (one-vs-rest).

    Parameters
    ----------
    model : fitted sklearn classifier / pipeline with `predict_proba()` and
        `classes_`.
    class_name : the class whose probability is explained.
    data : the data used to explain (WITHOUT the outcome), as pandas / numpy.
    y : the multiclass outcome. It is converted to a boolean
        (`y == class_name`) for the explainer.
    label : label for the explainer. Defaults to "<model class> (<class_name>)".
    **kwargs : passed on to `dx.Explainer()` (e.g., `verbose`, `model_type`).
    """
    class_index = list(model.classes_).index(class_name)

    def predict_class_proba(model, X):
        return model.predict_proba(X)[:, class_index]

    if label is None:
        label = f"{type(model).__name__} ({class_name})"

    # Allow overriding the predict function, like in dx.Explainer
    kwargs.setdefault("predict_function", predict_class_proba)

    return dx.Explainer(
        model,
        data=data,
        y=np.asarray(y) == class_name,  # boolean outcome
        label=label,
        **kwargs,
    )
