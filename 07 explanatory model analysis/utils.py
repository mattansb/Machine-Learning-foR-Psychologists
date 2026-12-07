import dalex as dx
import numpy as np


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
