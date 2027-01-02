# !
#  * Copyright (c) FLAML authors. All rights reserved.
#  * Licensed under the MIT License. See LICENSE file in the
#  * project root for license information.
import logging
import time
from copy import copy
from numbers import Number
from typing import Callable, Optional, Tuple, TypeVar, Union

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from flaml.automl.data import DataTransformer, group_counts
from flaml.automl.model import BaseEstimator, LGBMClassifier, TransformersEstimator
from flaml.automl.pipeline import _TaskPreprocessor
from flaml.automl.spark import ERROR as SPARK_ERROR
from flaml.automl.spark import DataFrame, Series, psDataFrame, psSeries
from flaml.automl.spark.utils import len_labels
from flaml.automl.task.factory import task_factory
from flaml.automl.task.task import Task
from flaml.automl.time_series import TimeSeriesDataset
from flaml.tune._objectives import _is_missing

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

_IMPLICIT_BINARY_CLASSIFIERS = tuple(
    cls for cls in (HistGradientBoostingClassifier, LGBMClassifier, XGBClassifier) if cls is not None
)

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        log_loss,
        mean_absolute_error,
        mean_absolute_percentage_error,
        mean_squared_error,
        ndcg_score,
        r2_score,
        roc_auc_score,
    )
except ImportError:
    pass

try:
    from flaml.fabric.autofe import Featurization
except ImportError:
    Featurization = None

if SPARK_ERROR is None:
    from flaml.automl.spark.metrics import spark_metric_loss_score


logger = logging.getLogger(__name__)


EstimatorSubclass = TypeVar("EstimatorSubclass", bound=BaseEstimator)

sklearn_metric_name_set = {
    "r2",
    "rmse",
    "mae",
    "mse",
    "accuracy",
    "roc_auc",
    "roc_auc_ovr",
    "roc_auc_ovo",
    "roc_auc_weighted",
    "roc_auc_ovr_weighted",
    "roc_auc_ovo_weighted",
    "log_loss",
    "mape",
    "f1",
    "ap",
    "ndcg",
    "micro_f1",
    "macro_f1",
}
huggingface_metric_to_mode = {
    "accuracy": "max",
    "bertscore": "max",
    "bleu": "max",
    "bleurt": "max",
    "cer": "min",
    "chrf": "max",
    "code_eval": "max",
    "comet": "max",
    "competition_math": "max",
    "coval": "max",
    "cuad": "max",
    "f1": "max",
    "gleu": "max",
    "google_bleu": "max",
    "matthews_correlation": "max",
    "meteor": "max",
    "pearsonr": "max",
    "precision": "max",
    "recall": "max",
    "rouge": "max",
    "sacrebleu": "max",
    "sari": "max",
    "seqeval": "max",
    "spearmanr": "max",
    "ter": "min",
    "wer": "min",
}
huggingface_submetric_to_metric = {"rouge1": "rouge", "rouge2": "rouge"}
# these are reported as percentages, under the "score" key
huggingface_percentage_metrics = {"chrf", "sacrebleu", "ter"}
spark_metric_name_dict = {
    "Regression": ["r2", "rmse", "mse", "mae", "var"],
    "Binary Classification": ["pr_auc", "roc_auc"],
    "Multi-class Classification": ["accuracy", "log_loss", "f1", "micro_f1", "macro_f1"],
}


def metric_loss_score(
    metric_name: str,
    y_processed_predict,
    y_processed_true,
    labels=None,
    sample_weight=None,
    groups=None,
):
    # y_processed_predict and y_processed_true are processed id labels if the original were the token labels
    if isinstance(y_processed_predict, (psDataFrame, psSeries)):
        return spark_metric_loss_score(
            metric_name,
            y_processed_predict,
            y_processed_true,
            sample_weight,
            groups,
        )
    elif is_in_sklearn_metric_name_set(metric_name):
        return sklearn_metric_loss_score(
            metric_name,
            y_processed_predict,
            y_processed_true,
            labels,
            sample_weight,
            groups,
        )
    else:
        try:
            import datasets

            datasets_metric_name = huggingface_submetric_to_metric.get(metric_name, metric_name.split(":")[0])
            metric_mode = huggingface_metric_to_mode[datasets_metric_name]

            # datasets>=3 removed load_metric; prefer evaluate if available
            try:
                import evaluate

                metric = evaluate.load(datasets_metric_name, trust_remote_code=True)
            except Exception:
                if hasattr(datasets, "load_metric"):
                    metric = datasets.load_metric(datasets_metric_name, trust_remote_code=True)
                else:
                    from datasets import load_metric as _load_metric  # older datasets

                    metric = _load_metric(datasets_metric_name, trust_remote_code=True)

            if metric_name.startswith("seqeval"):
                y_processed_true = [[labels[tr] for tr in each_list] for each_list in y_processed_true]
            else:
                # evaluate uses [0] to inspect inputs, which is a label lookup on a pandas Series.
                if isinstance(y_processed_true, Series):
                    y_processed_true = y_processed_true.to_list()
                elif metric_name in ("pearsonr", "spearmanr"):
                    y_processed_true = list(y_processed_true)
                if isinstance(y_processed_predict, Series):
                    y_processed_predict = y_processed_predict.to_list()
            score_dict = metric.compute(predictions=y_processed_predict, references=y_processed_true)
            if not isinstance(score_dict, dict):
                # e.g. wer and cer return the score itself
                score = score_dict
            elif metric_name in huggingface_percentage_metrics:
                score = score_dict["score"] / 100
            elif "rouge" in metric_name:
                score = score_dict["rouge1" if metric_name == "rouge" else metric_name]
                # evaluate returns a scalar; older datasets metrics return AggregateScore.
                if hasattr(score, "mid"):
                    score = score.mid.fmeasure
            elif metric_name.startswith("seqeval"):
                metric_submetric_names = metric_name.split(":")
                score = score_dict[metric_submetric_names[1] if len(metric_submetric_names) > 1 else "overall_accuracy"]
            else:
                score = score_dict[metric_name]
        except ImportError:
            raise ValueError(
                metric_name + " is not an built-in sklearn metric and [hf] is not installed. "
                "Currently built-in sklearn metrics are: "
                "r2, rmse, mae, mse, accuracy, roc_auc, roc_auc_ovr, roc_auc_ovo,"
                "log_loss, mape, f1, micro_f1, macro_f1, ap. "
                "If the metric is a huggingface metric, please pip install flaml[hf] ",
                "or pass a customized metric function to AutoML.fit(metric=func)",
            )
        # If the metric is not found from huggingface dataset metric list (i.e., FileNotFoundError)
        # ask the user to provide a custom metric
        except FileNotFoundError:
            raise ValueError(
                metric_name + " is neither an sklearn metric nor a huggingface metric. "
                "Currently built-in sklearn metrics are: "
                "r2, rmse, mae, mse, accuracy, roc_auc, roc_auc_ovr, roc_auc_ovo,"
                "log_loss, mape, f1, micro_f1, macro_f1, ap. "
                "Currently built-in huggingface metrics are: "
                + ", ".join(huggingface_metric_to_mode.keys())
                + ". Please pass a customized metric function to AutoML.fit(metric=func)"
            )
        if metric_mode == "max":
            return 1 - score
        else:
            return score


def is_in_sklearn_metric_name_set(metric_name: str):
    return metric_name.startswith("ndcg") or metric_name in sklearn_metric_name_set


def is_max_huggingface_metric(metric_name: str) -> bool:
    """Whether metric_loss_score returns 1 - score for this Hugging Face metric, e.g. "chrf" or "seqeval:overall_f1"."""
    name = huggingface_submetric_to_metric.get(metric_name, metric_name.split(":")[0])
    return huggingface_metric_to_mode.get(name) == "max"


def is_min_metric(metric_name: str):
    return (
        metric_name in ["rmse", "mae", "mse", "log_loss", "mape"]
        or huggingface_metric_to_mode.get(metric_name, None) == "min"
    )


def _validate_log_loss_labels(y_true, labels):
    """Reject 1D targets outside the declared label set across scikit-learn versions."""
    if labels is None:
        return
    targets = np.asarray(y_true)
    if targets.ndim == 2 and targets.shape[1] > 1:
        return
    label_values = np.asarray(labels).ravel().tolist()
    allowed = set(label_values)
    unseen = list(dict.fromkeys(label for label in targets.ravel().tolist() if label not in allowed))
    if unseen:
        raise ValueError(f"y_true contains values {unseen} not belonging to the passed labels {label_values}.")


def sklearn_metric_loss_score(
    metric_name: str,
    y_predict,
    y_true,
    labels=None,
    sample_weight=None,
    groups=None,
):
    """Loss using the specified metric.

    Args:
        metric_name: A string of the metric name, one of
            'r2', 'rmse', 'mae', 'mse', 'accuracy', 'roc_auc', 'roc_auc_ovr',
            'roc_auc_ovo', 'roc_auc_weighted', 'roc_auc_ovo_weighted', 'roc_auc_ovr_weighted',
            'log_loss', 'mape', 'f1', 'ap', 'ndcg', 'micro_f1', 'macro_f1'.
        y_predict: A 1d or 2d numpy array of the predictions which can be
            used to calculate the metric. E.g., 2d for log_loss and 1d
            for others.
        y_true: A 1d numpy array of the true labels.
        labels: A list or an array of the unique labels.
        sample_weight: A 1d numpy array of the sample weight.
        groups: A 1d numpy array of the group labels.

    Returns:
        score: A float number of the loss, the lower the better.
    """

    metric_name = metric_name.lower()
    if (
        (metric_name.startswith("roc_auc") or metric_name == "ap")
        and np.shape(y_predict)[1:] == (2,)
        and np.shape(y_true)[1:] != (2,)  # multilabel targets have a column for each label
    ):
        # Binary ROC AUC and average precision expect the scores of the positive class.
        y_predict = np.asarray(y_predict)[:, 1]

    if "r2" == metric_name:
        score = 1.0 - r2_score(y_true, y_predict, sample_weight=sample_weight)
    elif metric_name == "rmse":
        score = np.sqrt(mean_squared_error(y_true, y_predict, sample_weight=sample_weight))
    elif metric_name == "mae":
        score = mean_absolute_error(y_true, y_predict, sample_weight=sample_weight)
    elif metric_name == "mse":
        score = mean_squared_error(y_true, y_predict, sample_weight=sample_weight)
    elif metric_name == "accuracy":
        score = 1.0 - accuracy_score(y_true, y_predict, sample_weight=sample_weight)
    elif metric_name == "roc_auc":
        score = 1.0 - roc_auc_score(y_true, y_predict, sample_weight=sample_weight)
    elif metric_name == "roc_auc_ovr":
        score = 1.0 - roc_auc_score(y_true, y_predict, sample_weight=sample_weight, multi_class="ovr")
    elif metric_name == "roc_auc_ovo":
        score = 1.0 - roc_auc_score(y_true, y_predict, sample_weight=sample_weight, multi_class="ovo")
    elif metric_name == "roc_auc_weighted":
        score = 1.0 - roc_auc_score(y_true, y_predict, sample_weight=sample_weight, average="weighted")
    elif metric_name == "roc_auc_ovo_weighted":
        score = 1.0 - roc_auc_score(
            y_true,
            y_predict,
            sample_weight=sample_weight,
            average="weighted",
            multi_class="ovo",
        )
    elif metric_name == "roc_auc_ovr_weighted":
        score = 1.0 - roc_auc_score(
            y_true,
            y_predict,
            sample_weight=sample_weight,
            average="weighted",
            multi_class="ovr",
        )
    elif "log_loss" == metric_name:
        _validate_log_loss_labels(y_true, labels)
        score = log_loss(y_true, y_predict, labels=labels, sample_weight=sample_weight)
    elif "mape" == metric_name:
        try:
            score = mean_absolute_percentage_error(y_true, y_predict, sample_weight=sample_weight)
        except ValueError:
            return np.inf
    elif "micro_f1" == metric_name:
        score = 1 - f1_score(y_true, y_predict, sample_weight=sample_weight, average="micro")
    elif "macro_f1" == metric_name:
        score = 1 - f1_score(y_true, y_predict, sample_weight=sample_weight, average="macro")
    elif "f1" == metric_name:
        score = 1 - f1_score(y_true, y_predict, sample_weight=sample_weight)
    elif "ap" == metric_name:
        score = 1 - average_precision_score(y_true, y_predict, sample_weight=sample_weight)
    elif "ndcg" in metric_name:
        if "@" in metric_name:
            k = int(metric_name.split("@", 1)[-1])
            counts = group_counts(groups)
            score = 0
            psum = 0
            for c in counts:
                score -= ndcg_score(
                    np.asarray([y_true[psum : psum + c]]),
                    np.asarray([y_predict[psum : psum + c]]),
                    k=k,
                )
                psum += c
            score /= len(counts)
            score += 1
        else:
            score = 1 - ndcg_score([y_true], [y_predict])
    return score


def get_y_pred(estimator, X, eval_metric, task: Task):
    if eval_metric in ["roc_auc", "ap", "roc_auc_weighted"] and task.is_binary():
        y_pred_classes = estimator.predict_proba(X)
        if isinstance(y_pred_classes, (psSeries, psDataFrame)):
            y_pred = y_pred_classes
        else:
            y_pred = y_pred_classes[:, 1] if y_pred_classes.ndim > 1 else y_pred_classes
    elif eval_metric in [
        "log_loss",
        "roc_auc",
        "roc_auc_ovr",
        "roc_auc_ovo",
        "roc_auc_ovo_weighted",
        "roc_auc_ovr_weighted",
    ]:
        y_pred = estimator.predict_proba(X)
    else:
        y_pred = _restrict_to_sole_class(estimator.predict(X), estimator, {})

    if isinstance(y_pred, (Series, DataFrame)):
        y_pred = y_pred.values

    return y_pred


def to_numpy(x):
    if isinstance(x, (Series, DataFrame)):
        x = x.values
    else:
        x = np.asarray(x)

    return x.reshape((-1, 1))


def _attach_task_preprocessor(estimator, task):
    if getattr(task, "_preprocess_for_autofe", False):
        estimator._flaml_preprocessor = _TaskPreprocessor(task, DataTransformer(), preserve_features=True)


def compute_estimator(
    X_train,
    y_train,
    X_val,
    y_val,
    weight_val,
    groups_val,
    budget,
    kf,
    config_dic: dict,
    task: Union[str, Task],
    estimator_name: str,
    eval_method: str,
    eval_metric: Union[str, Callable],
    best_val_loss=np.inf,
    n_jobs: Optional[int] = 1,  # some estimators of EstimatorSubclass don't accept n_jobs. Should be None in that case.
    estimator_class: Optional[EstimatorSubclass] = None,
    cv_score_agg_func: Optional[callable] = None,
    log_training_metric: Optional[bool] = False,
    fit_kwargs: Optional[dict] = None,
    free_mem_ratio=0,
    y_train_all=None,
    training_labels=None,
):
    if isinstance(task, str):
        task = task_factory(task, X_train, y_train)
    if fit_kwargs is None:
        fit_kwargs = {}

    fe_params = {}
    for param, value in config_dic.items():
        if param.startswith("fe."):
            fe_params[param] = value

    for param, value in fe_params.items():
        config_dic.pop(param)

    autofe = None
    if fe_params and Featurization is None:
        raise ImportError("Recorded AutoFE stages require flaml[autofe].")
    if Featurization is not None and fe_params:
        autofe = Featurization(params=fe_params, task=task)

    estimator_class = estimator_class or task.estimator_class_from_str(estimator_name)
    estimator = estimator_class(
        **config_dic,
        task=task,
        n_jobs=n_jobs,
    )

    estimator.autofe = autofe
    _attach_task_preprocessor(estimator, task)

    if isinstance(estimator, TransformersEstimator):
        # TODO: move the partial function to nlp
        fit_kwargs["metric"] = eval_metric
        fit_kwargs["X_val"] = X_val
        fit_kwargs["y_val"] = y_val

    if "holdout" == eval_method:
        labels = fit_kwargs.get("label_list")  # pass the label list on to compute the evaluation metric
        if (
            labels is None
            and isinstance(eval_metric, str)
            and y_train is not None
            and task.is_classification()
            and not task.is_token_classification()
        ):
            # Match evaluate_model_CV: a trial's sample can omit a class, so use
            # the full training targets when choosing labels for its metric.
            labels = training_labels
            if labels is None:
                _, labels = len_labels(y_train if y_train_all is None else y_train_all, return_labels=True)
        val_loss, metric_for_logging, train_time, pred_time = get_val_loss(
            config_dic,
            estimator,
            X_train,
            y_train,
            X_val,
            y_val,
            weight_val,
            groups_val,
            eval_metric,
            task,
            labels=labels,
            budget=budget,
            log_training_metric=log_training_metric,
            fit_kwargs=fit_kwargs,
            free_mem_ratio=free_mem_ratio,
        )
    else:
        val_loss, metric_for_logging, train_time, pred_time = task.evaluate_model_CV(
            config_dic,
            estimator,
            X_train,
            y_train,
            budget,
            kf,
            eval_metric,
            best_val_loss,
            cv_score_agg_func,
            log_training_metric=log_training_metric,
            fit_kwargs=fit_kwargs,
            free_mem_ratio=free_mem_ratio,
        )

    if isinstance(estimator, TransformersEstimator):
        del fit_kwargs["metric"], fit_kwargs["X_val"], fit_kwargs["y_val"]

    # Custom metrics and aggregation functions can return a scalar array or tensor instead of a number.
    if (
        not isinstance(val_loss, Number)
        and getattr(val_loss, "shape", None) == ()
        and hasattr(val_loss, "item")
        and not np.ma.is_masked(val_loss)
    ):
        val_loss = val_loss.item()
    return estimator, val_loss, metric_for_logging, train_time, pred_time


def train_estimator(
    config_dic: dict,
    X_train,
    y_train,
    task: str,
    estimator_name: str,
    n_jobs: Optional[int] = 1,  # some estimators of EstimatorSubclass don't accept n_jobs. Should be None in that case.
    estimator_class: Optional[EstimatorSubclass] = None,
    budget=None,
    fit_kwargs: Optional[dict] = None,
    eval_metric=None,
    free_mem_ratio=0,
) -> Tuple[Union[EstimatorSubclass, Pipeline], float]:
    start_time = time.time()
    config_dic = config_dic.copy()
    fe_params = {}
    for param, value in config_dic.items():
        if param.startswith("fe."):
            fe_params[param] = value

    for param, value in fe_params.items():
        config_dic.pop(param)

    autofe = None
    if fe_params and Featurization is None:
        raise ImportError("Recorded AutoFE stages require flaml[autofe].")
    if Featurization is not None and fe_params:
        autofe = Featurization(params=fe_params, task=task)

    estimator_class = estimator_class or task.estimator_class_from_str(estimator_name)
    estimator = estimator_class(
        **config_dic,
        task=task,
        n_jobs=n_jobs,
    )

    estimator.autofe = autofe
    _attach_task_preprocessor(estimator, task)
    if X_train is not None:
        _validate_autofe_classes(y_train, task)
        preprocessor = getattr(estimator, "_flaml_preprocessor", None)
        if preprocessor is not None:
            X_train = preprocessor.fit_transform(X_train, y_train)
        if autofe is not None:
            X_train = autofe.fit_transform(X_train, y_train)

    if fit_kwargs is None:
        fit_kwargs = {}

    if isinstance(estimator, TransformersEstimator):
        fit_kwargs["metric"] = eval_metric

    if X_train is not None:
        X_train, y_train = _resample_training_data(X_train, y_train, task)
        train_time = estimator.fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **fit_kwargs)
    else:
        if not task.is_ts_forecast():
            estimator = estimator.estimator_class(**estimator.params)
        if autofe is not None:
            estimator = Pipeline([("autofe", autofe), ("estimator", estimator)])
    train_time = time.time() - start_time
    return estimator, train_time


def _validate_resampler_task(resampler, task=None, X=None):
    if resampler is None:
        return
    from flaml.automl.task.task import TS_FORECAST
    from flaml.automl.time_series.ts_data import TimeSeriesDataset

    forecasting = task in TS_FORECAST if isinstance(task, str) else task is not None and task.is_ts_forecast()
    if forecasting or isinstance(X, TimeSeriesDataset):
        raise ValueError("Generic resampling is not supported for forecast or panel tasks.")


def _validate_resampler(resampler, groups, ensemble, fit_kwargs, fit_kwargs_by_estimator, *, task=None):
    if resampler is None:
        return fit_kwargs, fit_kwargs_by_estimator
    _validate_resampler_task(resampler, task)
    if ensemble:
        raise ValueError(
            "Cannot combine 'resampler' with 'ensemble' because stacking performs "
            "internal cross-validation where pre-resampling can leak synthetic samples "
            "across folds. Disable ensemble or omit resampler."
        )
    metadata_sources = [fit_kwargs] + list((fit_kwargs_by_estimator or {}).values())
    if any(kwargs.get("sample_weight") is not None for kwargs in metadata_sources):
        raise ValueError(
            "Cannot combine 'resampler' with 'sample_weight' (including via "
            "fit_kwargs_by_estimator); resampling breaks the 1-to-1 row alignment "
            "with sample weights. Use either resampling or sample weighting, not both."
        )
    if groups is not None or any(kwargs.get("groups") is not None for kwargs in metadata_sources):
        raise ValueError(
            "Cannot combine 'resampler' with 'groups' because resampling breaks the "
            "1-to-1 row alignment with group labels."
        )
    if not callable(getattr(resampler, "fit_resample", None)):
        raise TypeError(
            "'resampler' must expose a fit_resample(X, y) -> (X, y) method "
            "(e.g., an imbalanced-learn BaseSampler such as SMOTE)."
        )
    try:
        from sklearn.base import clone

        clone(resampler)
    except Exception as e:
        raise TypeError(
            "'resampler' must be cloneable via sklearn.base.clone (implement "
            "get_params/set_params, e.g. by subclassing sklearn.base.BaseEstimator); "
            f"cloning failed with: {e}"
        ) from e
    return (
        {key: value for key, value in fit_kwargs.items() if key != "sample_weight"},
        {
            name: {key: value for key, value in kwargs.items() if key != "sample_weight"}
            for name, kwargs in (fit_kwargs_by_estimator or {}).items()
        },
    )


def _validate_autofe_classes(y_train, task=None, expected_classes=None):
    if expected_classes is None:
        expected_classes = getattr(task, "_autofe_classes", None)
    if expected_classes is not None and set(np.unique(y_train)) != set(expected_classes):
        raise ValueError(
            "AutoFE requires every class to be represented in the effective training data. "
            "Use a suitable split and a resampler that preserves the class vocabulary."
        )


def _resample_training_data(X_train, y_train, task=None, *, resampler=None, expected_classes=None):
    if resampler is None:
        resampler = getattr(task, "_resampler", None)
    if resampler is None:
        return X_train, y_train
    _validate_resampler_task(resampler, task, X_train)
    from sklearn.base import clone

    if isinstance(task, str):
        from flaml.automl.task.factory import task_factory

        task = task_factory(task, X_train, y_train)
    if expected_classes is None and task is not None and task.is_classification():
        expected_classes = getattr(task, "_resampler_classes", None)
        if expected_classes is None:
            expected_classes = np.unique(y_train)
    if expected_classes is not None and set(np.unique(y_train)) != set(expected_classes):
        raise ValueError(
            "Resampling requires every class in the advertised class vocabulary to be represented in training."
        )
    X_train, y_train = clone(resampler).fit_resample(X_train, y_train)
    if expected_classes is not None and set(np.unique(y_train)) != set(expected_classes):
        raise ValueError("Resampling must preserve every class in the training data's class vocabulary.")
    return X_train, y_train


def norm_confusion_matrix(y_true: Union[np.array, Series], y_pred: Union[np.array, Series]):
    """normalized confusion matrix.

    Args:
        y_true: A numpy array or a pandas series of true labels.
        y_pred: A numpy array or a pandas series of predicted labels.

    Returns:
        A row-normalized confusion matrix. Classes absent from y_true have zero rows.
    """
    from sklearn.metrics import confusion_matrix

    return confusion_matrix(y_true, y_pred, normalize="true")


def multi_class_curves(
    y_true: Union[np.array, Series],
    y_pred_proba: Union[np.ndarray, DataFrame],
    curve_func: Callable,
):
    """Binarize the data for multi-class tasks and produce ROC or precision-recall curves.

    Args:
        y_true: A numpy array or a pandas series of true labels.
        y_pred_proba: A numpy array or pandas DataFrame of predicted probabilities,
            with one column per class present in y_true, in sorted class order.
        curve_func: A function to produce a curve (e.g., roc_curve or precision_recall_curve).

    Returns:
        A tuple of two dictionaries with the same set of keys (class indices).
        The first dictionary curve_x stores the x coordinates of each curve, e.g.,
            curve_x[0] is an 1D array of the x coordinates of class 0.
        The second dictionary curve_y stores the y coordinates of each curve, e.g.,
            curve_y[0] is an 1D array of the y coordinates of class 0.
    """
    from sklearn.preprocessing import label_binarize

    classes = np.unique(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    if y_pred_proba.ndim != 2:
        raise ValueError("y_pred_proba must be a 2D array with one column per class.")
    if y_pred_proba.shape[1] != len(classes):
        raise ValueError(
            f"y_pred_proba has {y_pred_proba.shape[1]} columns, but y_true has {len(classes)} classes. "
            "Pass one column for each class in y_true, in sorted class order."
        )
    y_true_binary = label_binarize(y_true, classes=classes)
    if len(classes) == 2 and y_true_binary.shape[1] == 1:
        # For binary labels, expand the single indicator for classes[1] unless already one-hot encoded.
        y_true_binary = np.hstack((1 - y_true_binary, y_true_binary))

    curve_x, curve_y = {}, {}
    for i in range(len(classes)):
        curve_x[i], curve_y[i], _ = curve_func(y_true_binary[:, i], y_pred_proba[:, i])
    return curve_x, curve_y


def _transform_validation_data(transformer, X):
    if isinstance(X, TimeSeriesDataset) and hasattr(transformer, "_transform_validation_data"):
        return transformer._transform_validation_data(X)
    start = time.perf_counter()
    transformed = transformer.transform(X)
    return transformed, time.perf_counter() - start


def get_val_loss(
    config,
    estimator,
    X_train,
    y_train,
    X_val,
    y_val,
    weight_val,
    groups_val,
    eval_metric,
    task,
    labels=None,
    budget=None,
    log_training_metric=False,
    fit_kwargs={},
    free_mem_ratio=0,
):
    start = time.time()
    validation_transform_time = 0.0
    _validate_autofe_classes(y_train, task)
    preprocessor = getattr(estimator, "_flaml_preprocessor", None)
    if preprocessor is not None:
        X_train = preprocessor.fit_transform(X_train, y_train)
        if X_val is not None:
            X_val, transform_time = _transform_validation_data(preprocessor, X_val)
            validation_transform_time += transform_time
    autofe = getattr(estimator, "autofe", None)
    if autofe is not None:
        # This runs separately for each CV fold as well as for a holdout split.
        X_train = autofe.fit_transform(X_train, y_train)
        if X_val is not None:
            X_val, transform_time = _transform_validation_data(autofe, X_val)
            validation_transform_time += transform_time
    # if groups_val is not None:
    #     fit_kwargs['groups_val'] = groups_val
    #     fit_kwargs['X_val'] = X_val
    #     fit_kwargs['y_val'] = y_val
    X_train, y_train = _resample_training_data(X_train, y_train, task)
    estimator.fit(X_train, y_train, budget=budget, free_mem_ratio=free_mem_ratio, **fit_kwargs)
    val_loss, metric_for_logging, pred_time, _ = _eval_estimator(
        config,
        estimator,
        X_train,
        y_train,
        X_val,
        y_val,
        weight_val,
        groups_val,
        eval_metric,
        task,
        labels,
        log_training_metric,
        fit_kwargs,
    )
    if validation_transform_time:
        if isinstance(X_val, TimeSeriesDataset):
            num_val_rows = len(X_val.test_data) if X_val.test_data is not None else 0
        else:
            num_val_rows = X_val.shape[0]
        if num_val_rows:
            pred_time += validation_transform_time / num_val_rows
            metric_for_logging["pred_time"] = pred_time
        else:
            logger.warning("Skipping per-row transform latency for an empty validation partition.")
    if hasattr(estimator, "intermediate_results"):
        metric_for_logging["intermediate_results"] = estimator.intermediate_results
    train_time = time.time() - start
    return val_loss, metric_for_logging, train_time, pred_time


def default_cv_score_agg_func(val_loss_folds, log_metrics_folds):
    metric_to_minimize = sum(val_loss_folds) / len(val_loss_folds)
    metrics_to_log = None
    for single_fold in log_metrics_folds:
        if metrics_to_log is None:
            metrics_to_log = single_fold
        elif isinstance(metrics_to_log, dict):
            # a metric without a value in one of the folds has no average: it stays None
            folds = metrics_to_log, single_fold
            metrics_to_log = {
                k: None if any(_is_missing(fold.get(k)) for fold in folds) else metrics_to_log[k] + single_fold[k]
                for k in {**metrics_to_log, **single_fold}
            }
        else:
            metrics_to_log += single_fold
    if metrics_to_log:
        n = len(val_loss_folds)
        metrics_to_log = (
            {k: None if _is_missing(v) else v / n for k, v in metrics_to_log.items()}
            if isinstance(metrics_to_log, dict)
            else metrics_to_log / n
        )
    return metric_to_minimize, metrics_to_log


def _is_probability_output(estimator, options):
    if any(options.get(key) for key in ("raw_score", "pred_leaf", "pred_contrib")):
        return False
    # Only unwrap FLAML's pass-through method. A custom learner can turn margins into probabilities.
    predict_proba = getattr(estimator, "predict_proba", None)
    if getattr(predict_proba, "__func__", None) is BaseEstimator.predict_proba:
        estimator = estimator.model
        predict_proba = getattr(estimator, "predict_proba", None)
    return not (
        LGBMClassifier is not None
        and getattr(predict_proba, "__func__", None) is LGBMClassifier.predict_proba
        and callable(estimator.objective_)
    )


def _is_sole_class_implicit_binary(estimator):
    """Whether a one-class fit uses a binary API that can emit an implicit second class."""
    if not isinstance(getattr(estimator, "model", estimator), _IMPLICIT_BINARY_CLASSIFIERS):
        return False
    classes = getattr(estimator, "classes_", None)
    return classes is not None and len(classes) == 1


def _is_label_output(estimator, options):
    if any(options.get(key) for key in ("output_margin", "raw_score", "pred_leaf", "pred_contrib")):
        return False
    # LightGBM returns raw scores for callable objectives regardless of wrapper overrides.
    underlying = getattr(estimator, "model", estimator)
    return not (
        LGBMClassifier is not None
        and isinstance(underlying, LGBMClassifier)
        and callable(getattr(underlying, "objective_", None))
    )


def _restrict_to_sole_class(predictions, estimator, options):
    """Keep label predictions within the sole observed class, leaving diagnostic outputs unchanged."""
    if (
        isinstance(predictions, (DataFrame, Series, psDataFrame, psSeries))
        or not _is_sole_class_implicit_binary(estimator)
        or not _is_label_output(estimator, options)
    ):
        return predictions
    values = np.asarray(predictions)
    if values.ndim != 1:
        return predictions
    return np.full(values.shape, estimator.classes_[0], dtype=np.asarray(estimator.classes_).dtype)


def _align_class_probabilities(predictions, estimator, labels, *, log=False):
    """Match sampled classifiers' (log-)probability columns to the supplied label order."""
    if labels is None or isinstance(predictions, (psDataFrame, psSeries)):
        return predictions
    classes = getattr(estimator, "classes_", None)
    probabilities = np.asarray(predictions)
    if classes is None or probabilities.ndim != 2:
        return predictions
    # Normalize over the sole observed class before aligning binary or multiclass labels.
    if probabilities.shape[1] == 2 and len(np.unique(labels)) > 1 and _is_sole_class_implicit_binary(estimator):
        # Invalid backend rows must not become confident finite predictions.
        # Negative infinity is a valid log-probability.
        finite = np.isfinite(np.exp(probabilities) if log else probabilities).all(axis=1, keepdims=True)
        probabilities = np.where(finite, np.full_like(probabilities[:, :1], 0 if log else 1), np.nan)
    if probabilities.shape[1] != len(classes):
        return predictions
    labels = np.asarray(labels)
    if np.array_equal(classes, labels):
        return predictions
    positions = {label: index for index, label in enumerate(labels)}
    if any(label not in positions for label in classes):
        return predictions
    aligned = np.full((len(probabilities), len(labels)), -np.inf if log else 0, dtype=probabilities.dtype)
    aligned[:, [positions[label] for label in classes]] = probabilities
    return aligned


def _align_log_loss_probabilities(predictions, estimator, labels):
    """Align probability columns to sklearn log_loss's sorted label order."""
    if labels is None or isinstance(predictions, (psDataFrame, psSeries)):
        return predictions
    return _align_class_probabilities(predictions, estimator, np.unique(labels))


def _eval_estimator(
    config,
    estimator,
    X_train,
    y_train,
    X_val,
    y_val,
    weight_val,
    groups_val,
    eval_metric,
    task,
    labels=None,
    log_training_metric=False,
    fit_kwargs={},
):
    if isinstance(eval_metric, str):
        if isinstance(X_val, TimeSeriesDataset):
            num_val_rows = 0 if X_val.test_data is None else len(X_val.test_data)
        else:
            num_val_rows = X_val.shape[0]
        if not num_val_rows:
            logger.warning("Skipping prediction for an empty validation partition.")
            return np.inf, {"pred_time": 0.0}, 0.0, None
        pred_start = time.time()
        val_pred_y = get_y_pred(estimator, X_val, eval_metric, task)
        if eval_metric == "log_loss":
            val_pred_y = _align_log_loss_probabilities(val_pred_y, estimator, labels)

        # TODO: why are integer labels being cast to str in the first place?

        if isinstance(val_pred_y, (Series, DataFrame, np.ndarray)):
            test = val_pred_y if isinstance(val_pred_y, np.ndarray) else val_pred_y.values
            if not np.issubdtype(test.dtype, np.number):
                # some NLP models return a list
                val_pred_y = val_pred_y.astype(str)

        if isinstance(X_val, TimeSeriesDataset):
            y_val = X_val.test_data[X_val.target_names].values.astype(val_pred_y.dtype)
            y_train = X_val.train_data[X_val.target_names].values.astype(val_pred_y.dtype)

        pred_time = (time.time() - pred_start) / num_val_rows

        try:
            val_loss = metric_loss_score(
                eval_metric,
                y_processed_predict=val_pred_y,
                y_processed_true=y_val,
                labels=labels,
                sample_weight=weight_val,
                groups=groups_val,
            )
        except ValueError as e:
            # `r2_score` and other metrics may raise a `ValueError` when a model returns `inf` or `nan` values. In this case, we set the val_loss to infinity.
            val_loss = np.inf
            logger.warning(f"ValueError {e} happened in `metric_loss_score`, set `val_loss` to `np.inf`")
        metric_for_logging = {"pred_time": pred_time}
        if log_training_metric and not getattr(estimator, "_supports_in_sample_prediction", True):
            logger.warning(
                "Skipping training metric for %s: in-sample prediction is unsupported.", type(estimator).__name__
            )
        elif log_training_metric:
            # For time series forecasting, X_train may be a sampled dataset whose
            # test partition can be empty. Use the training partition from X_val
            # (which is the dataset used to define y_train above) to keep shapes
            # aligned and avoid empty prediction inputs.
            X_train_for_metric = X_val.X_train if isinstance(X_val, TimeSeriesDataset) else X_train
            train_pred_y = get_y_pred(estimator, X_train_for_metric, eval_metric, task)
            if eval_metric == "log_loss":
                train_pred_y = _align_log_loss_probabilities(train_pred_y, estimator, labels)
            metric_for_logging["train_loss"] = metric_loss_score(
                eval_metric,
                train_pred_y,
                y_train,
                labels,
                fit_kwargs.get("sample_weight"),
                fit_kwargs.get("groups"),
            )
    else:  # customized metric function
        val_loss, metric_for_logging = eval_metric(
            X_val,
            y_val,
            estimator,
            copy(labels),
            X_train,
            y_train,
            weight_val,
            fit_kwargs.get("sample_weight"),
            config,
            groups_val,
            fit_kwargs.get("groups"),
        )
        pred_time = metric_for_logging.get("pred_time", 0)
        val_pred_y = None
        # eval_metric may return val_pred_y but not necessarily. Setting None for now.
    return val_loss, metric_for_logging, pred_time, val_pred_y
