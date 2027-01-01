# Task Oriented AutoML

## Overview

[`flaml.AutoML`](/docs/reference/automl/automl#automl-objects) is a class for task-oriented AutoML. It can be used as a scikit-learn style estimator with the standard `fit` and `predict` functions. The minimal inputs from users are the training data and the task type.

- Training data:
  - numpy array. When the input data are stored in numpy array, they are passed to `fit()` as `X_train` and `y_train`.
  - pandas dataframe. When the input data are stored in pandas dataframe, they are passed to `fit()` either as `X_train` and `y_train`, or as `dataframe` and `label`.
- Tasks (specified via `task`):
  - 'classification': classification with tabular data.
  - 'regression': regression with tabular data.
  - 'ts_forecast': time series forecasting.
  - 'ts_forecast_classification': time series forecasting for classification.
  - 'ts_forecast_panel': time series forecasting for panel datasets (multiple time series).
  - 'rank': learning to rank.
  - 'seq-classification': sequence classification.
  - 'seq-regression': sequence regression.
  - 'summarization': text summarization.
  - 'token-classification': token classification.
  - 'multichoice-classification': multichoice classification.

Two optional inputs are `time_budget` and `max_iter` for searching models and hyperparameters. When both are unspecified, only one model per estimator will be trained (using our [zero-shot](Zero-Shot-AutoML) technique). When `time_budget` is provided, there can be randomness in the result due to runtime variance.

A typical way to use `flaml.AutoML`:

```python
# Prepare training data
# ...
from flaml import AutoML

automl = AutoML()
automl.fit(X_train, y_train, task="regression", time_budget=60, **other_settings)
# Save the model
automl.pickle("automl.pkl")

# At prediction time
automl = AutoML.load_pickle("automl.pkl")
pred = automl.predict(X_test)
```

FLAML also supports plain `pickle.dump()` / `pickle.load()`, but `automl.pickle()` / `AutoML.load_pickle()` is recommended,
especially when Spark estimators are involved.

If users provide the minimal inputs only, `AutoML` uses the default settings for optimization metric, estimator list etc.

FLAML 3.0 adds opt-in [tunable feature engineering and pipeline export](Fabric-Integration#tunable-feature-engineering-and-pipeline-export),
plus [MLflow integration and visualization](Fabric-Integration#mlflow-and-visualization)
shared with Microsoft Fabric. These features can also be used in ordinary Python environments.

An explicit `task="binary"` requires exactly two observed target classes and now
raises a `ValueError` before search otherwise. Use `task="classification"` for
automatic binary/multiclass inference, or `task="multiclass"` for multiclass targets.

## Customize AutoML.fit()

### Optimization metric

The optimization metric is specified via the `metric` argument. It can be either a string which refers to a built-in metric, or a user-defined function.

- Built-in metric.

  - 'accuracy': 1 - accuracy as the corresponding metric to minimize. Default metric for 'ts_forecast_classification'.
  - 'log_loss': default metric for multiclass classification.
  - 'r2': 1 - r2_score as the corresponding metric to minimize. Default metric for regression.
  - 'rmse': root mean squared error.
  - 'mse': mean squared error.
  - 'mae': mean absolute error.
  - 'mape': mean absolute percentage error. Default metric for the other time series forecasting tasks.
  - 'roc_auc': minimize 1 - roc_auc_score. Default metric for binary classification.
  - 'roc_auc_ovr': minimize 1 - roc_auc_score with `multi_class="ovr"`.
  - 'roc_auc_ovo': minimize 1 - roc_auc_score with `multi_class="ovo"`.
  - 'roc_auc_weighted': minimize 1 - roc_auc_score with `average="weighted"`.
  - 'roc_auc_ovr_weighted': minimize 1 - roc_auc_score with `multi_class="ovr"` and `average="weighted"`.
  - 'roc_auc_ovo_weighted': minimize 1 - roc_auc_score with `multi_class="ovo"` and `average="weighted"`.
  - 'f1': minimize 1 - f1_score.
  - 'micro_f1': minimize 1 - f1_score with `average="micro"`.
  - 'macro_f1': minimize 1 - f1_score with `average="macro"`.
  - 'ap': minimize 1 - average_precision_score.
  - 'ndcg': minimize 1 - ndcg_score.
  - 'ndcg@k': minimize 1 - ndcg_score@k. k is an integer.
  - 'pr_auc': minimize 1 - precision-recall AUC score. (Spark-specific)
  - 'var': minimize variance. (Spark-specific)

- Built-in HuggingFace metrics (for NLP tasks).

  - 'accuracy': minimize 1 - accuracy.
  - 'bertscore': minimize 1 - BERTScore.
  - 'bleu': minimize 1 - BLEU score.
  - 'bleurt': minimize 1 - BLEURT score.
  - 'cer': minimize character error rate.
  - 'chrf': minimize 1 - ChrF score.
  - 'code_eval': minimize 1 - code evaluation score.
  - 'comet': minimize 1 - COMET score.
  - 'competition_math': minimize 1 - competition math score.
  - 'coval': minimize 1 - CoVal score.
  - 'cuad': minimize 1 - CUAD score.
  - 'f1': minimize 1 - F1 score.
  - 'gleu': minimize 1 - GLEU score.
  - 'google_bleu': minimize 1 - Google BLEU score.
  - 'matthews_correlation': minimize 1 - Matthews correlation coefficient.
  - 'meteor': minimize 1 - METEOR score.
  - 'pearsonr': minimize 1 - Pearson correlation coefficient.
  - 'precision': minimize 1 - precision.
  - 'recall': minimize 1 - recall.
  - 'rouge': minimize 1 - ROUGE-1 score. Same as 'rouge1'.
  - 'rouge1': minimize 1 - ROUGE-1 score.
  - 'rouge2': minimize 1 - ROUGE-2 score.
  - 'sacrebleu': minimize 1 - SacreBLEU score.
  - 'sari': minimize 1 - SARI score.
  - 'seqeval': minimize 1 - SeqEval score.
  - 'spearmanr': minimize 1 - Spearman correlation coefficient.
  - 'ter': minimize translation error rate.
  - 'wer': minimize word error rate.

- User-defined function.
  A customized metric function that requires the following (input) signature, and returns the input config’s value in terms of the metric you want to minimize, and a dictionary of auxiliary information at your choice:

```python
def custom_metric(
    X_val,
    y_val,
    estimator,
    labels,
    X_train,
    y_train,
    weight_val=None,
    weight_train=None,
    config=None,
    groups_val=None,
    groups_train=None,
):
    return metric_to_minimize, metrics_to_log
```

For example,

```python
def custom_metric(
    X_val,
    y_val,
    estimator,
    labels,
    X_train,
    y_train,
    weight_val=None,
    weight_train=None,
    *args,
):
    from sklearn.metrics import log_loss
    import time

    start = time.time()
    y_pred = estimator.predict_proba(X_val)
    pred_time = (time.time() - start) / len(X_val)
    val_loss = log_loss(y_val, y_pred, labels=labels, sample_weight=weight_val)
    y_pred = estimator.predict_proba(X_train)
    train_loss = log_loss(y_train, y_pred, labels=labels, sample_weight=weight_train)
    alpha = 0.5
    return val_loss * (1 + alpha) - alpha * train_loss, {
        "val_loss": val_loss,
        "train_loss": train_loss,
        "pred_time": pred_time,
    }
```

It returns the validation loss penalized by the gap between validation and training loss as the metric to minimize, and three metrics to log: val_loss, train_loss and pred_time. The arguments `config`, `groups_val` and `groups_train` are not used in the function.

You can also inspect what FLAML recognizes as built-in metrics at runtime:

```python
from flaml import AutoML

automl = AutoML()
sklearn_metrics, hf_metrics, spark_metrics = automl.supported_metrics
print(sorted(sklearn_metrics))
print(sorted(hf_metrics))
print(spark_metrics)
```

### Estimator and search space

The estimator list can contain one or more estimator names, each corresponding to a built-in estimator or a custom estimator. Each estimator has a search space for hyperparameter configurations. FLAML supports both classical machine learning models and deep neural networks.

#### Estimator

- Built-in estimator.
  - 'lgbm': LGBMEstimator for task "classification", "regression", "rank", "ts_forecast" and "ts_forecast_classification". Hyperparameters: n_estimators, num_leaves, min_child_samples, learning_rate, log_max_bin (logarithm of (max_bin + 1) with base 2), colsample_bytree, reg_alpha, reg_lambda.
  - 'xgboost': XGBoostSkLearnEstimator for task "classification", "regression", "rank", "ts_forecast" and "ts_forecast_classification". Hyperparameters: n_estimators, max_leaves, min_child_weight, learning_rate, subsample, colsample_bylevel, colsample_bytree, reg_alpha, reg_lambda.
  - 'xgb_limitdepth': XGBoostLimitDepthEstimator for task "classification", "regression", "rank", "ts_forecast" and "ts_forecast_classification". Hyperparameters: n_estimators, max_depth, min_child_weight, learning_rate, subsample, colsample_bylevel, colsample_bytree, reg_alpha, reg_lambda.
  - 'rf': RandomForestEstimator for task "classification", "regression", "ts_forecast" and "ts_forecast_classification". Hyperparameters: n_estimators, max_features, max_leaves, criterion (for classification only). Starting from v1.1.0,
    it uses a fixed random_state by default.
  - 'extra_tree': ExtraTreesEstimator for task "classification", "regression", "ts_forecast" and "ts_forecast_classification". Hyperparameters: n_estimators, max_features, max_leaves, criterion (for classification only). Starting from v1.1.0,
    it uses a fixed random_state by default.
  - 'histgb': HistGradientBoostingEstimator for task "classification", "regression", "ts_forecast" and "ts_forecast_classification". Hyperparameters: n_estimators, max_leaves, min_samples_leaf, learning_rate, log_max_bin (logarithm of (max_bin + 1) with base 2), l2_regularization. It uses a fixed random_state by default.
  - 'sefr': SEFREstimator for task "classification". A linear-time, closed-form classifier ([SEFR](https://arxiv.org/abs/2006.04620)): fitting takes three passes over the data whatever the number of classes, with no iterative optimization, so it is one of the cheapest estimators in the portfolio and likely to return a model under a very small `time_budget`. Hyperparameters: class_weight (misclassification costs applied to the calibrated decision), threshold, threshold_shift, calibration ('sigmoid' is closed form; 'platt' fits the probability scale and a bias per class iteratively, on a row subsample for very large data). It min-max scales features internally; sparse input must be non-negative.
  - 'sefr_boost': SEFRBoostEstimator for task "classification". AdaBoost over SEFR base learners. Hyperparameters: n_estimators, learning_rate, calibration. It uses a fixed random_state by default. It stops adding rounds when the next one would overrun the trial's time budget, and keeps the rounds fitted so far. If the first base learner is no better than chance, it returns that single SEFR model. For both estimators, `n_jobs` caps the BLAS threads of SEFR's matrix products.
  - 'lrl1': LRL1Classifier (sklearn.LogisticRegression with L1 regularization) for task "classification". Hyperparameters: C.
  - 'lrl2': LRL2Classifier (sklearn.LogisticRegression with L2 regularization) for task "classification". Hyperparameters: C.
  - 'catboost': CatBoostEstimator for task "classification" and "regression". Hyperparameters: early_stopping_rounds, learning_rate, n_estimators.
  - 'kneighbor': KNeighborsEstimator for task "classification" and "regression". Hyperparameters: n_neighbors.
  - 'prophet': Prophet for task "ts_forecast". Hyperparameters: changepoint_prior_scale, seasonality_prior_scale, holidays_prior_scale, seasonality_mode.
  - 'arima': ARIMA for task "ts_forecast". Hyperparameters: p, d, q.
  - 'sarimax': SARIMAX for task "ts_forecast". Hyperparameters: p, d, q, P, D, Q, s.
  - 'holt-winters': Holt-Winters (triple exponential smoothing) model for task "ts_forecast". Hyperparameters: seasonal_perdiods, seasonal, use_boxcox, trend, damped_trend.
  - 'transformer': Huggingface transformer models for task "seq-classification", "seq-regression", "multichoice-classification", "token-classification" and "summarization". Hyperparameters: learning_rate, num_train_epochs, per_device_train_batch_size, warmup_ratio, weight_decay, adam_epsilon, seed.
  - 'tft': TemporalFusionTransformerEstimator for task "ts_forecast_panel". Hyperparameters: gradient_clip_val, hidden_size, hidden_continuous_size, attention_head_size, dropout, learning_rate.
  - 'tcn': Temporal Convolutional Network (TCN) estimator for task "ts_forecast" (requires optional deep learning dependencies, e.g., `torch` and `pytorch_lightning`).
  - Spark estimators (for Spark / pandas-on-Spark DataFrames; the exact set depends on your Spark runtime and installed packages):
    - 'lgbm_spark': Spark LightGBM models via [SynapseML](https://microsoft.github.io/SynapseML/docs/features/lightgbm/about/).
    - 'rf_spark': Spark MLlib RandomForestClassifier/Regressor.
    - 'gbt_spark': Spark MLlib GBTClassifier/GBTRegressor.
    - 'lr_spark': Spark MLlib LinearRegression.
    - 'glr_spark': Spark MLlib GeneralizedLinearRegression.
    - 'svc_spark': Spark MLlib LinearSVC (binary classification only).
    - 'nb_spark': Spark MLlib NaiveBayes (classification only).
    - 'aft_spark': Spark MLlib AFTSurvivalRegression.
- Custom estimator. Use custom estimator for:
  - tuning an estimator that is not built-in;
  - customizing search space for a built-in estimator.

#### List all available estimators (recommended)

The exact set of available estimators depends on the `task` and optional dependencies (e.g., Prophet/Orbit/PyTorch).
To list the estimator keys available in your environment:

```python
from flaml.automl.task.factory import task_factory

print("classification:", sorted(task_factory("classification").estimators.keys()))
print("regression:", sorted(task_factory("regression").estimators.keys()))
print("forecast:", sorted(task_factory("forecast").estimators.keys()))
print("rank:", sorted(task_factory("rank").estimators.keys()))
```

For reference, the built-in estimator keys included in the codebase are:

- Tabular / ranking / NLP tasks (GenericTask):
  `['aft_spark', 'catboost', 'enet', 'extra_tree', 'gbt_spark', 'glr_spark', 'histgb', 'kneighbor', 'lassolars', 'lgbm', 'lgbm_spark', 'lr_spark', 'lrl1', 'lrl2', 'nb_spark', 'rf', 'rf_spark', 'sgd', 'svc', 'svc_spark', 'transformer', 'transformer_ms', 'xgb_limitdepth', 'xgboost']`
- Time series tasks (TimeSeriesTask):
  `['arima', 'avg', 'catboost', 'extra_tree', 'holt-winters', 'lassolars', 'lgbm', 'naive', 'prophet', 'rf', 'sarimax', 'savg', 'snaive', 'tcn', 'tft', 'xgb_limitdepth', 'xgboost', 'orbit']`

Some of the time series estimators (e.g., `prophet`, `orbit`, `tcn`, `tft`) are only available when the corresponding
optional dependencies are installed.

#### Guidelines on tuning a custom estimator

To tune a custom estimator that is not built-in, you need to:

1. Build a custom estimator by inheritting [`flaml.automl.model.BaseEstimator`](/docs/reference/automl/model#baseestimator-objects) or a derived class.
   For example, if you have a estimator class with scikit-learn style `fit()` and `predict()` functions, you only need to set `self.estimator_class` to be that class in your constructor.

```python
from flaml.automl.model import SKLearnEstimator

# SKLearnEstimator is derived from BaseEstimator
import rgf


class MyRegularizedGreedyForest(SKLearnEstimator):
    def __init__(self, task="binary", **config):
        super().__init__(task, **config)

        if isinstance(task, str):
            from flaml.automl.task.factory import task_factory

            task = task_factory(task)

        if task.is_classification():
            from rgf.sklearn import RGFClassifier

            self.estimator_class = RGFClassifier
        else:
            from rgf.sklearn import RGFRegressor

            self.estimator_class = RGFRegressor

    @classmethod
    def search_space(cls, data_size, task):
        space = {
            "max_leaf": {
                "domain": tune.lograndint(lower=4, upper=data_size[0]),
                "init_value": 4,
            },
            "n_iter": {
                "domain": tune.lograndint(lower=1, upper=data_size[0]),
                "init_value": 1,
            },
            "n_tree_search": {
                "domain": tune.lograndint(lower=1, upper=32768),
                "init_value": 1,
            },
            "opt_interval": {
                "domain": tune.lograndint(lower=1, upper=10000),
                "init_value": 100,
            },
            "learning_rate": {"domain": tune.loguniform(lower=0.01, upper=20.0)},
            "min_samples_leaf": {
                "domain": tune.lograndint(lower=1, upper=20),
                "init_value": 20,
            },
        }
        return space
```

In the constructor, we set `self.estimator_class` as `RGFClassifier` or `RGFRegressor` according to the task type. If the estimator you want to tune does not have a scikit-learn style `fit()` and `predict()` API, you can override the `fit()` and `predict()` function of `flaml.automl.model.BaseEstimator`, like [XGBoostEstimator](/docs/reference/automl/model#xgboostestimator-objects). Importantly, we also add the `task="binary"` parameter in the signature of `__init__` so that it doesn't get grouped together with the `**config` kwargs that determines the parameters with which the underlying estimator (`self.estimator_class`) is constructed. If your estimator doesn't use one of the parameters that it is passed, for example some regressors in `scikit-learn` don't use the `n_jobs` parameter, it is enough to add `n_jobs=None` to the signature so that it is ignored by the `**config` dict.

2. Give the custom estimator a name and add it in AutoML. E.g.,

```python
from flaml import AutoML

automl = AutoML()
automl.add_learner("rgf", MyRegularizedGreedyForest)
```

This registers the `MyRegularizedGreedyForest` class in AutoML, with the name "rgf".

3. Tune the newly added custom estimator in either of the following two ways depending on your needs:

- tune rgf alone: `automl.fit(..., estimator_list=["rgf"])`; or
- mix it with other built-in learners: `automl.fit(..., estimator_list=["rgf", "lgbm", "xgboost", "rf"])`.

#### Search space

Each estimator class, built-in or not, must have a `search_space` function. In the `search_space` function, we return a dictionary about the hyperparameters, the keys of which are the names of the hyperparameters to tune, and each value is a set of detailed search configurations about the corresponding hyperparameters represented in a dictionary. A search configuration dictionary includes the following fields:

- `domain`, which specifies the possible values of the hyperparameter and their distribution. Please refer to [more details about the search space domain](Tune-User-Defined-Function#more-details-about-the-search-space-domain).
- `init_value` (optional), which specifies the initial value of the hyperparameter.
- `low_cost_init_value`(optional), which specifies the value of the hyperparameter that is associated with low computation cost. See [cost related hyperparameters](Tune-User-Defined-Function#cost-related-hyperparameters) or [FAQ](/docs/FAQ#about-low_cost_partial_config-in-tune) for more details.

In the example above, we tune four hyperparameters, three integers and one float. They all follow a log-uniform distribution. "max_leaf" and "n_iter" have "low_cost_init_value" specified as their values heavily influence the training cost.

To customize the search space for a built-in estimator, use a similar approach to define a class that inherits the existing estimator. For example,

```python
from flaml.automl.model import XGBoostEstimator


def logregobj(preds, dtrain):
    labels = dtrain.get_label()
    preds = 1.0 / (1.0 + np.exp(-preds))  # transform raw leaf weight
    grad = preds - labels
    hess = preds * (1.0 - preds)
    return grad, hess


class MyXGB1(XGBoostEstimator):
    """XGBoostEstimator with logregobj as the objective function"""

    def __init__(self, **config):
        super().__init__(objective=logregobj, **config)
```

We override the constructor and set the training objective as a custom function `logregobj`. The hyperparameters and their search range do not change. For another example,

```python
class XGBoost2D(XGBoostSklearnEstimator):
    @classmethod
    def search_space(cls, data_size, task):
        upper = min(32768, int(data_size))
        return {
            "n_estimators": {
                "domain": tune.lograndint(lower=4, upper=upper),
                "low_cost_init_value": 4,
            },
            "max_leaves": {
                "domain": tune.lograndint(lower=4, upper=upper),
                "low_cost_init_value": 4,
            },
        }
```

We override the `search_space` function to tune two hyperparameters only, "n_estimators" and "max_leaves". They are both random integers in the log space, ranging from 4 to data-dependent upper bound. The lower bound for each corresponds to low training cost, hence the "low_cost_init_value" for each is set to 4.

##### A shortcut to override the search space

One can use the `custom_hp` argument in [`AutoML.fit()`](/docs/reference/automl/automl#fit) to override the search space for an existing estimator quickly. For example, if you would like to temporarily change the search range of "n_estimators" of xgboost, disable searching "max_leaves" in random forest, and add "subsample" in the search space of lightgbm, you can set:

```python
custom_hp = {
    "xgboost": {
        "n_estimators": {
            "domain": tune.lograndint(lower=new_lower, upper=new_upper),
            "low_cost_init_value": new_lower,
        },
    },
    "rf": {
        "max_leaves": {
            "domain": None,  # disable search
        },
    },
    "lgbm": {
        "subsample": {
            "domain": tune.uniform(lower=0.1, upper=1.0),
            "init_value": 1.0,
        },
        "subsample_freq": {
            "domain": 1,  # subsample_freq must > 0 to enable subsample
        },
    },
}
```

You can also use `custom_hp` to pass fixed constructor arguments to an estimator. For example, to optimize a
LightGBM quantile regression model for the 0.75 quantile, use the regression task, restrict the estimator list to
`lgbm`, set LightGBM's `objective` and `alpha`, and provide a custom metric that FLAML can minimize:

```python
from flaml import AutoML
from sklearn.metrics import mean_pinball_loss

alpha = 0.75


def quantile_loss(
    X_val,
    y_val,
    estimator,
    labels,
    X_train,
    y_train,
    weight_val=None,
    weight_train=None,
    *args,
    **kwargs,
):
    pred = estimator.predict(X_val)
    loss = mean_pinball_loss(y_val, pred, alpha=alpha, sample_weight=weight_val)
    return loss, {"quantile_loss": loss}


automl = AutoML()
automl.fit(
    X_train=X_train,
    y_train=y_train,
    task="regression",
    metric=quantile_loss,
    estimator_list=["lgbm"],
    time_budget=30,
    custom_hp={
        "lgbm": {
            "objective": {"domain": "quantile"},
            "alpha": {"domain": alpha},
        }
    },
)
```

### Constraint

There are several types of constraints you can impose.

1. Constraints on the AutoML process.

- `time_budget`: constrains the wall-clock time (seconds) used by the AutoML process. We provide some tips on [how to set time budget](#how-to-set-time-budget).

- `max_iter`: constrains the maximal number of models to try in the AutoML process.

2. Constraints on the constructor arguments of the estimators.

Some constraints on the estimator can be implemented via the custom learner. For example,

```python
class MonotonicXGBoostEstimator(XGBoostSklearnEstimator):
    @classmethod
    def search_space(**args):
        space = super().search_space(**args)
        space.update({"monotone_constraints": {"domain": "(1, -1)"}})
        return space
```

It adds a monotonicity constraint to XGBoost. This approach can be used to set any constraint that is an argument in the underlying estimator's constructor.
A shortcut to do this is to use the [`custom_hp`](#a-shortcut-to-override-the-search-space) argument:

```python
custom_hp = {
    "xgboost": {
        "monotone_constraints": {"domain": "(1, -1)"}  # fix the domain as a constant
    }
}
```

3. Constraints on the models tried in AutoML.

Users can set constraints such as the maximal number of models to try, limit on training time and prediction time per model.

- `train_time_limit`: training time in seconds.
- `pred_time_limit`: prediction time per instance in seconds.

For example,

```python
automl.fit(X_train, y_train, max_iter=100, train_time_limit=1, pred_time_limit=1e-3)
```

4. Constraints on the metrics of the ML model tried in AutoML.

When users provide a [custom metric function](#optimization-metric), which returns a primary optimization metric and a dictionary of additional metrics (typically also about the model) to log, users can also specify constraints on one or more of the metrics in the dictionary of additional metrics.

Users need to provide a list of such constraints in the following format:
Each element in this list is a 3-tuple, which shall be expressed
in the following format: the first element of the 3-tuple is the name of the
metric, the second element is the inequality sign chosen from ">=" and "\<=",
and the third element is the constraint value. E.g., `('val_loss', '<=', 0.1)`.
The final model is chosen among the trials that satisfy all the constraints, or among all the trials (with a warning) if none does.
A trial with a missing or NaN value for a constrained metric doesn't satisfy the constraint.
The constraints are checked only on the search trials:

- The model retrained on the full data (`retrain_full=True`, the default) and the stacked model (`ensemble=True`) aren't checked against them.
- With `train_best=True`, `retrain_from_log` prefers configurations that satisfied the metric constraints during the original search, then the lowest validation loss. If none did, it uses the lowest loss. Logs created before feasibility was recorded retain their original loss-only ordering. Explicit `record_id` and `train_best=False` selection are unchanged.
- With `max_iter` < 2, no search is run, so the constraints aren't checked.

A constrained metric must be reported for every trial: a trial without it, or with a NaN value, doesn't satisfy the constraint.
If only some trials report the metric, add `"skip"` as a fourth element, e.g., `("gpu_memory", "<=", 8, "skip")` when only some learners use a GPU. The constraint is then not checked for trials without a value.
Check the name of the metric carefully in this case: a constraint on a metric that no trial reports is never checked.

For example, `train_loss` is only reported with `log_training_metric=True` (or by a custom metric function):

```python
metric_constraints = [("train_loss", "<=", 0.1), ("val_loss", "<=", 0.1)]
automl.fit(
    X_train,
    y_train,
    max_iter=100,
    train_time_limit=1,
    log_training_metric=True,
    metric_constraints=metric_constraints,
)
```

### Ensemble

By default, `AutoML.fit()` returns the best individual model found during the search. For tabular classification and regression, you can also combine several models.

| Argument passed to `fit()` | How FLAML predicts                                                                                                                     |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `ensemble=False` (default) | Use the individual trial with the best validation result.                                                                              |
| `ensemble=True`            | Fit a stacker that learns how to use the predictions of eligible learners.                                                             |
| `ensemble="caruana"`       | Learn weights from validation predictions and average the selected models. Multiple configurations of the same learner can contribute. |

`False` and `True` are Python booleans. Write them without quotes. Caruana is a named method. Write its name as the lowercase Python string `"caruana"` or `'caruana'`. Both quote styles represent the same value. The equivalent dictionary form, `ensemble={"method": "caruana"}`, lets you add voting options such as `max_candidates` or `iterations`. A dictionary with stacking options such as `final_estimator` uses the existing stacking interface.

Each `fit()` produces one predictor. To compare stacking and voting, create two `AutoML` instances and fit them on the same training rows using the same metric and search budget. Set `ensemble=True` on one and `ensemble="caruana"` on the other. Each fit runs its own search. Compare predictions from the two fitted objects on the same held-out rows. If you use those scores to pick an ensemble, reserve a separate test set to estimate the selected ensemble's performance.

#### Choosing an ensemble

**Try Caruana first when you need good probability estimates for a multiclass task, your training budget is tight, or you want several configurations of the same learner to contribute.** Caruana reuses the validation predictions from the search. It can give some weight to a model that does well on one set of records and more weight to another model that does well elsewhere. In the independent benchmark below, the faster selection step left time to try more configurations, and the vote often achieved lower multiclass log loss than either stack. If the models make similar errors, or one configuration is already much better on your data, the average may offer little benefit.

**Compare with native stacking when you have several eligible learner families and can afford its extra fits.** A stack trains a final model that learns how to use the base learners' outputs. If the original features pass through to that final model, it can also use information directly from those features. Native stacking is a useful candidate for binary classification, regression, and cases where you have a fixed number of trials and can spend more time on the ensemble. When the classification stack's logistic regression reaches its iteration limit, try the [standardized logistic pipeline](#standardizing-the-inputs-of-a-classification-stack). Judge it by held-out predictive quality and training cost. In the benchmark, the pipeline eliminated convergence warnings, and held-out results varied by dataset.

**Use the single search winner when serving latency or model size matters, or when the ensembles fall short of the improvement your application needs.** Evaluate these choices on the same held-out rows using the metric you care about. If you have a training deadline, measure the whole `fit()`, including ensemble selection and final training. If predictions need to be fast, measure them on representative requests. Use a separate test set after deciding which predictor to deploy.

| Situation                                                                | What to try                                                                                                                                                    |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Multiclass probability estimates with limited training time              | Compare `ensemble="caruana"` and the single model first. Include the native stack if training time permits.                                                    |
| Several eligible learner families and time for extra fits                | Compare `ensemble=True` and Caruana. For binary ranking use a metric such as ROC AUC. For regression use an error metric in your target's units, such as RMSE. |
| Logistic meta-estimator raises a convergence warning                     | Supply `StandardScaler()` and `LogisticRegression(max_iter=2000)` as a pipeline in the stacking dictionary, then compare the scores.                           |
| Serving latency, deployment size, or reproducible gains are the priority | Keep `ensemble=False` unless an ensemble meets your application's quality and resource targets.                                                                |

#### Stacking

Set `ensemble=True` or pass a dictionary of stacking options. With at least two eligible learners, FLAML selects a tuned configuration from each learner it includes. It then fits a **final estimator**, a second model that learns how to use their predictions.

During training, scikit-learn generates the inputs for the final estimator using cross-validation. Each base learner predicts a fold using a copy trained on the other folds. For classification, base learners with `predict_proba` supply class probabilities. The final estimator learns from those predictions and the known outcomes. When you call `predict_proba` on new rows, the fitted base learners provide the inputs for the fitted final estimator.

- `final_estimator` lets you choose the model that combines the predictions. Set the parameters when you construct the estimator. FLAML does not tune it.
- `passthrough` controls whether the final estimator also uses the original features after FLAML prepares them. It defaults to `True`. If fitting with those columns raises a `ValueError`, FLAML retries with only the base learners' outputs. For example, a categorical feature can cause the first fit to fail.
- `n_jobs` controls parallelism in the stacker.

If you omit `final_estimator`, FLAML passes the individual estimator retained after the search to scikit-learn. In a local sequential holdout fit with an internal validation split and `retrain_full=True`, FLAML can defer fitting the individual winner and pass `None` instead. In that case, scikit-learn supplies its default final estimator, `LogisticRegression` for classification or `RidgeCV` for regression. With `retrain_full=False` in the same setup, FLAML can pass the retained winner. To see the actual final estimator on a fitted stack, inspect `automl.model.final_estimator_`. To choose one directly, pass it in the dictionary.

##### Standardizing the inputs of a classification stack

Use the existing `ensemble['final_estimator']` option to standardize a classification stack. Pass a scikit-learn pipeline with a scaler and a classifier. The first step below, `StandardScaler`, learns the mean and standard deviation of each input column from the rows used to fit the final estimator. It subtracts the mean and divides by the standard deviation for columns with nonzero variance. The same fitted transformation is applied to new rows. The second step, logistic regression, learns to predict class probabilities from those transformed inputs.

For example, the final estimator might see candidate probabilities between 0 and 1 and an annual spending column in thousands of dollars when `passthrough=True`. Bringing them onto comparable numerical scales can help the logistic regression solver fit its coefficients. It also changes how the penalty on large coefficients applies in the original units. The scaler is part of the final estimator, so the base learners still train on the inputs FLAML normally gives them. With `passthrough=False`, the scaler sees only the base learners' outputs.

The example compares two explicit final estimators on the same held-out rows. The second fit changes two settings. It adds the scaler and gives the logistic regression solver up to 2,000 iterations to converge. The bare `LogisticRegression()` uses the scikit-learn default limit of 100. A solver iteration is an update while fitting the final estimator. It is separate from an AutoML search trial, which evaluates a candidate model configuration.

```python
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flaml import AutoML

X, y = load_wine(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
for name, final_estimator in (
    ("Logistic regression", LogisticRegression()),
    (
        "Standardized logistic regression",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    ),
):
    automl = AutoML()
    automl.fit(
        X_train,
        y_train,
        task="classification",
        metric="log_loss",
        estimator_list=["rf", "extra_tree", "lgbm"],
        learner_selector="roundrobin",
        eval_method="holdout",
        retrain_full=True,
        max_iter=15,
        n_jobs=1,
        seed=42,
        ensemble={"final_estimator": final_estimator, "passthrough": True, "n_jobs": 1},
    )
    probabilities = automl.predict_proba(X_test)
    print(name, log_loss(y_test, probabilities, labels=automl.classes_))
    print("Final estimator", automl.model.final_estimator_)
    print("Uses original features", automl.model.passthrough)
```

A convergence warning means the solver did not reach its stopping criterion. Use the same held-out rows and metric to compare the resulting probabilities, even when both fits finish without warnings.

The final estimator can also be another type of classifier. This example uses a CatBoost classifier with explicit parameters.

```python
from catboost import CatBoostClassifier

automl.fit(
    X_train,
    y_train,
    task="classification",
    ensemble={
        "final_estimator": CatBoostClassifier(
            iterations=100, depth=6, learning_rate=0.1
        ),
        "passthrough": True,
    },
)
```

#### Caruana weighted voting

Use `ensemble="caruana"` to combine models whose predictions are useful on different examples. Suppose two LightGBM configurations estimate whether a subscriber will cancel. One gives 40% to someone who cancels and 20% to someone who stays. The other gives 90% and 60%, respectively. With a 50% decision threshold, each model gets one of the two decisions wrong, on a different row. Their equal-weight average gives 65% and 40%, enough to get both decisions right in this example. FLAML uses validation data to decide which candidates to include and what weight each receives.

For classification, the fitted vote averages the class probabilities and predicts the class with the highest combined probability. For regression, it averages the numerical predictions.

```python
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from flaml import AutoML

X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
automl = AutoML()
automl.fit(
    X_train,
    y_train,
    task="classification",
    metric="log_loss",
    estimator_list=["rf", "extra_tree", "lgbm"],
    max_iter=15,
    ensemble="caruana",
    eval_method="cv",
    n_splits=3,
    n_jobs=1,
    seed=42,
)

print("Best individual validation loss", automl.best_loss)
print("Vote validation loss", automl.model.validation_loss_)
for name, weight in zip(automl.model.named_estimators_, automl.model.weights):
    print(name, weight)
probabilities = automl.predict_proba(X_test)
print("Test log loss", log_loss(y_test, probabilities, labels=automl.classes_))
```

For regression, use `task="regression"` with a metric such as `"rmse"` and call `automl.predict(X_test)`. To adjust the two limits, pass `ensemble={"method": "caruana", "max_candidates": 20, "iterations": 10}`. Both values must be positive integers.

FLAML uses [ensemble selection with replacement](https://doi.org/10.1145/1015330.1015432) with an initial group of high-scoring trials.

1. During search, keep validation predictions for up to `max_candidates` valid trials (default 50), ranked by validation loss. Each prediction comes from a model trained with that row held out. With cross-validation, FLAML scores each fold separately and averages the fold losses.
1. Start with up to five candidates within 5% of the best individual score. The initial group uses at most half the selection steps, rounded down, with a minimum of one.
1. At each step, try adding each candidate and keep the addition that gives the best combined score. A candidate can be picked repeatedly. The initial group counts toward `iterations` (default 15), capped at `max_iter`. These steps reuse stored predictions and cost no additional search trials.
1. Keep the earliest group with the best combined score. If a candidate appears three times in a group of ten, it receives a weight of 0.3. FLAML refits each distinct selected configuration once on the training data. A separately supplied validation set stays outside these fits.

For probability metrics, Caruana matches each column to its class label before ranking trials. For example, if one classifier lists the classes as `[1, 0]` and another uses `[0, 1]`, the probability of class 1 comes from different columns. Caruana puts both in the same order, converts them to double precision and normalizes each row to sum to one. It uses this convention during search, selection and prediction. This matters for log loss because the penalty for a confident mistake depends on how close to zero the scoring library allows a probability to be. A separate single-model search using the learner's original precision can report a different loss for the same trial.

`automl.best_estimator`, `best_config` and `best_loss` describe the individual search winner. The fitted vote supplies predictions, even if its validation loss exceeds the winner's. A vote can also contain a single model. Classification requires `predict_proba` for voting. If a search finds an individual winner but no valid candidates for voting, FLAML logs a warning and returns the winner. Use a separate test set to estimate performance on new data.

**Resources.** A larger candidate limit keeps more predictions in memory. For classification, storage grows with the number of validation rows, candidates and classes. The search time budget excludes final selection and refitting. Each selected member adds prediction work at inference time.

**Supported settings.** Use local sequential trials, `retrain_full=True`, a built-in split strategy and the default fold aggregation. Voting uses the full training partition for each trial, disables automatic rare-class augmentation and keeps internal training and validation rows disjoint. As with stacking, automatic feature engineering is disabled. Pass a common `sample_weight` for all learners. Custom metrics, metric constraints, `pred_time_limit`, resampling with `resampler`, Ray and Spark are unsupported.

**Choosing a metric and a split**

- Classification supports `accuracy`, `micro_f1`, `macro_f1` and `log_loss`. Binary tasks also support `f1`, `ap`, `roc_auc` and `roc_auc_weighted`. For multiclass AUC, use `roc_auc_ovr`, `roc_auc_ovo` or their weighted variants.
- Regression supports `r2`, `mse`, `rmse`, `mae` and `mape`. R² needs at least two validation rows in each fold or holdout. For smaller validation sets, reduce the number of folds or choose an error metric such as `rmse`.

Caruana checks the following conditions before starting the search or opening the training log. If a check fails, `fit()` raises a `ValueError` explaining what to change.

For classification, the training dataset must contain at least two classes. An internal uniform or stratified holdout needs at least two rows per class so that each class can appear on both sides without duplicating an observation. You can also supply separate validation data through `X_val` and `y_val`.

ROC AUC and average precision (`ap`) require all classes in both the training and validation portions of every split. When scoring with sample weights, each class needs at least one validation row with positive weight. For stratified cross-validation, each class needs at least `n_splits` rows. For example, five folds need at least five rows per class. For time-based and grouped splits, even 20 positive examples can all fall in one month or one group. Check the actual distribution across folds. Keep time and group boundaries intact when changing the split.

If you want to measure probability quality, `log_loss` can score a validation fold that lacks a class. The learner still needs suitable training data. For example, if there is only one positive example, the fold that holds it out leaves only negatives for training. Random Forest (`rf`) can fit that fold. Logistic regression (`lrl1` or `lrl2`), `sgd` and `svc` require at least two training classes per fold. Check this requirement for custom learners as well.

For multiclass ROC AUC with per-row scoring weights, use a one-vs-rest metric such as `roc_auc_ovr`. The one-vs-one metrics `roc_auc_ovo` and `roc_auc_ovo_weighted` cannot score per-row weights. The word “weighted” in `roc_auc_ovo_weighted` refers to how class pairs contribute to the average.

Acceleration is automatic for eligible unweighted `roc_auc`, `log_loss`, and `rmse` inputs. FLAML evaluates promising additions with the same metric used by the search, keeping the same selection rule and tie order. The ordinary scorer handles weighted validation, other supported metrics, and inputs outside the accelerated calculations' assumptions. The log-loss acceleration requires scikit-learn 1.7 or later.

#### Benchmark evidence

A separate FLAML 3.1.0 study tested accelerated Caruana, native stacking, stacking with standardized logistic regression and other controls on 50 public datasets that had been screened against 149 previously used tasks. The 50 tasks include 24 multiclass problems, 14 binary problems and 12 regression problems. Sources include OpenML, UCI, Rdatasets and other public sources. Examples include Fashion-MNIST garment classification, Portuguese hotel cancellations and Taipei property prices. The study used two test folds and three search seeds per dataset. All methods shared a controlled search over Random Forest, Extra Trees and LightGBM. [Dataset register](https://github.com/lucazav/flaml-ensemble-testing/blob/f040e0c/results/prospective/SOURCES.md) · [Study protocol](https://github.com/lucazav/flaml-ensemble-testing/blob/f040e0c/benchmarks/prospective/PROTOCOL.md)

| Accelerated Caruana compared with              | 15 trials, wins / ties / losses | Matched total training time, wins / ties / losses |
| ---------------------------------------------- | ------------------------------- | ------------------------------------------------- |
| Best individual model                          | 31 / 16 / 3                     | 35 / 13 / 2                                       |
| Native stacking                                | 18 / 11 / 21                    | 24 / 9 / 17                                       |
| Standardized stacking, 38 classification tasks | 16 / 9 / 13                     | 20 / 6 / 12                                       |

Each dataset contributes one result after averaging the six test scores. A win requires an AUC increase greater than 0.001 or a reduction in log loss or RMSE greater than 1%. A loss uses the opposite threshold. Smaller changes count as practical ties. These Caruana comparisons are descriptive. The study matched measured training stages over all six fits of each dataset. An individual fit can take substantially longer than its paired comparison. [Complete results and timing checks](https://github.com/lucazav/flaml-ensemble-testing/blob/f040e0c/results/prospective/REPORT.md)

At matched time on the 24 multiclass tasks, mean log loss was **0.80976** for accelerated Caruana, **0.85629** for native stacking and **0.84027** for standardized stacking. Lower is better. The vote won 13 times against each stack, with five ties and six losses in each comparison. On the 14 binary tasks, the vote had seven wins against each stack, with seven losses against native stacking and one tie and six losses against standardized stacking. On the 12 regression tasks, the vote won four, tied four and lost four against native stacking. The classification stack with a scaler and a limit of 2,000 iterations produced no convergence warnings, compared with 83 of 228 classification fits for the native stack. It won 13, tied ten and lost 15 against the native stack at matched training time. Scaling and the iteration limit changed together.

With 15 trials, both versions of Caruana selected the same weights and candidate sequences in all 300 benchmark cases. The accelerated research implementation reduced total fit time from 94.45 to 72.80 seconds on the study machine. With matched time across the same panel, the accelerated vote averaged 32.59 trials per fit, compared with 23.62 for original Caruana and 15 for native stacking. The panel covers 201 to 9,275 rows per dataset. Check the trade-offs on your own data, especially for large datasets and when groups or dates determine how to split records. [Full tables, including training cost](https://github.com/lucazav/flaml-ensemble-testing/blob/f040e0c/results/prospective/TABLES.md)

### Resampling strategy

By default, flaml decides the resampling automatically according to the data size and the time budget. If you would like to enforce a certain resampling strategy, you can set `eval_method` to be "holdout" or "cv" for holdout or cross-validation.

For holdout, you can also set:

- `split_ratio`: the fraction for validation data, 0.1 by default.
- `X_val`, `y_val`: a separate validation dataset. When they are passed, the validation metrics will be computed against this given validation dataset. If they are not passed, then a validation dataset will be split from the training data and held out from training during the model search. After the model search, flaml will retrain the model with best configuration on the full training data.
  You can set`retrain_full` to be `False` to skip the final retraining or "budget" to ask flaml to do its best to retrain within the time budget. When `retrain_full` is set to `True`, the user-provided validation data is not used in the final retraining of the model.

For cross validation, you can also set `n_splits` of the number of folds. By default it is 5.

#### Data split method

flaml relies on the provided task type to infer the default splitting strategy:

- stratified split for classification;
- uniform split for regression;
- time-based split for time series forecasting;
- group-based split for learning to rank.

The data split method for classification can be changed into uniform split by setting `split_type="uniform"`. The data are shuffled when `split_type in ("uniform", "stratified")`.

For both classification and regression tasks more advanced split configurations are possible:

- time-based split can be enforced if the data are sorted by timestamps, by setting `split_type="time"`,
- group-based splits can be set by using `split_type="group"` while providing the group identifier for each sample through the `groups` argument. This is also shown in an [example notebook](https://github.com/microsoft/FLAML/blob/main/notebook/basics/understanding_cross_validation.ipynb).

More in general, `split_type` can also be set as a custom splitter object, when `eval_method="cv"`. It needs to be an instance of a derived class of scikit-learn
[KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html#sklearn.model_selection.KFold)
and have `split` and `get_n_splits` methods with the same signatures. To disable shuffling, the splitter instance must contain the attribute `shuffle=False`.

### Parallel tuning

When you have parallel resources, you can either spend them in training and keep the model search sequential, or perform parallel search. Following scikit-learn, the parameter `n_jobs` specifies how many CPU cores to use for each training job. The number of parallel trials is specified via the parameter `n_concurrent_trials`. By default, `n_jobs=-1, n_concurrent_trials=1`. That is, all the CPU cores (in a single compute node) are used for training a single model and the search is sequential. When you have more resources than what each single training job needs, you can consider increasing `n_concurrent_trials`.

FLAML now support two backends for parallel tuning, i.e., `Ray` and `Spark`. You can use either of them, but not both for one tuning job.

#### Parallel tuning with Ray

To do parallel tuning with Ray, install the `ray` and `blendsearch` options:

```bash
pip install flaml[ray,blendsearch]
```

`ray` is used to manage the resources. For example,

```python
ray.init(num_cpus=16)
```

allocates 16 CPU cores. Then, when you run:

```python
automl.fit(X_train, y_train, n_jobs=4, n_concurrent_trials=4)
```

flaml will perform 4 trials in parallel, each consuming 4 CPU cores. The parallel tuning uses the [BlendSearch](Tune-User-Defined-Function##blendsearch-economical-hyperparameter-optimization-with-blended-search-strategy) algorithm.

#### Parallel tuning with Spark

To do parallel tuning with Spark, install the `spark` and `blendsearch` options:

> *Spark support is added in v1.1.0*

```bash
pip install flaml[spark,blendsearch]>=1.1.0
```

For more details about installing Spark, please refer to [Installation](/docs/Installation#distributed-tuning).

An example of using Spark for parallel tuning is:

```python
automl.fit(X_train, y_train, n_concurrent_trials=4, use_spark=True)
```

Details about parallel tuning with Spark could be found [here](/docs/Examples/Integrate%20-%20Spark#parallel-spark-jobs). For Spark clusters, by default, we will launch one trial per executor. However, sometimes we want to launch more trials than the number of executors (e.g., local mode). In this case, we can set the environment variable `FLAML_MAX_CONCURRENT` to override the detected `num_executors`. The final number of concurrent trials will be the minimum of `n_concurrent_trials` and `num_executors`. Also, GPU training is not supported yet when use_spark is True.

#### **Guidelines on parallel vs sequential tuning**

**(1) Considerations on wall-clock time.**

One common motivation for parallel tuning is to save wall-clock time. When sequential tuning and parallel tuning achieve a similar wall-clock time, sequential tuning should be preferred. This is a rule of thumb when the HPO algorithm is sequential by nature (e.g., Bayesian Optimization and FLAML's HPO algorithms CFO and BS). Sequential tuning allows the HPO algorithms to take advantage of the historical trial results. Then the question is **How to estimate the wall-clock-time needed by parallel tuning and sequential tuning**?

You can use the following way to roughly estimate the wall-clock time in parallel tuning and sequential tuning: To finish $N$ trials of hyperparameter tuning, i.e., run $N$ hyperparameter configurations, the total wall-clock time needed is $N/k\*(SingleTrialTime + Overhead)$, in which $SingleTrialTime$ is the trial time to evaluate a particular hyperparameter configuration, $k$ is the scale of parallelism, e.g., the number of parallel CPU/GPU cores, and $Overhead$ is the computation overhead.

In sequential tuning, $k=1$, and in parallel tuning $k>1$. This may suggest that parallel tuning has a shorter wall-clock time. But it is not always the case considering the other two factors $SingleTrialTime$, and $Overhead$:

- The $Overhead$ in sequential tuning is typically negligible; while in parallel tuning, it is relatively large.

- You can also try to reduce the $SingleTrialTime$ to reduce the wall-clock time in sequential tuning: For example, by increasing the resource consumed by a single trial (distributed or multi-thread training), you can reduce $SingleTrialTime$. One concrete example is to use the `n_jobs` parameter that sets the number of threads the fitting process can use in many scikit-learn style algorithms.

**(2) Considerations on randomness.**

Potential reasons that cause randomness:

1. Parallel tuning: In the case of parallel tuning, the order of trials' finishing time is no longer deterministic. This non-deterministic order, combined with sequential HPO algorithms, leads to a non-deterministic hyperparameter tuning trajectory.

1. Distributed or multi-thread training: Distributed/multi-thread training may introduce randomness in model training, i.e., the trained model with the same hyperparameter may be different because of such randomness. This model-level randomness may be undesirable in some cases.

### Warm start

We can warm start the AutoML by providing starting points of hyperparameter configurstions for each estimator. For example, if you have run AutoML for one hour, after checking the results, you would like to run it for another two hours, then you can use the best configurations found for each estimator as the starting points for the new run.

```python
automl1 = AutoML()
automl1.fit(X_train, y_train, time_budget=3600)
automl2 = AutoML()
automl2.fit(
    X_train,
    y_train,
    time_budget=7200,
    starting_points=automl1.best_config_per_estimator,
)
```

`starting_points` is a dictionary or a str to specify the starting hyperparameter config. (1) When it is a dictionary, the keys are the estimator names. If you do not need to specify starting points for an estimator, exclude its name from the dictionary. The value for each key can be either a dictionary of a list of dictionaries, corresponding to one hyperparameter configuration, or multiple hyperparameter configurations, respectively. (2) When it is a str: if "data", use data-dependent defaults; if "data:path", use data-dependent defaults which are stored at path; if "static", use data-independent defaults. Please find more details about data-dependent defaults in [zero shot AutoML](Zero-Shot-AutoML#combine-zero-shot-automl-and-hyperparameter-tuning).

**Note on sample size preservation**: When using `best_config_per_estimator` as starting points, the configurations now preserve `FLAML_sample_size` (if subsampling was used during the search). This ensures that the warm-started run continues optimization with the same sample sizes that produced the best results in the previous run, leading to more effective warm-starting.

### Log the trials

The trials are logged in a file if a `log_file_name` is passed.
Each trial is logged as a json record in one line. The best trial's id is logged in the last line. For example,

```
{"record_id": 0, "iter_per_learner": 1, "logged_metric": null, "trial_time": 0.12717914581298828, "wall_clock_time": 0.1728971004486084, "validation_loss": 0.07333333333333332, "config": {"n_estimators": 4, "num_leaves": 4, "min_child_samples": 20, "learning_rate": 0.09999999999999995, "log_max_bin": 8, "colsample_bytree": 1.0, "reg_alpha": 0.0009765625, "reg_lambda": 1.0}, "learner": "lgbm", "sample_size": 150}
{"record_id": 1, "iter_per_learner": 3, "logged_metric": null, "trial_time": 0.07027268409729004, "wall_clock_time": 0.3756711483001709, "validation_loss": 0.05333333333333332, "config": {"n_estimators": 4, "num_leaves": 4, "min_child_samples": 12, "learning_rate": 0.2677050123105203, "log_max_bin": 7, "colsample_bytree": 1.0, "reg_alpha": 0.001348364934537134, "reg_lambda": 1.4442580148221913}, "learner": "lgbm", "sample_size": 150}
{"curr_best_record_id": 1}
```

1. `iter_per_learner` means how many models have been tried for each learner. The reason you see records like `iter_per_learner=3` for `record_id=1` is that flaml only logs better configs than the previous iters by default, i.e., `log_type='better'`. If you use `log_type='all'` instead, all the trials will be logged.
1. `trial_time` means the time taken to train and evaluate one config in that trial. `total_search_time` is the total time spent from the beginning of `fit()`.
1. flaml will adjust the `n_estimators` for lightgbm etc. according to the remaining budget and check the time budget constraint and stop in several places. Most of the time that makes `fit()` stops before the given budget. Occasionally it may run over the time budget slightly. But the log file always contains the best config info and you can recover the best model until any time point using `retrain_from_log()`.

We can also use mlflow for logging:

```python
mlflow.set_experiment("flaml")
with mlflow.start_run():
    automl.fit(X_train=X_train, y_train=y_train, **settings)
```

To disable mlflow logging pre-configured in FLAML, set `mlflow_logging=False`:

```python
automl = AutoML(mlflow_logging=False)
```

or

```python
automl.fit(X_train=X_train, y_train=y_train, mlflow_logging=False, **settings)
```

Setting `mlflow_logging=False` in the constructor will disable mlflow logging for all the `fit()` calls.
Setting `mlflow_logging=False` in `fit()` will disable mlflow logging for that `fit()` call only.

### Extra fit arguments

Extra fit arguments that are needed by the estimators can be passed to `AutoML.fit()`. For example, if there is a weight associated with each training example, they can be passed via `sample_weight`. For another example, `period` can be passed for time series forecaster. For any extra keywork argument passed to `AutoML.fit()` which has not been explicitly listed in the function signature, it will be passed to the underlying estimators' `fit()` as is. For another example, you can set the number of gpus used by each trial with the `gpu_per_trial` argument, which FLAML consumes for its own estimators and never forwards to the underlying library. It enables GPU training in XGBoostEstimator and XGBoostSklearnEstimator (including `xgb_limitdepth`), choosing the GPU parameters for the installed xgboost version (`device="cuda"` for xgboost>=2.0, `tree_method="gpu_hist"` for older versions) unless you set `device` or `tree_method` yourself (a legacy `gpu_id` is used as the device); if no usable CUDA GPU is found (`CUDA_VISIBLE_DEVICES` is honored) or the installed xgboost was built without CUDA, a warning is logged (subject to `verbose`) and training runs on CPU. TransformersEstimator and TemporalFusionTransformerEstimator read it directly; other FLAML estimators ignore it. A custom learner that overrides `fit` receives it unchanged; one that relies on `BaseEstimator.fit` can opt in by overriding the `gpu_params` classmethod of `flaml.automl.model.BaseEstimator`. With Ray, a request that no GPU node can host is dropped with a warning on this machine or a local cluster, and the trials run on CPU. A cluster that is only connected to (possibly remote or autoscaling) keeps the request, with a warning; if it cannot provide the GPUs, the trials wait, so lower `gpu_per_trial`. Valid requests, including fractional ones, are always kept. The `ensemble` stage keeps the request.

In addition, you can specify the different arguments needed by different estimators using the `fit_kwargs_by_estimator` argument. For example, you can set the custom arguments for a Transformers model:

```python
from flaml.automl.data import load_openml_dataset
from flaml import AutoML

X_train, X_test, y_train, y_test = load_openml_dataset(dataset_id=1169, data_dir="./")

automl = AutoML()
automl_settings = {
    "task": "classification",
    "time_budget": 10,
    "estimator_list": ["catboost", "rf"],
    "fit_kwargs_by_estimator": {
        "catboost": {
            "verbose": True,  # setting the verbosity of catboost to True
        }
    },
}
automl.fit(X_train=X_train, y_train=y_train, **automl_settings)
```

## Retrieve the Outcomes

### Get best model

The best model can be obtained by the `model` property of an `AutoML` instance. For example,

```python
automl.fit(X_train, y_train, task="regression")
print(automl.model)
# <flaml.automl.model.LGBMEstimator object at 0x7f9b502c4550>
```

[`flaml.automl.model.LGBMEstimator`](/docs/reference/automl/model#lgbmestimator-objects) is a wrapper class for LightGBM models. To access the underlying model, use the `estimator` property of the `flaml.automl.model.LGBMEstimator` instance.

```python
print(automl.model.estimator)
"""
LGBMRegressor(colsample_bytree=0.7610534336273627,
    learning_rate=0.41929025492645006, max_bin=255,
    min_child_samples=4, n_estimators=45, num_leaves=4,
    reg_alpha=0.0009765625, reg_lambda=0.009280655005879943,
    verbose=-1)
"""
```

Just like a normal LightGBM model, we can inspect it. For example, we can plot the feature importance:

```python
import matplotlib.pyplot as plt

plt.barh(
    automl.model.estimator.feature_name_, automl.model.estimator.feature_importances_
)
```

![png](images/feature_importance.png)

### Preprocess data

FLAML provides two levels of preprocessing that can be accessed as public APIs:

1. **Task-level preprocessing** (`automl.preprocess()`): This applies transformations that are specific to the task type, such as handling data types, sparse matrices, and feature transformations learned during training.

1. **Estimator-level preprocessing** (`estimator.preprocess()`): This applies transformations specific to the estimator type (e.g., LightGBM, XGBoost).

The task-level preprocessing should be applied before the estimator-level preprocessing.

#### Task-level preprocessing

```python
from flaml import AutoML
import numpy as np

# Train the model
automl = AutoML()
automl.fit(X_train, y_train, task="classification", time_budget=60)

# Apply task-level preprocessing to new data
X_test_preprocessed = automl.preprocess(X_test)

# Now you can use this with the estimator
predictions = automl.model.predict(X_test_preprocessed)
```

#### Estimator-level preprocessing

```python
# Get the trained estimator
estimator = automl.model

# Apply task-level preprocessing first
X_test_task = automl.preprocess(X_test)

# Then apply estimator-level preprocessing
X_test_estimator = estimator.preprocess(X_test_task)

# Use the fully preprocessed data with the underlying model
predictions = estimator._model.predict(X_test_estimator)
```

#### Complete preprocessing pipeline

For most use cases, the `predict()` method already handles both levels of preprocessing internally. However, if you need to apply preprocessing separately (e.g., for custom inference pipelines or debugging), you can use:

```python
# Complete preprocessing pipeline
X_task_preprocessed = automl.preprocess(X_test)
X_final = automl.model.preprocess(X_task_preprocessed)

# This is equivalent to what happens internally in:
predictions = automl.predict(X_test)
```

**Note**: The `preprocess()` methods can only be called after `fit()` has been executed, as they rely on the transformations learned during training.

### Get best configuration

We can find the best estimator's name and best configuration by:

```python
print(automl.best_estimator)
# lgbm
print(automl.best_config)
# {'n_estimators': 148, 'num_leaves': 18, 'min_child_samples': 3, 'learning_rate': 0.17402065726724145, 'log_max_bin': 8, 'colsample_bytree': 0.6649148062238498, 'reg_alpha': 0.0009765625, 'reg_lambda': 0.0067613624509965}
```

**Note**: The config contains FLAML's search space parameters, which may differ from the original model's parameters. For example, FLAML uses `log_max_bin` for LightGBM instead of `max_bin`. To convert to the original model's parameters, use the `config2params()` method:

```python
from flaml.automl.model import LGBMEstimator

# Convert FLAML config to original model parameters
flaml_estimator = LGBMEstimator(task="classification", **automl.best_config)
original_params = flaml_estimator.params
print(original_params)
# {'n_estimators': 148, 'num_leaves': 18, 'min_child_samples': 3, 'learning_rate': 0.17402065726724145, 'max_bin': 255, ...}
# Note: 'log_max_bin': 8 is converted to 'max_bin': 255 (2^8 - 1)

# Now you can use original LightGBM directly
from lightgbm import LGBMClassifier

lgbm_model = LGBMClassifier(**original_params)
lgbm_model.fit(X_train, y_train)
```

We can also find the best configuration per estimator.

```python
print(automl.best_config_per_estimator)
# {'lgbm': {'n_estimators': 148, 'num_leaves': 18, 'min_child_samples': 3, 'learning_rate': 0.17402065726724145, 'log_max_bin': 8, 'colsample_bytree': 0.6649148062238498, 'reg_alpha': 0.0009765625, 'reg_lambda': 0.0067613624509965}, 'rf': None, 'catboost': None, 'xgboost': {'n_estimators': 4, 'max_leaves': 4, 'min_child_weight': 1.8630223791106992, 'learning_rate': 1.0, 'subsample': 0.8513627344387318, 'colsample_bylevel': 1.0, 'colsample_bytree': 0.946138073111236, 'reg_alpha': 0.0018311776973217073, 'reg_lambda': 0.27901659190538414}, 'extra_tree': {'n_estimators': 4, 'max_features': 1.0, 'max_leaves': 4}}
```

The `None` value corresponds to the estimators which have not been tried.

**Converting configs for all estimators to original model parameters:**

```python
from flaml.automl.model import LGBMEstimator, XGBoostEstimator
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

configs = automl.best_config_per_estimator

# Convert and use LightGBM config
if configs.get("lgbm"):
    lgbm_config = configs["lgbm"].copy()
    lgbm_config.pop("FLAML_sample_size", None)  # Remove FLAML internal param if present
    flaml_lgbm = LGBMEstimator(task="classification", **lgbm_config)
    lgbm_model = LGBMClassifier(**flaml_lgbm.params)
    lgbm_model.fit(X_train, y_train)

# Convert and use XGBoost config
if configs.get("xgboost"):
    xgb_config = configs["xgboost"].copy()
    xgb_config.pop("FLAML_sample_size", None)  # Remove FLAML internal param if present
    flaml_xgb = XGBoostEstimator(task="classification", **xgb_config)
    xgb_model = XGBClassifier(**flaml_xgb.params)
    xgb_model.fit(X_train, y_train)
```

**Note**: When subsampling is used during the search (e.g., with large datasets), the configurations may also include `FLAML_sample_size` to indicate the sample size used. For example:

```python
# {'lgbm': {'n_estimators': 729, 'num_leaves': 21, ..., 'FLAML_sample_size': 45000}, ...}
```

This information is preserved in `best_config_per_estimator` and is important for warm-starting subsequent runs with the correct sample sizes.

Other useful information:

```python
print(automl.best_config_train_time)
# 0.24841618537902832
print(automl.best_iteration)
# 10
print(automl.best_loss)
# 0.15448622217577546
print(automl.time_to_find_best_model)
# 0.4167296886444092
print(automl.config_history)
# {0: ('lgbm', {'n_estimators': 4, 'num_leaves': 4, 'min_child_samples': 20, 'learning_rate': 0.09999999999999995, 'log_max_bin': 8, 'colsample_bytree': 1.0, 'reg_alpha': 0.0009765625, 'reg_lambda': 1.0}, 1.2300517559051514)}
# Meaning: at iteration 0, the config tried is {'n_estimators': 4, 'num_leaves': 4, 'min_child_samples': 20, 'learning_rate': 0.09999999999999995, 'log_max_bin': 8, 'colsample_bytree': 1.0, 'reg_alpha': 0.0009765625, 'reg_lambda': 1.0} for lgbm, and the wallclock time is 1.23s when this trial is finished.
```

### Plot learning curve

To plot how the loss is improved over time during the model search, first load the search history from the log file:

```python
from flaml.automl.data import get_output_from_log

time_history, best_valid_loss_history, valid_loss_history, config_history, metric_history =
    get_output_from_log(filename=settings["log_file_name"], time_budget=120)
```

Then, assuming the optimization metric is "accuracy", we can plot the accuracy versus wallclock time:

```python
import matplotlib.pyplot as plt
import numpy as np

plt.title("Learning Curve")
plt.xlabel("Wall Clock Time (s)")
plt.ylabel("Validation Accuracy")
plt.step(time_history, 1 - np.array(best_valid_loss_history), where="post")
plt.show()
```

![png](images/curve.png)

The curve suggests that increasing the time budget may further improve the accuracy.

### How to set time budget

- If you have an exact constraint for the total search time, set it as the time budget.
- If you have flexible time constraints, for example, your desirable time budget is t1=60s, and the longest time budget you can tolerate is t2=3600s, you can try the following two ways:

1. set t1 as the time budget, and check the message in the console log in the end. If the budget is too small, you will see a warning like

> WARNING - Time taken to find the best model is 91% of the provided time budget and not all estimators' hyperparameter search converged. Consider increasing the time budget.

2. set t2 as the time budget, and also set `early_stop=True`. If the early stopping is triggered, you will see a warning like

> WARNING - All estimator hyperparameters local search has converged at least once, and the total search time exceeds 10 times the time taken to find the best model.

> WARNING - Stopping search as early_stop is set to True.

### How much time is needed to find the best model

If you want to get a sense of how much time is needed to find the best model, you can use `max_iter=2` to perform two trials first. The message will be like:

> INFO - iteration 0, current learner lgbm

> INFO - Estimated sufficient time budget=145194s. Estimated necessary time budget=2118s.

> INFO - at 2.6s, estimator lgbm's best error=0.4459, best estimator lgbm's best error=0.4459

You will see that the time to finish the first and cheapest trial is 2.6 seconds. The estimated necessary time budget is 2118 seconds, and the estimated sufficient time budget is 145194 seconds. Note that this is only an estimated range to help you decide your budget.

When the time budget is set too low, it can happen that no estimator is trained at all within the budget. In this case, it is recommanded to use `max_iter` instead of `time_budget`. This ensures that you have enough time to train a model without worring about variance of the execution time for the code before starting a trainning.
