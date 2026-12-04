import logging
import time
from typing import List, Optional

import numpy as np
from sklearn.base import BaseEstimator as SKLearnBaseEstimator

from flaml.automl.data import TS_TIMESTAMP_COL, concat
from flaml.automl.ml import EstimatorSubclass, default_cv_score_agg_func, get_val_loss
from flaml.automl.spark import _spark_ansi_guard, pd, ps, psDataFrame, psSeries
from flaml.automl.spark.utils import (
    iloc_pandas_on_spark,
    len_labels,
    set_option,
    spark_kFold,
    train_test_split_pyspark,
    unique_pandas_on_spark,
    unique_value_first_index,
)
from flaml.automl.task.task import TS_FORECAST, TS_FORECASTPANEL, Task, get_classification_objective
from flaml.config import RANDOM_SEED

try:
    from scipy.sparse import issparse
except ImportError:
    pass
try:
    from sklearn.model_selection import (
        GroupKFold,
        GroupShuffleSplit,
        RepeatedKFold,
        RepeatedStratifiedKFold,
        StratifiedGroupKFold,
        TimeSeriesSplit,
        train_test_split,
    )
    from sklearn.utils import shuffle
except ImportError:
    pass

logger = logging.getLogger(__name__)


def _augment_rare_classes(X, y, data_is_df):
    if isinstance(X, (psDataFrame, psSeries)):
        label_set, counts = unique_pandas_on_spark(y)
        set_option("compute.ops_on_diff_frames", True)
    else:
        label_set, counts = np.unique(y, return_counts=True)
    rare_threshold = 20
    for label, rare_count in zip(label_set[counts < rare_threshold].tolist(), counts[counts < rare_threshold]):
        count = rare_count
        rare_index = y == label
        if isinstance(X, (psDataFrame, psSeries)):
            rows = X.loc[rare_index]
            labels = y.loc[rare_index]
        else:
            rare_index = np.asarray(rare_index, dtype=bool)
            rows = X.iloc[rare_index] if data_is_df else X[rare_index, :]
            labels = y.iloc[rare_index] if isinstance(y, pd.Series) else y[rare_index]
        while count < rare_threshold:
            X = concat(X, rows)
            if isinstance(y, (pd.Series, psSeries)):
                y = concat(y, labels)
            else:
                y = np.concatenate([y, labels])
            count += rare_count
        logger.info(f"class {label} augmented from {rare_count} to {count}")
    return X, y


class _TrainingPartitionAugmenter(SKLearnBaseEstimator):
    """Cloneable training-only form of AutoML's existing rare-class augmentation."""

    def fit_resample(self, X, y):
        return _augment_rare_classes(X, y, isinstance(X, pd.DataFrame))


class GenericTask(Task):
    @property
    def estimators(self):
        if self._estimators is None:
            # put this into a function to avoid circular dependency
            from flaml.automl.contrib.histgb import HistGradientBoostingEstimator
            from flaml.automl.model import (
                CatBoostEstimator,
                ElasticNetEstimator,
                ExtraTreesEstimator,
                KNeighborsEstimator,
                LassoLarsEstimator,
                LGBMEstimator,
                LRL1Classifier,
                LRL2Classifier,
                RandomForestEstimator,
                SGDEstimator,
                SparkAFTSurvivalRegressionEstimator,
                SparkGBTEstimator,
                SparkGLREstimator,
                SparkLGBMEstimator,
                SparkLinearRegressionEstimator,
                SparkLinearSVCEstimator,
                SparkNaiveBayesEstimator,
                SparkRandomForestEstimator,
                SVCEstimator,
                TransformersEstimator,
                TransformersEstimatorModelSelection,
                XGBoostLimitDepthEstimator,
                XGBoostSklearnEstimator,
            )

            self._estimators = {
                "xgboost": XGBoostSklearnEstimator,
                "xgb_limitdepth": XGBoostLimitDepthEstimator,
                "rf": RandomForestEstimator,
                "lgbm": LGBMEstimator,
                "lgbm_spark": SparkLGBMEstimator,
                "rf_spark": SparkRandomForestEstimator,
                "lrl1": LRL1Classifier,
                "lrl2": LRL2Classifier,
                "catboost": CatBoostEstimator,
                "extra_tree": ExtraTreesEstimator,
                "kneighbor": KNeighborsEstimator,
                "transformer": TransformersEstimator,
                "transformer_ms": TransformersEstimatorModelSelection,
                "histgb": HistGradientBoostingEstimator,
                "svc": SVCEstimator,
                "sgd": SGDEstimator,
                "nb_spark": SparkNaiveBayesEstimator,
                "enet": ElasticNetEstimator,
                "lassolars": LassoLarsEstimator,
                "glr_spark": SparkGLREstimator,
                "lr_spark": SparkLinearRegressionEstimator,
                "svc_spark": SparkLinearSVCEstimator,
                "gbt_spark": SparkGBTEstimator,
                "aft_spark": SparkAFTSurvivalRegressionEstimator,
            }
        return self._estimators

    @_spark_ansi_guard
    def validate_data(
        self,
        automl,
        state,
        X_train_all,
        y_train_all,
        dataframe,
        label,
        X_val=None,
        y_val=None,
        groups_val=None,
        groups=None,
    ):
        cached_frames = []

        def cache(frame):
            spark_frame = frame._internal.resolved_copy.spark_frame
            level = spark_frame.storageLevel
            already_cached = level.useMemory or level.useDisk or level.useOffHeap
            if not already_cached:
                cached_frames.append(spark_frame)
            return frame.spark.cache()

        try:
            for features, target, feature_name, target_name in (
                (X_train_all, y_train_all, "X_train", "y_train"),
                (X_val, y_val, "X_val", "y_val"),
            ):
                if isinstance(features, psDataFrame) and target is not None and not isinstance(target, psSeries):
                    raise ValueError(
                        f"{target_name} must be a pyspark.pandas Series when {feature_name} is a "
                        "pyspark.pandas DataFrame. Select the target column as a pyspark.pandas Series."
                    )
            if X_train_all is not None and y_train_all is not None:
                assert isinstance(X_train_all, (np.ndarray, pd.DataFrame, psDataFrame)) or issparse(X_train_all), (
                    "X_train_all must be a numpy array, a pandas dataframe, "
                    "a Scipy sparse matrix or a pyspark.pandas dataframe."
                )
                if isinstance(y_train_all, pd.DataFrame) and not self.is_nlp():
                    if y_train_all.shape[1] != 1:
                        raise ValueError("y_train must have exactly one column when passed as a pandas DataFrame.")
                    y_train_all = y_train_all.iloc[:, 0]
                assert isinstance(
                    y_train_all, (np.ndarray, pd.Series, psSeries)
                ), "y_train_all must be a numpy array, a pandas series or a pyspark.pandas series." + (
                    " For tabular tasks, a single-column pandas DataFrame is also accepted."
                    if not self.is_nlp()
                    else ""
                )
                assert X_train_all.size != 0 and y_train_all.size != 0, "Input data must not be empty."
                if isinstance(X_train_all, np.ndarray) and len(X_train_all.shape) == 1:
                    X_train_all = np.reshape(X_train_all, (X_train_all.size, 1))
                if isinstance(y_train_all, np.ndarray):
                    y_train_all = y_train_all.flatten()
                assert X_train_all.shape[0] == y_train_all.shape[0], "# rows in X_train must match length of y_train."
                if isinstance(X_train_all, psDataFrame):
                    X_train_all = cache(X_train_all)  # cache data to improve compute speed
                    y_train_all = cache(y_train_all.to_frame())[y_train_all.name]
                    logger.debug(f"X_train_all and y_train_all cached, shape of X_train_all: {X_train_all.shape}")
                automl._df = isinstance(X_train_all, (pd.DataFrame, psDataFrame))
                automl._nrow, automl._ndim = X_train_all.shape
                if self.is_ts_forecast():
                    X_train_all = pd.DataFrame(X_train_all) if isinstance(X_train_all, np.ndarray) else X_train_all
                    X_train_all, y_train_all = self._validate_ts_data(X_train_all, y_train_all)
                X, y = X_train_all, y_train_all
            elif dataframe is not None and label is not None:
                assert isinstance(
                    dataframe, (pd.DataFrame, psDataFrame)
                ), "dataframe must be a pandas DataFrame or a pyspark.pandas DataFrame."
                assert (
                    label in dataframe.columns
                ), f"The provided label column name `{label}` doesn't exist in the provided dataframe."
                if isinstance(dataframe, psDataFrame):
                    dataframe = cache(dataframe)  # cache data to improve compute speed
                    logger.debug(f"dataframe cached, shape of dataframe: {dataframe.shape}")
                automl._df = True
                if self.is_ts_forecast():
                    dataframe = self._validate_ts_data(dataframe)
                # TODO: to support pyspark.sql.DataFrame and pure dataframe mode
                X = dataframe.drop(columns=label)
                automl._nrow, automl._ndim = X.shape
                y = dataframe[label]
            else:
                raise ValueError("either X_train+y_train or dataframe+label are required")

            if self.is_binary():
                num_classes = len_labels(y)
                if num_classes != 2:
                    raise ValueError(
                        f"task='binary' requires exactly 2 distinct target classes, but found {num_classes}. "
                        "For multiclass targets, use task='multiclass' or task='classification'."
                    )

            # check the validity of input dimensions for NLP tasks, so need to check _is_nlp_task not estimator
            if self.is_nlp():
                from flaml.automl.nlp.utils import is_a_list_of_str

                is_all_str = True
                is_all_list = True
                for column in X.columns:
                    assert X[column].dtype.name in (
                        "object",
                        "string",
                        "str",
                    ), "If the task is an NLP task, X can only contain text columns"
                    for _, each_cell in X[column].items():
                        if each_cell is not None:
                            is_str = isinstance(each_cell, str)
                            is_list_of_int = isinstance(each_cell, list) and all(isinstance(x, int) for x in each_cell)
                            is_list_of_str = is_a_list_of_str(each_cell)
                            if self.is_token_classification():
                                assert is_list_of_str, (
                                    "For the token-classification task, the input column needs to be a list of string,"
                                    "instead of string, e.g., ['EU', 'rejects','German', 'call','to','boycott','British','lamb','.',].",
                                    "For more examples, please refer to test/nlp/test_autohf_tokenclassification.py",
                                )
                            else:
                                assert is_str or is_list_of_int, (
                                    "Each column of the input must either be str (untokenized) "
                                    "or a list of integers (tokenized)"
                                )
                            is_all_str &= is_str
                            is_all_list &= is_list_of_int or is_list_of_str
                assert is_all_str or is_all_list, (
                    "Currently FLAML only supports two modes for NLP: either all columns of X are string (non-tokenized), "
                    "or all columns of X are integer ids (tokenized)"
                )
            if isinstance(X, psDataFrame):
                # TODO: support pyspark.pandas dataframe in DataTransformer
                automl._skip_transform = True
            self._autofe_enabled = (
                getattr(automl, "_featurization", "off") != "off"
                and not self.is_nlp()
                and not issparse(X)
                and not isinstance(X, psDataFrame)
            )
            self._preprocess_for_autofe = self._autofe_enabled and not automl._skip_transform
            if automl._skip_transform or issparse(X_train_all):
                automl._transformer = automl._label_transformer = False
                automl._X_train_all, automl._y_train_all = X, y
            else:
                from flaml.automl.data import DataTransformer

                automl._transformer = DataTransformer()

                (
                    automl._X_train_all,
                    automl._y_train_all,
                ) = automl._transformer.fit_transform(X, y, self, transform_features=not self._preprocess_for_autofe)
                automl._label_transformer = automl._transformer.label_transformer
                if self.is_token_classification():
                    if hasattr(automl._label_transformer, "label_list"):
                        state.fit_kwargs.update({"label_list": automl._label_transformer.label_list})
                    elif "label_list" not in state.fit_kwargs:
                        for each_fit_kwargs in state.fit_kwargs_by_estimator.values():
                            assert (
                                "label_list" in each_fit_kwargs
                            ), "For the token-classification task, you must either (1) pass token labels; or (2) pass id labels and the label list. "
                            "Please refer to the documentation for more details: https://microsoft.github.io/FLAML/docs/Examples/AutoML-NLP#a-simple-token-classification-example"
                automl._feature_names_in_ = (
                    automl._X_train_all.columns.to_list() if hasattr(automl._X_train_all, "columns") else None
                )

            automl._sample_weight_full = state.fit_kwargs.get(
                "sample_weight"
            )  # NOTE: _validate_data is before kwargs is updated to fit_kwargs_by_estimator
            if X_val is not None and y_val is not None:
                assert isinstance(X_val, (np.ndarray, pd.DataFrame, psDataFrame)) or issparse(X_train_all), (
                    "X_val must be None, a numpy array, a pandas dataframe, "
                    "a Scipy sparse matrix or a pyspark.pandas dataframe."
                )
                if isinstance(y_val, pd.DataFrame) and not self.is_nlp():
                    if y_val.shape[1] != 1:
                        raise ValueError("y_val must have exactly one column when passed as a pandas DataFrame.")
                    y_val = y_val.iloc[:, 0]
                assert isinstance(
                    y_val, (np.ndarray, pd.Series, psSeries)
                ), "y_val must be None, a numpy array, a pandas series or a pyspark.pandas series." + (
                    " For tabular tasks, a single-column pandas DataFrame is also accepted."
                    if not self.is_nlp()
                    else ""
                )
                assert X_val.size != 0 and y_val.size != 0, (
                    "Validation data are expected to be nonempty. "
                    "Use None for X_val and y_val if no validation data."
                )
                if isinstance(y_val, np.ndarray):
                    y_val = y_val.flatten()
                assert X_val.shape[0] == y_val.shape[0], "# rows in X_val must match length of y_val."
                if automl._transformer:
                    state.X_val = automl._transformer.transform(X_val)
                else:
                    state.X_val = X_val
                # If it's NLG_TASKS, y_val is a pandas series containing the output sequence tokens,
                # so we cannot use label_transformer.transform to process it
                if automl._label_transformer:
                    state.y_val = automl._label_transformer.transform(y_val)
                else:
                    state.y_val = y_val
            else:
                state.X_val = state.y_val = None

            if groups is not None and len(groups) != automl._nrow:
                # groups is given as group counts
                state.groups = np.concatenate([[i] * c for i, c in enumerate(groups)])
                assert len(state.groups) == automl._nrow, "the sum of group counts must match the number of examples"
                state.groups_val = (
                    np.concatenate([[i] * c for i, c in enumerate(groups_val)]) if groups_val is not None else None
                )
            else:
                state.groups_val = groups_val
                state.groups = groups

            automl.data_size_full = len(automl._y_train_all)
            scope = getattr(automl, "_validation_cache_scope", None)
            if scope is not None:
                scope.extend(cached_frames)

        except BaseException:
            for frame in reversed(cached_frames):
                try:
                    frame.unpersist()
                except Exception:
                    logger.exception("Failed to release Spark cache after input validation failed.")
            raise

    @staticmethod
    @_spark_ansi_guard
    def _split_pyspark(state, X_train_all, y_train_all, split_ratio, stratify=None):
        # TODO: optimize this
        set_option("compute.ops_on_diff_frames", True)
        if not isinstance(y_train_all, (psDataFrame, psSeries)):
            raise ValueError("y_train_all must be a pyspark.pandas dataframe or series")
        df_all_in_one = X_train_all.join(y_train_all)
        stratify_column = y_train_all.name if isinstance(y_train_all, psSeries) else y_train_all.columns[0]
        ret_sample_weight = False
        if (
            "sample_weight" in state.fit_kwargs
        ):  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
            # fit_kwargs["sample_weight"] is an numpy array
            ps_sample_weight = ps.DataFrame(
                state.fit_kwargs["sample_weight"],
                columns=["sample_weight"],
            )
            df_all_in_one = df_all_in_one.join(ps_sample_weight)
            ret_sample_weight = True
        df_all_train, df_all_val = train_test_split_pyspark(
            df_all_in_one,
            None if stratify is None else stratify_column,
            test_fraction=split_ratio,
            seed=RANDOM_SEED,
        )
        columns_to_drop = [c for c in df_all_train.columns if c in [stratify_column, "sample_weight"]]
        X_train = df_all_train.drop(columns=columns_to_drop)
        X_val = df_all_val.drop(columns=columns_to_drop)
        y_train = df_all_train[stratify_column]
        y_val = df_all_val[stratify_column]

        if ret_sample_weight:
            return (
                X_train,
                X_val,
                y_train,
                y_val,
                df_all_train["sample_weight"],
                df_all_val["sample_weight"],
            )
        return X_train, X_val, y_train, y_val

    @staticmethod
    def _train_test_split(state, X, y, first=None, rest=None, split_ratio=0.2, stratify=None):
        condition_type = isinstance(X, (psDataFrame, psSeries))
        # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
        condition_param = "sample_weight" in state.fit_kwargs
        if not condition_type and condition_param:
            sample_weight = (
                state.fit_kwargs["sample_weight"] if rest is None else state.fit_kwargs["sample_weight"][rest]
            )
            (
                X_train,
                X_val,
                y_train,
                y_val,
                weight_train,
                weight_val,
            ) = train_test_split(
                X,
                y,
                sample_weight,
                test_size=split_ratio,
                stratify=stratify,
                random_state=RANDOM_SEED,
            )

            if first is not None:
                weight1 = state.fit_kwargs["sample_weight"][first]
                state.weight_val = concat(weight1, weight_val)
                state.fit_kwargs["sample_weight"] = concat(weight1, weight_train)
            else:
                state.weight_val = weight_val
                state.fit_kwargs["sample_weight"] = weight_train
        elif not condition_type and not condition_param:
            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=split_ratio,
                stratify=stratify,
                random_state=RANDOM_SEED,
            )
        elif condition_type and condition_param:
            (
                X_train,
                X_val,
                y_train,
                y_val,
                weight_train,
                weight_val,
            ) = GenericTask._split_pyspark(state, X, y, split_ratio, stratify)

            if first is not None:
                weight1 = state.fit_kwargs["sample_weight"][first]
                state.weight_val = concat(weight1, weight_val)
                state.fit_kwargs["sample_weight"] = concat(weight1, weight_train)
            else:
                state.weight_val = weight_val
                state.fit_kwargs["sample_weight"] = weight_train
        else:
            X_train, X_val, y_train, y_val = GenericTask._split_pyspark(state, X, y, split_ratio, stratify)
        return X_train, X_val, y_train, y_val

    def _handle_missing_labels_fast(
        self,
        state,
        X_train,
        X_val,
        y_train,
        y_val,
        X_train_all,
        y_train_all,
        is_spark_dataframe,
        data_is_df,
    ):
        """Handle missing labels by adding first instance to the set with missing label.

        This is the faster version that may create some overlap but ensures all labels
        are present in both sets. If a label is missing from train, it adds the first
        instance to train. If a label is missing from val, it adds the first instance to val.
        If no labels are missing, no instances are duplicated.

        Args:
            state: The state object containing fit parameters
            X_train, X_val: Training and validation features
            y_train, y_val: Training and validation labels
            X_train_all, y_train_all: Complete dataset
            is_spark_dataframe: Whether data is pandas_on_spark
            data_is_df: Whether data is DataFrame/Series

        Returns:
            Tuple of (X_train, X_val, y_train, y_val) with missing labels added
        """
        # Check which labels are present in train and val sets
        if is_spark_dataframe:
            label_set_train, _ = unique_pandas_on_spark(y_train)
            label_set_val, _ = unique_pandas_on_spark(y_val)
            label_set_all, first = unique_value_first_index(y_train_all)
        else:
            label_set_all, first = unique_value_first_index(y_train_all)
            label_set_train = np.unique(y_train)
            label_set_val = np.unique(y_val)

        # Find missing labels
        missing_in_train = np.setdiff1d(label_set_all, label_set_train)
        missing_in_val = np.setdiff1d(label_set_all, label_set_val)

        # Add first instance of missing labels to train set
        if len(missing_in_train) > 0:
            missing_train_indices = []
            for label in missing_in_train:
                label_matches = np.where(label_set_all == label)[0]
                if len(label_matches) > 0 and label_matches[0] < len(first):
                    missing_train_indices.append(first[label_matches[0]])

            if len(missing_train_indices) > 0:
                X_missing_train = (
                    iloc_pandas_on_spark(X_train_all, missing_train_indices)
                    if is_spark_dataframe
                    else X_train_all.iloc[missing_train_indices]
                    if data_is_df
                    else X_train_all[missing_train_indices]
                )
                y_missing_train = (
                    iloc_pandas_on_spark(y_train_all, missing_train_indices)
                    if is_spark_dataframe
                    else y_train_all.iloc[missing_train_indices]
                    if isinstance(y_train_all, (pd.Series, psSeries))
                    else y_train_all[missing_train_indices]
                )
                X_train = concat(X_missing_train, X_train)
                y_train = concat(y_missing_train, y_train) if data_is_df else np.concatenate([y_missing_train, y_train])

                # Handle sample_weight if present
                if "sample_weight" in state.fit_kwargs:
                    sample_weight_source = (
                        state.sample_weight_all
                        if hasattr(state, "sample_weight_all")
                        else state.fit_kwargs.get("sample_weight")
                    )
                    if sample_weight_source is not None and max(missing_train_indices) < len(sample_weight_source):
                        missing_weights = (
                            sample_weight_source[missing_train_indices]
                            if isinstance(sample_weight_source, np.ndarray)
                            else sample_weight_source.iloc[missing_train_indices]
                        )
                        state.fit_kwargs["sample_weight"] = concat(missing_weights, state.fit_kwargs["sample_weight"])

        # Add first instance of missing labels to val set
        if len(missing_in_val) > 0:
            missing_val_indices = []
            for label in missing_in_val:
                label_matches = np.where(label_set_all == label)[0]
                if len(label_matches) > 0 and label_matches[0] < len(first):
                    missing_val_indices.append(first[label_matches[0]])

            if len(missing_val_indices) > 0:
                X_missing_val = (
                    iloc_pandas_on_spark(X_train_all, missing_val_indices)
                    if is_spark_dataframe
                    else X_train_all.iloc[missing_val_indices]
                    if data_is_df
                    else X_train_all[missing_val_indices]
                )
                y_missing_val = (
                    iloc_pandas_on_spark(y_train_all, missing_val_indices)
                    if is_spark_dataframe
                    else y_train_all.iloc[missing_val_indices]
                    if isinstance(y_train_all, (pd.Series, psSeries))
                    else y_train_all[missing_val_indices]
                )
                X_val = concat(X_missing_val, X_val)
                y_val = concat(y_missing_val, y_val) if data_is_df else np.concatenate([y_missing_val, y_val])

                # Handle sample_weight if present
                if (
                    "sample_weight" in state.fit_kwargs
                    and hasattr(state, "weight_val")
                    and state.weight_val is not None
                ):
                    sample_weight_source = (
                        state.sample_weight_all
                        if hasattr(state, "sample_weight_all")
                        else state.fit_kwargs.get("sample_weight")
                    )
                    if sample_weight_source is not None and max(missing_val_indices) < len(sample_weight_source):
                        missing_weights = (
                            sample_weight_source[missing_val_indices]
                            if isinstance(sample_weight_source, np.ndarray)
                            else sample_weight_source.iloc[missing_val_indices]
                        )
                        state.weight_val = concat(missing_weights, state.weight_val)

        return X_train, X_val, y_train, y_val

    def _handle_missing_labels_no_overlap(
        self,
        state,
        X_train,
        X_val,
        y_train,
        y_val,
        X_train_all,
        y_train_all,
        is_spark_dataframe,
        data_is_df,
        split_ratio,
    ):
        """Handle missing labels intelligently to avoid overlap when possible.

        This is the slower but more precise version that:
        - For single-instance classes: Adds to both sets (unavoidable overlap)
        - For multi-instance classes: Re-splits them properly to avoid overlap

        Args:
            state: The state object containing fit parameters
            X_train, X_val: Training and validation features
            y_train, y_val: Training and validation labels
            X_train_all, y_train_all: Complete dataset
            is_spark_dataframe: Whether data is pandas_on_spark
            data_is_df: Whether data is DataFrame/Series
            split_ratio: The ratio for splitting

        Returns:
            Tuple of (X_train, X_val, y_train, y_val) with missing labels handled
        """
        # Check which labels are present in train and val sets
        if is_spark_dataframe:
            label_set_train, _ = unique_pandas_on_spark(y_train)
            label_set_val, _ = unique_pandas_on_spark(y_val)
            label_set_all, first = unique_value_first_index(y_train_all)
        else:
            label_set_all, first = unique_value_first_index(y_train_all)
            label_set_train = np.unique(y_train)
            label_set_val = np.unique(y_val)

        # Find missing labels
        missing_in_train = np.setdiff1d(label_set_all, label_set_train)
        missing_in_val = np.setdiff1d(label_set_all, label_set_val)

        # Handle missing labels intelligently
        # For classes with only 1 instance: add to both sets (unavoidable overlap)
        # For classes with multiple instances: move/split them properly to avoid overlap

        if len(missing_in_train) > 0:
            # Process missing labels in training set
            for label in missing_in_train:
                # Find all indices for this label in the original data
                if is_spark_dataframe:
                    label_indices = np.where(y_train_all.to_numpy() == label)[0].tolist()
                else:
                    label_indices = np.where(np.asarray(y_train_all) == label)[0].tolist()

                num_instances = len(label_indices)

                if num_instances == 1:
                    # Single instance: must add to both train and val (unavoidable overlap)
                    X_single = (
                        iloc_pandas_on_spark(X_train_all, label_indices)
                        if is_spark_dataframe
                        else X_train_all.iloc[label_indices]
                        if data_is_df
                        else X_train_all[label_indices]
                    )
                    y_single = (
                        iloc_pandas_on_spark(y_train_all, label_indices)
                        if is_spark_dataframe
                        else y_train_all.iloc[label_indices]
                        if isinstance(y_train_all, (pd.Series, psSeries))
                        else y_train_all[label_indices]
                    )
                    X_train = concat(X_single, X_train)
                    y_train = concat(y_single, y_train) if data_is_df else np.concatenate([y_single, y_train])

                    # Handle sample_weight
                    if "sample_weight" in state.fit_kwargs:
                        sample_weight_source = (
                            state.sample_weight_all
                            if hasattr(state, "sample_weight_all")
                            else state.fit_kwargs.get("sample_weight")
                        )
                        if sample_weight_source is not None and label_indices[0] < len(sample_weight_source):
                            single_weight = (
                                sample_weight_source[label_indices]
                                if isinstance(sample_weight_source, np.ndarray)
                                else sample_weight_source.iloc[label_indices]
                            )
                            state.fit_kwargs["sample_weight"] = concat(single_weight, state.fit_kwargs["sample_weight"])
                else:
                    # Multiple instances: move some from val to train (no overlap needed)
                    # Calculate how many to move to train (leave at least 1 in val)
                    num_to_train = max(1, min(num_instances - 1, int(num_instances * (1 - split_ratio))))
                    indices_to_move = label_indices[:num_to_train]

                    X_to_move = (
                        iloc_pandas_on_spark(X_train_all, indices_to_move)
                        if is_spark_dataframe
                        else X_train_all.iloc[indices_to_move]
                        if data_is_df
                        else X_train_all[indices_to_move]
                    )
                    y_to_move = (
                        iloc_pandas_on_spark(y_train_all, indices_to_move)
                        if is_spark_dataframe
                        else y_train_all.iloc[indices_to_move]
                        if isinstance(y_train_all, (pd.Series, psSeries))
                        else y_train_all[indices_to_move]
                    )

                    # Add to train
                    X_train = concat(X_to_move, X_train)
                    y_train = concat(y_to_move, y_train) if data_is_df else np.concatenate([y_to_move, y_train])

                    # Remove from val (they are currently all in val)
                    if is_spark_dataframe:
                        val_mask = ~y_val.isin([label])
                        X_val = X_val[val_mask]
                        y_val = y_val[val_mask]
                    else:
                        val_mask = np.asarray(y_val) != label
                        if data_is_df:
                            X_val = X_val[val_mask]
                            y_val = y_val[val_mask]
                        else:
                            X_val = X_val[val_mask]
                            y_val = y_val[val_mask]

                    # Add remaining instances back to val
                    remaining_indices = label_indices[num_to_train:]
                    if len(remaining_indices) > 0:
                        X_remaining = (
                            iloc_pandas_on_spark(X_train_all, remaining_indices)
                            if is_spark_dataframe
                            else X_train_all.iloc[remaining_indices]
                            if data_is_df
                            else X_train_all[remaining_indices]
                        )
                        y_remaining = (
                            iloc_pandas_on_spark(y_train_all, remaining_indices)
                            if is_spark_dataframe
                            else y_train_all.iloc[remaining_indices]
                            if isinstance(y_train_all, (pd.Series, psSeries))
                            else y_train_all[remaining_indices]
                        )
                        X_val = concat(X_remaining, X_val)
                        y_val = concat(y_remaining, y_val) if data_is_df else np.concatenate([y_remaining, y_val])

                    # Handle sample_weight
                    if "sample_weight" in state.fit_kwargs:
                        sample_weight_source = (
                            state.sample_weight_all
                            if hasattr(state, "sample_weight_all")
                            else state.fit_kwargs.get("sample_weight")
                        )
                        if sample_weight_source is not None and max(indices_to_move) < len(sample_weight_source):
                            weights_to_move = (
                                sample_weight_source[indices_to_move]
                                if isinstance(sample_weight_source, np.ndarray)
                                else sample_weight_source.iloc[indices_to_move]
                            )
                            state.fit_kwargs["sample_weight"] = concat(
                                weights_to_move, state.fit_kwargs["sample_weight"]
                            )

                            if (
                                len(remaining_indices) > 0
                                and hasattr(state, "weight_val")
                                and state.weight_val is not None
                            ):
                                # Remove and re-add weights for val
                                if isinstance(state.weight_val, np.ndarray):
                                    state.weight_val = state.weight_val[val_mask]
                                else:
                                    state.weight_val = state.weight_val[val_mask]

                                if max(remaining_indices) < len(sample_weight_source):
                                    remaining_weights = (
                                        sample_weight_source[remaining_indices]
                                        if isinstance(sample_weight_source, np.ndarray)
                                        else sample_weight_source.iloc[remaining_indices]
                                    )
                                    state.weight_val = concat(remaining_weights, state.weight_val)

        if len(missing_in_val) > 0:
            # Process missing labels in validation set
            for label in missing_in_val:
                # Find all indices for this label in the original data
                if is_spark_dataframe:
                    label_indices = np.where(y_train_all.to_numpy() == label)[0].tolist()
                else:
                    label_indices = np.where(np.asarray(y_train_all) == label)[0].tolist()

                num_instances = len(label_indices)

                if num_instances == 1:
                    # Single instance: must add to both train and val (unavoidable overlap)
                    X_single = (
                        iloc_pandas_on_spark(X_train_all, label_indices)
                        if is_spark_dataframe
                        else X_train_all.iloc[label_indices]
                        if data_is_df
                        else X_train_all[label_indices]
                    )
                    y_single = (
                        iloc_pandas_on_spark(y_train_all, label_indices)
                        if is_spark_dataframe
                        else y_train_all.iloc[label_indices]
                        if isinstance(y_train_all, (pd.Series, psSeries))
                        else y_train_all[label_indices]
                    )
                    X_val = concat(X_single, X_val)
                    y_val = concat(y_single, y_val) if data_is_df else np.concatenate([y_single, y_val])

                    # Handle sample_weight
                    if "sample_weight" in state.fit_kwargs and hasattr(state, "weight_val"):
                        sample_weight_source = (
                            state.sample_weight_all
                            if hasattr(state, "sample_weight_all")
                            else state.fit_kwargs.get("sample_weight")
                        )
                        if sample_weight_source is not None and label_indices[0] < len(sample_weight_source):
                            single_weight = (
                                sample_weight_source[label_indices]
                                if isinstance(sample_weight_source, np.ndarray)
                                else sample_weight_source.iloc[label_indices]
                            )
                            if state.weight_val is not None:
                                state.weight_val = concat(single_weight, state.weight_val)
                else:
                    # Multiple instances: move some from train to val (no overlap needed)
                    # Calculate how many to move to val (leave at least 1 in train)
                    num_to_val = max(1, min(num_instances - 1, int(num_instances * split_ratio)))
                    indices_to_move = label_indices[:num_to_val]

                    X_to_move = (
                        iloc_pandas_on_spark(X_train_all, indices_to_move)
                        if is_spark_dataframe
                        else X_train_all.iloc[indices_to_move]
                        if data_is_df
                        else X_train_all[indices_to_move]
                    )
                    y_to_move = (
                        iloc_pandas_on_spark(y_train_all, indices_to_move)
                        if is_spark_dataframe
                        else y_train_all.iloc[indices_to_move]
                        if isinstance(y_train_all, (pd.Series, psSeries))
                        else y_train_all[indices_to_move]
                    )

                    # Add to val
                    X_val = concat(X_to_move, X_val)
                    y_val = concat(y_to_move, y_val) if data_is_df else np.concatenate([y_to_move, y_val])

                    # Remove from train (they are currently all in train)
                    if is_spark_dataframe:
                        train_mask = ~y_train.isin([label])
                        X_train = X_train[train_mask]
                        y_train = y_train[train_mask]
                    else:
                        train_mask = np.asarray(y_train) != label
                        if data_is_df:
                            X_train = X_train[train_mask]
                            y_train = y_train[train_mask]
                        else:
                            X_train = X_train[train_mask]
                            y_train = y_train[train_mask]

                    # Add remaining instances back to train
                    remaining_indices = label_indices[num_to_val:]
                    if len(remaining_indices) > 0:
                        X_remaining = (
                            iloc_pandas_on_spark(X_train_all, remaining_indices)
                            if is_spark_dataframe
                            else X_train_all.iloc[remaining_indices]
                            if data_is_df
                            else X_train_all[remaining_indices]
                        )
                        y_remaining = (
                            iloc_pandas_on_spark(y_train_all, remaining_indices)
                            if is_spark_dataframe
                            else y_train_all.iloc[remaining_indices]
                            if isinstance(y_train_all, (pd.Series, psSeries))
                            else y_train_all[remaining_indices]
                        )
                        X_train = concat(X_remaining, X_train)
                        y_train = concat(y_remaining, y_train) if data_is_df else np.concatenate([y_remaining, y_train])

                    # Handle sample_weight
                    if "sample_weight" in state.fit_kwargs:
                        sample_weight_source = (
                            state.sample_weight_all
                            if hasattr(state, "sample_weight_all")
                            else state.fit_kwargs.get("sample_weight")
                        )
                        if sample_weight_source is not None and max(indices_to_move) < len(sample_weight_source):
                            weights_to_move = (
                                sample_weight_source[indices_to_move]
                                if isinstance(sample_weight_source, np.ndarray)
                                else sample_weight_source.iloc[indices_to_move]
                            )
                            if hasattr(state, "weight_val") and state.weight_val is not None:
                                state.weight_val = concat(weights_to_move, state.weight_val)

                            if len(remaining_indices) > 0:
                                # Remove and re-add weights for train
                                if isinstance(state.fit_kwargs["sample_weight"], np.ndarray):
                                    state.fit_kwargs["sample_weight"] = state.fit_kwargs["sample_weight"][train_mask]
                                else:
                                    state.fit_kwargs["sample_weight"] = state.fit_kwargs["sample_weight"][train_mask]

                                if max(remaining_indices) < len(sample_weight_source):
                                    remaining_weights = (
                                        sample_weight_source[remaining_indices]
                                        if isinstance(sample_weight_source, np.ndarray)
                                        else sample_weight_source.iloc[remaining_indices]
                                    )
                                    state.fit_kwargs["sample_weight"] = concat(
                                        remaining_weights, state.fit_kwargs["sample_weight"]
                                    )

        return X_train, X_val, y_train, y_val

    @_spark_ansi_guard
    def prepare_data(
        self,
        state,
        X_train_all,
        y_train_all,
        auto_augment,
        eval_method,
        split_type,
        split_ratio,
        n_splits,
        data_is_df,
        sample_weight_full,
        allow_label_overlap=True,
    ) -> int:
        X_val, y_val = state.X_val, state.y_val
        if issparse(X_val):
            X_val = X_val.tocsr()
        if issparse(X_train_all):
            X_train_all = X_train_all.tocsr()
        is_spark_dataframe = isinstance(X_train_all, (psDataFrame, psSeries))
        self.is_spark_dataframe = is_spark_dataframe
        can_augment = (
            self.is_classification()
            and auto_augment
            and state.fit_kwargs.get("sample_weight")
            is None  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
            and split_type in ["stratified", "uniform"]
            and not self.is_token_classification()
        )
        disjoint_autofe = getattr(self, "_autofe_enabled", False) and self.is_classification()
        if disjoint_autofe:
            if X_val is None:
                _, counts = np.unique(y_train_all, return_counts=True)
                if np.any(counts < 2):
                    raise ValueError(
                        "AutoFE requires disjoint training and validation partitions. "
                        "A singleton class cannot appear in both without duplicating an observation."
                    )
            metadata = [state.fit_kwargs, *state.fit_kwargs_by_estimator.values()]
            if (
                can_augment
                and getattr(self, "_resampler", None) is None
                and state.groups is None
                and not any(
                    values.get("sample_weight") is not None or values.get("groups") is not None for values in metadata
                )
            ):
                self._resampler = _TrainingPartitionAugmenter()
        elif can_augment:
            X_train_all, y_train_all = _augment_rare_classes(X_train_all, y_train_all, data_is_df)
        state.sample_weight_all = sample_weight_full
        SHUFFLE_SPLIT_TYPES = ["uniform", "stratified"]
        if is_spark_dataframe:
            # no need to shuffle pyspark dataframe
            pass
        elif split_type in SHUFFLE_SPLIT_TYPES:
            if sample_weight_full is not None:
                X_train_all, y_train_all, state.sample_weight_all = shuffle(
                    X_train_all,
                    y_train_all,
                    sample_weight_full,
                    random_state=RANDOM_SEED,
                )
                if isinstance(state.sample_weight_all, pd.Series):
                    state.sample_weight_all = state.sample_weight_all.reset_index(drop=True)
                state.fit_kwargs[
                    "sample_weight"
                ] = (
                    state.sample_weight_all
                )  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
            else:
                X_train_all, y_train_all = shuffle(X_train_all, y_train_all, random_state=RANDOM_SEED)
            if data_is_df:
                X_train_all = X_train_all.reset_index(drop=True)
        if isinstance(y_train_all, pd.Series):
            y_train_all = y_train_all.reset_index(drop=True)

        X_train, y_train = X_train_all, y_train_all
        state.groups_all = state.groups
        if X_val is None and eval_method == "holdout":
            if split_type == "time":
                assert not self.is_ts_forecast(), "For a TS forecast task, this code should never be called"

                is_sample_weight = "sample_weight" in state.fit_kwargs
                if not is_spark_dataframe and is_sample_weight:
                    (
                        X_train,
                        X_val,
                        y_train,
                        y_val,
                        state.fit_kwargs[
                            "sample_weight"
                        ],  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
                        state.weight_val,
                    ) = train_test_split(
                        X_train_all,
                        y_train_all,
                        state.fit_kwargs[
                            "sample_weight"
                        ],  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
                        test_size=split_ratio,
                        shuffle=False,
                    )
                elif not is_spark_dataframe and not is_sample_weight:
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_train_all,
                        y_train_all,
                        test_size=split_ratio,
                        shuffle=False,
                    )
                elif is_spark_dataframe and is_sample_weight:
                    (
                        X_train,
                        X_val,
                        y_train,
                        y_val,
                        state.fit_kwargs[
                            "sample_weight"
                        ],  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
                        state.weight_val,
                    ) = self._split_pyspark(state, X_train_all, y_train_all, split_ratio)
                else:
                    X_train, X_val, y_train, y_val = self._split_pyspark(state, X_train_all, y_train_all, split_ratio)
            elif split_type == "group":
                gss = GroupShuffleSplit(n_splits=1, test_size=split_ratio, random_state=RANDOM_SEED)
                for train_idx, val_idx in gss.split(X_train_all, y_train_all, state.groups_all):
                    if data_is_df:
                        X_train = X_train_all.iloc[train_idx]
                        X_val = X_train_all.iloc[val_idx]
                    else:
                        X_train, X_val = X_train_all[train_idx], X_train_all[val_idx]
                    y_train, y_val = y_train_all[train_idx], y_train_all[val_idx]
                    state.groups = state.groups_all[train_idx]
                    state.groups_val = state.groups_all[val_idx]
                    if "sample_weight" in state.fit_kwargs:
                        # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
                        weight = state.fit_kwargs["sample_weight"]
                        if weight is None:
                            pass
                        elif isinstance(weight, pd.Series):
                            state.fit_kwargs["sample_weight"] = weight.iloc[train_idx]
                            state.weight_val = weight.iloc[val_idx]
                        else:
                            # train_idx/val_idx are ndarrays from GroupShuffleSplit, so a plain
                            # list or tuple weight needs converting before it supports fancy indexing
                            weight = np.asarray(weight)
                            state.fit_kwargs["sample_weight"] = weight[train_idx]
                            state.weight_val = weight[val_idx]
            elif self.is_classification():
                if getattr(self, "_resampler", None) is not None:
                    _, counts = np.unique(y_train_all, return_counts=True)
                    if np.any(counts < 2):
                        raise ValueError(
                            "Resampling requires disjoint holdout partitions with at least two "
                            "examples per class. A singleton class cannot appear in both "
                            "training and validation without duplicating a row."
                        )
                    allow_label_overlap = False
                # for classification, make sure the labels are complete in both
                # training and validation data
                stratify = y_train_all if split_type == "stratified" else None
                X_train, X_val, y_train, y_val = self._train_test_split(
                    state, X_train_all, y_train_all, split_ratio=split_ratio, stratify=stratify
                )

                # Handle missing labels using the appropriate strategy
                if disjoint_autofe:
                    labels = set(np.unique(y_train_all))
                    if labels != set(np.unique(y_train)) or labels != set(np.unique(y_val)):
                        raise ValueError(
                            "AutoFE requires disjoint partitions with every class represented. "
                            "Use a stratified split or provide suitable validation data."
                        )
                elif allow_label_overlap:
                    # Fast version: adds first instance to set with missing label (may create overlap)
                    X_train, X_val, y_train, y_val = self._handle_missing_labels_fast(
                        state,
                        X_train,
                        X_val,
                        y_train,
                        y_val,
                        X_train_all,
                        y_train_all,
                        is_spark_dataframe,
                        data_is_df,
                    )
                else:
                    # Precise version: avoids overlap when possible (slower)
                    X_train, X_val, y_train, y_val = self._handle_missing_labels_no_overlap(
                        state,
                        X_train,
                        X_val,
                        y_train,
                        y_val,
                        X_train_all,
                        y_train_all,
                        is_spark_dataframe,
                        data_is_df,
                        split_ratio,
                    )

                if isinstance(y_train, (psDataFrame, pd.DataFrame)) and y_train.shape[1] == 1:
                    y_train = y_train[y_train.columns[0]]
                    y_val = y_val[y_val.columns[0]]
                    # Only set name if y_train_all is a Series (not a DataFrame)
                    if isinstance(y_train_all, (pd.Series, psSeries)):
                        y_train.name = y_val.name = y_train_all.name

            elif self.is_regression():
                X_train, X_val, y_train, y_val = self._train_test_split(
                    state, X_train_all, y_train_all, split_ratio=split_ratio
                )
        self._autofe_classes = set(np.unique(y_train_all)) if disjoint_autofe else None
        self._resampler_classes = None
        if self.is_classification() and getattr(self, "_resampler", None) is not None:
            if self._autofe_classes is not None:
                self._resampler_classes = self._autofe_classes
            else:
                _, labels = len_labels(y_train_all, return_labels=True)
                self._resampler_classes = labels.to_numpy() if isinstance(labels, psSeries) else labels
        if disjoint_autofe and eval_method == "holdout":
            if self._autofe_classes != set(np.unique(y_train)):
                raise ValueError(
                    "AutoFE requires every class to be represented in training. "
                    "Use a stratified split or provide suitable validation data."
                )
        state.data_size = X_train.shape
        state.data_size_full = len(y_train_all)
        state.X_train, state.y_train = X_train, y_train
        state.X_val, state.y_val = X_val, y_val
        state.X_train_all = X_train_all
        state.y_train_all = y_train_all
        y_train_all_size = y_train_all.size
        if eval_method == "holdout":
            state.kf = None
            return
        if split_type == "group":
            # logger.info("Using GroupKFold")
            assert len(state.groups_all) == y_train_all_size, "the length of groups must match the number of examples"
            assert (
                len_labels(state.groups_all) >= n_splits
            ), "the number of groups must be equal or larger than n_splits"
            state.kf = GroupKFold(n_splits)
        elif split_type == "stratified":
            # logger.info("Using StratifiedKFold")
            assert y_train_all_size >= n_splits, (
                f"{n_splits}-fold cross validation" f" requires input data with at least {n_splits} examples."
            )
            assert y_train_all_size >= 2 * n_splits, (
                f"{n_splits}-fold cross validation with metric=r2 "
                f"requires input data with at least {n_splits*2} examples."
            )
            state.kf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=1, random_state=RANDOM_SEED)
        elif split_type == "time":
            # logger.info("Using TimeSeriesSplit")
            if self.is_ts_forecast() and not self.is_ts_forecastpanel():
                period = state.fit_kwargs[
                    "period"
                ]  # NOTE: _prepare_data is before kwargs is updated to fit_kwargs_by_estimator
                if period * (n_splits + 1) > y_train_all_size:
                    n_splits = int(y_train_all_size / period - 1)
                    assert n_splits >= 2, (
                        f"cross validation for forecasting period={period}"
                        f" requires input data with at least {3 * period} examples."
                    )
                    logger.info(f"Using nsplits={n_splits} due to data size limit.")
                state.kf = TimeSeriesSplit(n_splits=n_splits, test_size=period)
            elif self.is_ts_forecastpanel():
                n_groups = len(X_train.groupby(state.fit_kwargs.get("group_ids")).size())
                period = state.fit_kwargs.get("period")
                state.kf = TimeSeriesSplit(n_splits=n_splits, test_size=period * n_groups)
            else:
                state.kf = TimeSeriesSplit(n_splits=n_splits)
            # state.kf = TimeSeriesSplit(n_splits=n_splits)
        elif isinstance(split_type, str):
            # logger.info("Using RepeatedKFold")
            state.kf = RepeatedKFold(n_splits=n_splits, n_repeats=1, random_state=RANDOM_SEED)
        else:
            # logger.info("Using splitter object")
            state.kf = split_type
        if isinstance(state.kf, (GroupKFold, StratifiedGroupKFold)):
            # self._split_type is either "group", a GroupKFold object, or a StratifiedGroupKFold object
            state.kf.groups = state.groups_all

    def decide_split_type(
        self,
        split_type,
        y_train_all,
        fit_kwargs,
        groups=None,
    ) -> str:
        assert not self.is_ts_forecast(), "This function should never be called as part of a time-series task."
        if self.name == "classification":
            self.name = get_classification_objective(len_labels(y_train_all))
        if not isinstance(split_type, str):
            assert hasattr(split_type, "split") and hasattr(
                split_type, "get_n_splits"
            ), "split_type must be a string or a splitter object with split and get_n_splits methods."
            assert (
                not isinstance(split_type, GroupKFold) or groups is not None
            ), "GroupKFold requires groups to be provided."
            return split_type

        elif self.is_classification():
            assert split_type in ["auto", "stratified", "uniform", "time", "group"]
            return split_type if split_type != "auto" else groups is None and "stratified" or "group"

        elif self.is_regression():
            assert split_type in ["auto", "uniform", "time", "group"]
            return split_type if split_type != "auto" else "uniform"

        elif self.is_rank():
            assert groups is not None, "groups must be specified for ranking task."
            assert split_type in ["auto", "group"]
            return "group"

        elif self.is_nlg():
            assert split_type in ["auto", "uniform", "time", "group"]
            return split_type if split_type != "auto" else "uniform"

    def preprocess(self, X, transformer=None):
        if isinstance(X, List):
            try:
                if isinstance(X[0], List):
                    X = [x for x in zip(*X)]
                X = pd.DataFrame(
                    dict(
                        [
                            (transformer._str_columns[idx], X[idx])
                            if isinstance(X[0], List)
                            else (transformer._str_columns[idx], [X[idx]])
                            for idx in range(len(X))
                        ]
                    )
                )
            except IndexError:
                raise IndexError("Test data contains more columns than training data, exiting")
        elif isinstance(X, int):
            return X
        elif isinstance(X, psDataFrame):
            return X
        elif issparse(X):
            X = X.tocsr()
        if self.is_ts_forecast():
            X = pd.DataFrame(X)
        if transformer:
            X = transformer.transform(X)
        return X

    def evaluate_model_CV(
        self,
        config: dict,
        estimator: EstimatorSubclass,
        X_train_all,
        y_train_all,
        budget,
        kf,
        eval_metric,
        best_val_loss,
        cv_score_agg_func=None,
        log_training_metric=False,
        fit_kwargs: Optional[dict] = None,
        free_mem_ratio=0,
    ):
        if fit_kwargs is None:
            fit_kwargs = {}
        if cv_score_agg_func is None:
            cv_score_agg_func = default_cv_score_agg_func
        val_loss_folds = []
        log_metric_folds = []
        metric = None
        train_time = pred_time = 0
        total_fold_num = 0
        n = kf.get_n_splits()
        rng = np.random.RandomState(2020)
        budget_per_train = budget and budget / n
        groups = None
        if self.is_classification():
            labels = _, labels = len_labels(y_train_all, return_labels=True)
        else:
            labels = fit_kwargs.get("label_list")  # pass the label list on to compute the evaluation metric
        if "sample_weight" in fit_kwargs:
            weight = fit_kwargs["sample_weight"]
            weight_val = None
        else:
            weight = weight_val = None

        is_spark_dataframe = isinstance(X_train_all, (psDataFrame, psSeries))
        if is_spark_dataframe:
            dataframe = X_train_all.join(y_train_all)
            if weight is not None:
                dataframe = dataframe.join(weight)
            if isinstance(kf, (GroupKFold, StratifiedGroupKFold)):
                groups = kf.groups
                dataframe = dataframe.join(groups)
            kf = spark_kFold(dataframe, nFolds=n, foldCol=groups.name if groups is not None else "")
            shuffle = False
        else:
            X_train_split, y_train_split = X_train_all, y_train_all
            shuffle = getattr(kf, "shuffle", not self.is_ts_forecast())
            if isinstance(kf, RepeatedStratifiedKFold):
                kf = kf.split(X_train_split, y_train_split)
            elif isinstance(kf, (GroupKFold, StratifiedGroupKFold)):
                groups = kf.groups
                kf = kf.split(X_train_split, y_train_split, groups)
                shuffle = False
            elif isinstance(kf, TimeSeriesSplit):
                kf = kf.split(X_train_split, y_train_split)
            else:
                try:
                    kf = kf.split(X_train_split)
                except TypeError:
                    kf = kf.split(X_train_split, y_train_split)

        for train_index, val_index in kf:
            if shuffle:
                train_index = rng.permutation(train_index)
            if is_spark_dataframe:
                # cache data to increase compute speed
                X_train = train_index.spark.cache()
                X_val = val_index.spark.cache()
                y_train = X_train.pop(y_train_all.name)
                y_val = X_val.pop(y_train_all.name)
                if weight is not None:
                    weight_val = X_val.pop(weight.name)
                    fit_kwargs["sample_weight"] = X_train.pop(weight.name)
                groups_val = None
            elif isinstance(X_train_all, pd.DataFrame):
                X_train = X_train_split.iloc[train_index]
                X_val = X_train_split.iloc[val_index]
            else:
                X_train, X_val = X_train_split[train_index], X_train_split[val_index]
            if not is_spark_dataframe:
                y_train, y_val = y_train_split[train_index], y_train_split[val_index]
                if weight is not None:
                    fit_kwargs["sample_weight"] = (
                        weight[train_index] if isinstance(weight, np.ndarray) else weight.iloc[train_index]
                    )
                    weight_val = weight[val_index] if isinstance(weight, np.ndarray) else weight.iloc[val_index]
                if groups is not None:
                    fit_kwargs["groups"] = (
                        groups[train_index] if isinstance(groups, np.ndarray) else groups.iloc[train_index]
                    )
                    groups_val = groups[val_index] if isinstance(groups, np.ndarray) else groups.iloc[val_index]
                else:
                    groups_val = None

            estimator.cleanup()
            val_loss_i, metric_i, train_time_i, pred_time_i = get_val_loss(
                config,
                estimator,
                X_train,
                y_train,
                X_val,
                y_val,
                weight_val,
                groups_val,
                eval_metric,
                self,
                labels,
                budget_per_train,
                log_training_metric=log_training_metric,
                fit_kwargs=fit_kwargs,
                free_mem_ratio=free_mem_ratio,
            )
            if isinstance(metric_i, dict) and "intermediate_results" in metric_i.keys():
                del metric_i["intermediate_results"]
            if weight is not None:
                fit_kwargs["sample_weight"] = weight
            total_fold_num += 1
            val_loss_folds.append(val_loss_i)
            log_metric_folds.append(metric_i)
            train_time += train_time_i
            pred_time += pred_time_i
            if is_spark_dataframe:
                X_train.spark.unpersist()  # uncache data to free memory
                X_val.spark.unpersist()  # uncache data to free memory
        val_loss, metric = cv_score_agg_func(val_loss_folds, log_metric_folds)
        n = total_fold_num
        pred_time /= n
        return val_loss, metric, train_time, pred_time

    def default_estimator_list(self, estimator_list: List[str], is_spark_dataframe: bool = False) -> List[str]:
        if "auto" != estimator_list:
            n_estimators = len(estimator_list)
            if is_spark_dataframe:
                # For spark dataframe, only estimators ending with '_spark' are supported
                estimator_list = [est for est in estimator_list if est.endswith("_spark")]
                if len(estimator_list) == 0:
                    raise ValueError(
                        "Spark dataframes only support estimator names ending with `_spark`. Non-supported "
                        "estimators are removed. No estimator is left."
                    )
                elif n_estimators != len(estimator_list):
                    logger.warning(
                        "Spark dataframes only support estimator names ending with `_spark`. Non-supported "
                        "estimators are removed."
                    )
            else:
                # For non-spark dataframe, only estimators not ending with '_spark' are supported
                estimator_list = [est for est in estimator_list if not est.endswith("_spark")]
                if len(estimator_list) == 0:
                    raise ValueError(
                        "Non-spark dataframes only support estimator names not ending with `_spark`. Non-supported "
                        "estimators are removed. No estimator is left."
                    )
                elif n_estimators != len(estimator_list):
                    logger.warning(
                        "Non-spark dataframes only support estimator names not ending with `_spark`. Non-supported "
                        "estimators are removed."
                    )
            return estimator_list
        if self.is_rank():
            estimator_list = ["lgbm", "xgboost", "xgb_limitdepth", "lgbm_spark"]
        elif self.is_nlp():
            estimator_list = ["transformer"]
        elif self.is_ts_forecastpanel():
            estimator_list = ["tft"]
        else:
            estimator_list = [
                "lgbm",
                "rf",
                "xgboost",
                "extra_tree",
                "xgb_limitdepth",
                "lgbm_spark",
                "rf_spark",
                "sgd",
            ]
            try:
                import catboost

                estimator_list += ["catboost"]
            except ImportError:
                pass

            # if self.is_ts_forecast():
            #     # catboost is removed because it has a `name` parameter, making it incompatible with hcrystalball
            #     if "catboost" in estimator_list:
            #         estimator_list.remove("catboost")
            #     if self.is_ts_forecastregression():
            #         try:
            #             import prophet
            #
            #             estimator_list += [
            #                 "prophet",
            #                 "arima",
            #                 "sarimax",
            #                 "holt-winters",
            #             ]
            #         except ImportError:
            #             estimator_list += ["arima", "sarimax", "holt-winters"]
            if not self.is_regression():
                estimator_list += ["lrl1"]

        estimator_list = [
            est
            for est in estimator_list
            if (est.endswith("_spark") if is_spark_dataframe else not est.endswith("_spark"))
        ]
        return estimator_list

    def default_metric(self, metric: str) -> str:
        if "auto" != metric:
            return metric

        if self.is_nlp():
            from flaml.automl.nlp.utils import load_default_huggingface_metric_for_task

            return load_default_huggingface_metric_for_task(self.name)
        elif self.is_binary():
            return "roc_auc"
        elif self.is_multiclass():
            return "log_loss"
        elif self.is_ts_forecast():
            return "mape"
        elif self.is_rank():
            return "ndcg"
        else:
            return "r2"

    @staticmethod
    def prepare_sample_train_data(automlstate, sample_size):
        sampled = automlstate.prepare_sample_train_data(sample_size)
        expected_classes = getattr(automlstate.task, "_autofe_classes", None)
        if expected_classes is not None and sample_size < automlstate.data_size[0]:
            if set(np.unique(sampled[1])) != expected_classes:
                raise ValueError(
                    "AutoFE requires every class to be represented in sampled training data. "
                    "Increase min_sample_size or disable sampling."
                )
        return sampled
