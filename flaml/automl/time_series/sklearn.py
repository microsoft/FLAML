try:
    import pandas as pd
    from pandas import DataFrame, Series, to_datetime
except ImportError:

    class PD:
        pass

    pd = PD()
    pd.DataFrame = None
    pd.Series = None
    DataFrame = Series = None

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def make_lag_features(X: pd.DataFrame, y: pd.Series, lags: int):
    """Transform input data X, y into autoregressive form by creating `lags` columns.

    This function is called automatically by FLAML during the training process
    to convert time series data into a format suitable for sklearn-based regression
    models (e.g., lgbm, rf, xgboost). Users do NOT need to manually call this function
    or create lagged features themselves.

    Parameters
    ----------
    X : pandas.DataFrame
        Input feature DataFrame, which may contain temporal features and/or exogenous variables.

    y : array_like, (1d)
        Target vector (time series values to forecast).

    lags : int
        Number of lagged time steps to use as features.

    Returns
    -------
    pandas.DataFrame
        Shifted dataframe with `lags` columns for each original feature.
        The target variable y is also lagged to prevent data leakage
        (i.e., we use y(t-1), y(t-2), ..., y(t-lags) to predict y(t)).
    """
    lag_features = []

    # make sure we show y's _previous_ value to exclude data leaks
    X = X.reset_index(drop=True)
    X["lag_" + y.name] = y.shift(1).values

    X_lag = X.copy()
    for i in range(0, lags):
        X_lag.columns = [f"{c}_lag_{i}" for c in X.columns]
        lag_features.append(X_lag)
        X_lag = X_lag.shift(1)

    X_lags = pd.concat(lag_features, axis=1)
    X_out = X_lags.dropna().reset_index(drop=True)
    assert len(X_out) + lags == len(X)
    return X_out


def _add_target_regressors(features, X: pd.DataFrame):
    """Append the regressors X of the forecast rows to the lag features (a DataFrame, or an array after PCA)."""
    if isinstance(features, pd.DataFrame):
        X = X.set_axis([f"{c}_target" for c in X.columns], axis=1)
        return pd.concat([features.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    return np.hstack([features, X.to_numpy(dtype=float)])


class SklearnWrapper:
    """Wrapper class for using sklearn-based models for time series forecasting.

    This wrapper automatically handles the transformation of time series data into
    a supervised learning format by creating lagged features. It trains separate
    models for each step in the forecast horizon. Each model also uses the regressors
    of the step it forecasts, which are known in advance.

    Users typically don't interact with this class directly - it's used internally
    by FLAML when sklearn-based estimators (lgbm, rf, xgboost, etc.) are selected
    for time series forecasting tasks.
    """

    # Models saved by older versions were fit without the regressors of the forecast step.
    _target_regressors = False

    def __init__(
        self,
        model_class: type,
        horizon: int,
        lags: int,
        init_params: dict = None,
        fit_params: dict = None,
        pca_features: bool = False,
    ):
        init_params = init_params if init_params else {}
        self.fit_params = fit_params if fit_params else {}
        self.lags = lags
        self.horizon = horizon
        # TODO: use multiregression where available
        self.models = [model_class(**init_params) for _ in range(horizon)]
        self.pca_features = pca_features
        if self.pca_features:
            self.norm = StandardScaler()
            self.pca = None

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        if "is_retrain" in kwargs:
            kwargs.pop("is_retrain")
        self._X = X
        self._y = y
        self._target_regressors = True

        fit_params = {**self.fit_params, **kwargs}
        X_feat = make_lag_features(X, y, self.lags)
        if self.pca_features:
            X_trans = self.norm.fit_transform(X_feat)
            self.pca = PCA(svd_solver="full", n_components=1 - 1e-6)
            X_trans = self.pca.fit_transform(X_trans)
        else:
            X_trans = X_feat

        for i, model in enumerate(self.models):
            offset = i + self.lags
            X_step = X_trans[: max(len(X) - offset, 0)]
            if i > 0:  # the lag features already hold the regressors of the first step
                X_step = _add_target_regressors(X_step, X.iloc[offset:])
            if len(X) - offset > 2:
                # series with length 2 will meet All features are either constant or ignored.
                # TODO: see why the non-constant features are ignored. Selector?
                model.fit(X_step, y[offset:], **fit_params)
            elif len(X) > offset and "catboost" not in str(model).lower():
                model.fit(X_step, y[offset:], **fit_params)
            else:
                print("[INFO]: Length of data should longer than period + lags.")
        return self

    def predict(self, X, X_train=None, y_train=None):
        if X_train is None:
            X_train = self._X
        if y_train is None:
            y_train = self._y

        # Each block needs only the previous lags and the next row's regressors.
        # Roll the forecast forward without allocating a call frame per horizon.
        Xall = pd.concat([X_train.tail(self.lags), X], ignore_index=True)
        history = y_train.tail(self.lags).tolist()
        predictions = []
        for start in range(0, len(X), self.horizon):
            window = Xall.iloc[start : start + self.lags + 1]
            # make_lag_features shifts the target by one row before using it.
            target = pd.Series(history + [None], name=self._y.name)
            features = make_lag_features(window, target, self.lags)
            if self.pca_features:
                features = self.pca.transform(self.norm.transform(features))

            block = []
            for i, model in enumerate(self.models[: len(X) - start]):
                step_features = features
                if i > 0 and self._target_regressors:
                    step_features = _add_target_regressors(features, X.iloc[start + i : start + i + 1])
                block.append(model.predict(step_features)[0])
            predictions.extend(block)
            history = (history + block)[-self.lags :]

        return pd.Series(predictions[: len(X)], index=X.index, dtype=None if predictions else float)

    # TODO: fix
    # @staticmethod
    # def _adjust_holidays(X):
    #     """Transform 'holiday' columns to binary feature.
    #
    #     Parameters
    #     ----------
    #     X : pandas.DataFrame
    #         Input features with 'holiday' column.
    #
    #     Returns
    #     -------
    #     pandas.DataFrame
    #         Holiday feature in numeric form
    #     """
    #     return X.assign(
    #         **{col: X[col] != "" for col in X.filter(like="_holiday_").columns}
    #     )
