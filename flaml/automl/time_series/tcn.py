# This file is adapted from
# https://github.com/locuslab/TCN/blob/master/TCN/tcn.py
# https://github.com/locuslab/TCN/blob/master/TCN/adding_problem/add_test.py

import datetime
import logging
import math
import time

import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.nn.utils import weight_norm
from torch.utils.data import DataLoader, TensorDataset

from flaml import tune
from flaml.automl.data import add_time_idx_col
from flaml.automl.logger import logger, logger_formatter
from flaml.automl.time_series.ts_data import TimeSeriesDataset
from flaml.automl.time_series.ts_model import TimeSeriesEstimator


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.conv1 = weight_norm(
            nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation)
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1, self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNForecaster(nn.Module):
    def __init__(
        self,
        input_feature_num,
        num_outputs,
        num_channels,
        kernel_size=2,
        dropout=0.2,
    ):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2**i
            in_channels = input_feature_num if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [
                TemporalBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride=1,
                    dilation=dilation_size,
                    padding=(kernel_size - 1) * dilation_size,
                    dropout=dropout,
                )
            ]

        self.network = nn.Sequential(*layers)
        self.linear = nn.Linear(num_channels[-1], num_outputs)

    def forward(self, x):
        y1 = self.network(x)
        return self.linear(y1[:, :, -1])


class TCNForecasterLightningModule(pl.LightningModule):
    def __init__(self, model: TCNForecaster, learning_rate: float = 1e-3):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.loss_fn = nn.MSELoss()

    def forward(self, x):
        return self.model(x)

    def step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = self.loss_fn(y_hat, y)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self.step(batch, batch_idx)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.step(batch, batch_idx)
        self.log("val_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


class DataframeDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe, target_column, features_columns, sequence_length, train=True):
        self.data = torch.tensor(dataframe[features_columns].to_numpy(), dtype=torch.float)
        self.sequence_length = sequence_length
        if train:
            self.labels = torch.tensor(dataframe[target_column].to_numpy(), dtype=torch.float)
        self.is_train = train

    def __len__(self):
        return len(self.data) - self.sequence_length + 1

    def __getitem__(self, idx):
        data = self.data[idx : idx + self.sequence_length]
        data = data.permute(1, 0)
        if self.is_train:
            label = self.labels[idx : idx + self.sequence_length]
            return data, label
        else:
            return data


class TCNEstimator(TimeSeriesEstimator):
    """The class for tuning TCN Forecaster"""

    @classmethod
    def search_space(cls, data, task, pred_horizon, **params):
        space = {
            "num_levels": {
                "domain": tune.randint(lower=4, upper=20),  # hidden = 2^num_hidden
                "init_value": 4,
            },
            "num_hidden": {
                "domain": tune.randint(lower=4, upper=8),  # hidden = 2^num_hidden
                "init_value": 5,
            },
            "kernel_size": {
                "domain": tune.choice([2, 3, 5, 7]),  # common choices for kernel size
                "init_value": 3,
            },
            "dropout": {
                "domain": tune.uniform(lower=0.0, upper=0.5),  # standard range for dropout
                "init_value": 0.1,
            },
            "learning_rate": {
                "domain": tune.loguniform(lower=1e-4, upper=1e-1),  # typical range for learning rate
                "init_value": 1e-3,
            },
        }
        return space

    def __init__(self, task="ts_forecast", n_jobs=1, **params):
        super().__init__(task, **params)
        logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

    def fit(self, X_train: TimeSeriesDataset, y_train=None, budget=None, **kwargs):
        """Fit the TCN forecaster.

        Keyword Args:
            period: Forecast horizon / sequence length.
            max_epochs: Maximum training epochs.
            batch_size: Training batch size.
            holdout_validation: Only relevant when the dataset has no
                usable labeled validation partition. By default the
                returned model trains on the full history, including
                the newest observations, and the most recent window is
                reused only to monitor ``val_loss`` for early stopping.
                Set this to ``True`` to instead exclude that window
                from training so early stopping is out-of-sample; the
                returned model then has not seen the newest window,
                and the history must hold at least two full sequences.
            is_retrain: Internal AutoML retraining flag; refits on the
                full history without early stopping.
        """
        start_time = time.time()
        if budget is not None and math.isfinite(budget):
            deltabudget = datetime.timedelta(seconds=budget)
        else:
            deltabudget = None
        # Enrichment runs before the base fit here, so capture the original
        # user regressors first; otherwise generated calendar/Fourier
        # columns would be recorded as user-owned and timestamp-only
        # prediction frames would be rejected as missing regressors.
        original_regressors = list(X_train.regressors)
        self.user_regressors = original_regressors
        # Reserve the current target, not a previous fit's, during
        # enrichment (the base fit that sets it runs afterwards).
        self.target_names = X_train.target_names
        self.time_col = X_train.time_col
        # TCN consumes only known-real features (plus generated derivatives
        # of datetime columns); select those required inputs before
        # enrichment so unused integer/string covariates are not required
        # in the validation partition. All original names stay reserved
        # against generated-name collisions via ``user_regressors``.
        known_reals = set(X_train.time_varying_known_reals or [])
        self.regressors = [
            name
            for name in original_regressors
            if name in known_reals
            or (name in X_train.train_data.columns and pd.api.types.is_datetime64_any_dtype(X_train.train_data[name]))
        ]
        # Decide up front whether the test partition will actually supply
        # labeled validation. When it will not (empty, unlabeled, or
        # shorter than the horizon), validation falls back to the most
        # recent training window below, so the test frame's regressors
        # must not be validated here -- that check belongs to predict(),
        # where the frame really is the prediction input. A target column whose
        # labels are all missing is an unlabeled prediction frame, not
        # validation data; partially missing labels are rejected instead
        # of sending NaNs into the validation loss.
        self.horizon = kwargs.get("period", 1)
        test_data = X_train.test_data
        target_col = X_train.target_names[0]
        missing_labels = 0
        if test_data is not None and not test_data.empty and target_col in test_data.columns:
            missing_labels = int(test_data[target_col].isna().sum())
            if 0 < missing_labels < len(test_data) and len(test_data) >= self.horizon:
                raise ValueError(
                    f"Validation data has {missing_labels} missing label(s) in target "
                    f"column {target_col!r}; provide complete validation labels or "
                    "omit the target column to validate on the most recent training window."
                )
        usable_validation = (
            test_data is not None
            and not test_data.empty
            and target_col in test_data.columns
            and len(test_data) >= self.horizon
            and missing_labels == 0
        )
        X_train = self.enrich(X_train, fresh_fit=True, validate_prediction=usable_validation)
        super().fit(X_train, y_train, budget, **kwargs)
        if not usable_validation:
            # The test partition was not labeled validation (empty, an
            # unlabeled future frame, or shorter than the horizon) and
            # validation fell back to the training window below. The
            # base fit still set end_date to that partition's last
            # timestamp, so predict(n) would build its forward frame
            # after the supplied future frame instead of immediately
            # after the training history. Reset the prediction
            # boundary to the last training timestamp.
            self.end_date = self.train_end_date
        self.user_regressors = original_regressors

        self.batch_size = kwargs.get("batch_size", 64)
        self.feature_cols = X_train.time_varying_known_reals
        # TCN consumes only known-real features; record exactly those (plus
        # original datetime columns, whose generated derivatives are
        # consumed and which must be supplied to regenerate them) so unused
        # integer/string covariates are not required at prediction time.
        # All original names stay reserved via ``user_regressors``.
        datetime_sources = [
            name
            for name in original_regressors
            if name in X_train.train_data.columns
            and pd.api.types.is_datetime64_any_dtype(X_train.train_data[name])
            and name not in self.feature_cols
        ]
        self.regressors = list(self.feature_cols) + datetime_sources
        self.target_col = X_train.target_names[0]

        if len(X_train.train_data) < self.horizon:
            raise ValueError(
                f"TCN requires at least {self.horizon} training rows to form one "
                f"sequence of length period={self.horizon}, got {len(X_train.train_data)}."
            )
        if usable_validation:
            train_frame = X_train.train_data
            val_frame = X_train.test_data
        elif kwargs.get("is_retrain", False):
            # AutoML's final retraining clears the test partition and
            # refits the selected config on the full history. Holding out
            # the newest window here would return a model that never saw
            # the latest observations (and would reject histories shorter
            # than twice the horizon); config selection already used the
            # holdout during search, so train on everything for the
            # configured number of epochs, without early stopping.
            train_frame = X_train.train_data
            val_frame = None
        else:
            # No usable labeled validation partition: the test frame is
            # empty, an unlabeled prediction frame (timestamps and
            # regressors only, or a target column with all labels missing,
            # which must not be read as validation data), or shorter than
            # the forecast horizon. The most recent training rows serve
            # as the validation window, sized to at least the horizon so
            # the dataset holds at least one full sequence (a plain 20%
            # split of 120 rows is 24 rows, shorter than period=30).
            #
            # By default that window stays in training: a direct fit
            # must return a model that has seen the newest observations
            # (and histories shorter than twice the horizon must still
            # fit), so the window only monitors val_loss for early
            # stopping. Callers who prefer out-of-sample early stopping
            # can opt in with holdout_validation=True, which excludes
            # the window from training and therefore needs at least one
            # full sequence on each side of the split.
            n_train = len(X_train.train_data)
            val_size = min(max(math.ceil(0.2 * n_train), self.horizon), n_train)
            val_frame = X_train.train_data.iloc[-val_size:]
            if kwargs.get("holdout_validation", False):
                if n_train - val_size < self.horizon:
                    raise ValueError(
                        f"TCN requires at least {2 * self.horizon} training rows to hold out a "
                        f"validation window of length period={self.horizon} when no labeled "
                        f"validation data is provided, got {n_train}. Provide labeled "
                        "validation data, a longer history, a smaller period, or "
                        "holdout_validation=False to train on the full history."
                    )
                train_frame = X_train.train_data.iloc[:-val_size]
            else:
                train_frame = X_train.train_data
        train_dataset = DataframeDataset(
            train_frame,
            self.target_col,
            self.feature_cols,
            self.horizon,
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=False)
        val_loader = None
        if val_frame is not None:
            val_dataset = DataframeDataset(
                val_frame,
                self.target_col,
                self.feature_cols,
                self.horizon,
            )
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        model = TCNForecaster(
            len(self.feature_cols),
            self.horizon,
            [2 ** self.params["num_hidden"]] * self.params["num_levels"],
            self.params["kernel_size"],
            self.params["dropout"],
        )

        pl_module = TCNForecasterLightningModule(model, self.params["learning_rate"])

        # Training loop
        # gpus is deprecated in v1.7 and removed in v2.0
        # accelerator="auto" can cast all condition.
        callbacks = [LearningRateMonitor()]
        if val_loader is not None:
            callbacks.insert(
                0, EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=10, verbose=False, mode="min")
            )
        trainer = pl.Trainer(
            max_epochs=kwargs.get("max_epochs", 10),
            accelerator="auto",
            callbacks=callbacks,
            logger=TensorBoardLogger(kwargs.get("log_dir", "logs/lightning_logs")),  # logging results to a tensorboard
            max_time=deltabudget,
            enable_model_summary=False,
            enable_progress_bar=False,
        )
        trainer.fit(
            pl_module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )
        best_model = trainer.model
        self._model = best_model
        train_time = time.time() - start_time
        return train_time

    def predict(self, X):
        X = self.enrich(X)
        if isinstance(X, TimeSeriesDataset):
            # Use X_train if X_val is empty (e.g., when computing training metrics)
            df = X.X_val if len(X.test_data) > 0 else X.X_train
        else:
            df = X
        dataset = DataframeDataset(
            df,
            self.target_col,
            self.feature_cols,
            self.horizon,
            train=False,
        )
        data_loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        self._model.eval()
        raw_preds = []
        for batch_x in data_loader:
            raw_pred = self._model(batch_x)
            raw_preds.append(raw_pred)
        raw_preds = torch.cat(raw_preds, dim=0)
        preds = pd.Series(raw_preds.detach().numpy().ravel())
        return preds
