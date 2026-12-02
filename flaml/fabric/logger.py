import logging
import re
from threading import RLock

from flaml.fabric import is_fabric_runtime
from flaml.version import __version__

_KUSTO_TABLE_NAME = "SynapseMLLogs"
_BUILTIN_LEARNERS = {
    "aft_spark",
    "arima",
    "avg",
    "catboost",
    "enet",
    "ets",
    "extra_tree",
    "gbt_spark",
    "glr_spark",
    "histgb",
    "holt-winters",
    "kneighbor",
    "lassolars",
    "lgbm",
    "lgbm_spark",
    "lr_spark",
    "lrl1",
    "lrl2",
    "naive",
    "nb_spark",
    "orbit",
    "prophet",
    "rf",
    "rf_spark",
    "sarimax",
    "savg",
    "sgd",
    "snaive",
    "svc",
    "svc_spark",
    "tcn",
    "tft",
    "transformer",
    "transformer_ms",
    "xgb_limitdepth",
    "xgboost",
}


def _safe_log_value(value, allowed=(), redacted="[redacted]"):
    if value is None or type(value) in (bool, int, float):
        return value
    return value if type(value) is str and value in allowed else redacted


def _safe_log_learner(value):
    return _safe_log_value(value, _BUILTIN_LEARNERS, "custom_learner")


def _safe_log_type(value):
    cls = type(value)
    if cls.__module__ == "builtins":
        return f"<class '{cls.__qualname__}'>"
    if cls.__module__.split(".")[0] in {"numpy", "pandas", "scipy", "pyspark"}:
        return f"<class '{cls.__module__}.{cls.__qualname__}'>"
    return "<class 'custom'>"


def _safe_log_extra_tag(extra_tag):
    sid = extra_tag.get("extra_tag.sid") if type(extra_tag) is dict else None
    if type(sid) is str and re.fullmatch(rf"flaml_{re.escape(__version__)}_[0-9]+_[0-9]{{4}}", sid):
        return {"extra_tag.sid": sid}
    return None if extra_tag is None else {}


def _safe_log_run_id(value):
    return value if type(value) is str and re.fullmatch(r"[0-9a-f]{32}", value) else "[redacted]"


def _safe_log_task(value):
    if type(value) is not str:
        return "[redacted]"
    if value.startswith("record_state-model_"):
        return f"record_state-model_{_safe_log_learner(value[len('record_state-model_'):])}"
    if re.fullmatch(
        r"iter_[0-9]+_(?:log_info_to_run|log_automl_configurations)"
        r"|run_[0-9a-f]{32}_requirements_updated"
        r"|log_automl_(?:copy_mlflow_run|log_automl_configurations)",
        value,
    ):
        return value
    return "[redacted]"


class KustoLogger:
    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def exception(self, *args, **kwargs):
        pass


kusto_logger = KustoLogger()


class ArtifactNameScrubber:
    pattern = re.compile("Artifact \\S+", re.IGNORECASE)
    mask = "[artifact name redacted]"

    def scrub(self, msg: str) -> str:
        return re.sub(self.pattern, self.mask, msg)


def _create_logger(logger_name):
    try:
        from synapse.ml.pymds import get_mds_logger
        from synapse.ml.pymds.handler import default_scrubbers
        from synapse.ml.pymds.scrubbers.scrubber import IScrub
    except ModuleNotFoundError as exc:
        if exc.name is not None and exc.name.split(".")[0] != "synapse":
            raise
        logging.getLogger(__name__).debug("Fabric logging is unavailable: %s", exc)
        return kusto_logger

    class MdsArtifactNameScrubber(ArtifactNameScrubber, IScrub):
        pass

    return get_mds_logger(
        logger_name,
        tableName=_KUSTO_TABLE_NAME,
        scrubbers=[*default_scrubbers, MdsArtifactNameScrubber()],
    )


class _RuntimeLogger(KustoLogger):
    def __init__(self, name):
        self.name = name
        self._backend = None
        self._lock = RLock()

    def __reduce__(self):
        return init_kusto_logger, (self.name,)

    def _log(self, level, *args, **kwargs):
        if not is_fabric_runtime():
            return
        if self._backend is None:
            with self._lock:
                if self._backend is None:
                    try:
                        self._backend = _create_logger(self.name)
                    except ModuleNotFoundError:
                        raise
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "Fabric diagnostic logger initialization failed.", exc_info=True
                        )
                        self._backend = kusto_logger
        try:
            getattr(self._backend, level)(*args, **kwargs)
        except Exception:
            logging.getLogger(__name__).warning("Fabric diagnostic logger write failed.", exc_info=True)

    def debug(self, *args, **kwargs):
        self._log("debug", *args, **kwargs)

    def info(self, *args, **kwargs):
        self._log("info", *args, **kwargs)

    def warning(self, *args, **kwargs):
        self._log("warning", *args, **kwargs)

    def error(self, *args, **kwargs):
        self._log("error", *args, **kwargs)

    def exception(self, *args, **kwargs):
        self._log("exception", *args, **kwargs)


def init_kusto_logger(logger_name: str = ""):
    return _RuntimeLogger(logger_name or __name__)
