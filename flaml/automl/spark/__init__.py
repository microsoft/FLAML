import logging
import os
from contextlib import contextmanager
from functools import wraps
from threading import RLock

os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"
try:
    import pyspark
    import pyspark.sql.functions as F
    import pyspark.sql.types as T
    from pyspark.sql import DataFrame as sparkDataFrame
    from pyspark.sql import SparkSession
    from pyspark.util import VersionUtils
except ImportError:

    class psDataFrame:
        pass

    F = T = ps = sparkDataFrame = SparkSession = psSeries = psDataFrame
    _spark_major_minor_version = set_option = None
    ERROR = ImportError(
        """Please run pip install flaml[spark]
    and check [here](https://spark.apache.org/docs/latest/api/python/getting_started/install.html)
    for more details about installing Spark."""
    )
else:
    ERROR = None
    _spark_major_minor_version = VersionUtils.majorMinorVersion(pyspark.__version__)
    # pyspark.pandas may fail with newer pandas versions (e.g., pandas 3.0)
    # but core pyspark functionality should still work
    try:
        import pyspark.pandas as ps
        from pyspark.pandas import DataFrame as psDataFrame
        from pyspark.pandas import Series as psSeries
        from pyspark.pandas import set_option
    except ImportError:

        class psDataFrame:
            pass

        ps = psSeries = psDataFrame
        set_option = None

try:
    import pandas as pd
    from pandas import DataFrame, Series
except ImportError:
    DataFrame = Series = pd = None


logger = logging.getLogger(__name__)
_pandas_option_lock = RLock()
_pandas_ansi_scopes = {}
_PANDAS_ANSI_CONF = "pandas_on_Spark.compute.fail_on_ansi_mode"


def _restore_pandas_ansi_option(scope):
    if scope["original"] is None:
        scope["conf"].unset(_PANDAS_ANSI_CONF)
    else:
        scope["conf"].set(_PANDAS_ANSI_CONF, scope["original"])


def _acquire_pandas_ansi_scope():
    with _pandas_option_lock:
        try:
            original = ps.get_option("compute.fail_on_ansi_mode")
        except (AttributeError, KeyError):
            return None, None
        if original is None or not original and not _pandas_ansi_scopes:
            return None, None
        session = SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()
        key = session._jsparkSession.sessionUUID()
        scope = _pandas_ansi_scopes.get(key)
        if scope is not None:
            scope["users"] += 1
        elif original:
            # Restore the session that was changed, not the last exiting thread's active session.
            conf = session.conf
            scope = {"users": 1, "conf": conf, "original": conf.get(_PANDAS_ANSI_CONF, None)}
            try:
                conf.set(_PANDAS_ANSI_CONF, "false")
            except BaseException:
                try:
                    _restore_pandas_ansi_option(scope)
                except Exception:
                    logger.exception("Failed to restore pandas-on-Spark ANSI compatibility.")
                raise
            _pandas_ansi_scopes[key] = scope
        return key, scope


@contextmanager
def _pandas_on_spark_ansi_context():
    key, scope = _acquire_pandas_ansi_scope()
    primary = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        if scope is not None:
            with _pandas_option_lock:
                scope["users"] -= 1
                if scope["users"] == 0:
                    try:
                        _restore_pandas_ansi_option(scope)
                    except Exception:
                        if primary is None:
                            raise
                        logger.exception("Failed to restore pandas-on-Spark ANSI compatibility.")
                    finally:
                        _pandas_ansi_scopes.pop(key, None)


def _spark_ansi_guard(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        if any(isinstance(value, (sparkDataFrame, psDataFrame, psSeries)) for value in (*args, *kwargs.values())):
            with _pandas_on_spark_ansi_context():
                return function(*args, **kwargs)
        return function(*args, **kwargs)

    return guarded


def disable_spark_ansi_mode():
    """Disable Spark ANSI mode on the currently active Spark session.

    This function does NOT create a Spark session. Callers must create or
    activate one first (e.g. via ``SparkSession.builder.getOrCreate()``).
    When no active session exists, it returns a no-op tuple so that callers
    importing this module do not pay the cost of starting a Spark JVM.
    """
    spark = SparkSession.getActiveSession() if hasattr(SparkSession, "getActiveSession") else None
    if spark is None:
        # Without an active Spark session, reading pandas-on-Spark options
        # (``ps.get_option``) would call ``default_session()`` and start a
        # Spark JVM as an import-time side effect. Skip and return a no-op.
        return None, [None, None], False

    adjusted = False
    try:
        ps_conf = ps.get_option("compute.fail_on_ansi_mode")
    except Exception:
        ps_conf = None
    ansi_conf = [None, ps_conf]  # ansi_conf and ps_conf original values
    # Spark may store the config as string 'true'/'false' (or boolean in some contexts)
    ansi_conf[0] = spark.conf.get("spark.sql.ansi.enabled")
    ansi_enabled = (
        (isinstance(ansi_conf[0], str) and ansi_conf[0].lower() == "true")
        or (isinstance(ansi_conf[0], bool) and ansi_conf[0] is True)
        or ansi_conf[0] is None
    )
    try:
        if ansi_enabled:
            logger.debug("Adjusting spark.sql.ansi.enabled to false")
            spark.conf.set("spark.sql.ansi.enabled", "false")
            adjusted = True
    except Exception:
        # If reading/setting options fail for some reason, keep going and let
        # pandas-on-Spark raise a meaningful error later.
        logger.exception("Failed to set spark.sql.ansi.enabled")

    if ansi_conf[1]:
        logger.debug("Adjusting pandas-on-Spark compute.fail_on_ansi_mode to False")
        ps.set_option("compute.fail_on_ansi_mode", False)
        adjusted = True

    return spark, ansi_conf, adjusted


def restore_spark_ansi_mode(spark, ansi_conf, adjusted):
    """Restore Spark ANSI mode to its original setting."""
    # Restore the original spark.sql.ansi.enabled to avoid persistent side-effects.
    if adjusted and spark and ansi_conf[0] is not None:
        try:
            logger.debug(f"Restoring spark.sql.ansi.enabled to {ansi_conf[0]}")
            spark.conf.set("spark.sql.ansi.enabled", ansi_conf[0])
        except Exception:
            logger.exception("Failed to restore spark.sql.ansi.enabled")

    if adjusted and ansi_conf[1]:
        logger.debug(f"Restoring pandas-on-Spark compute.fail_on_ansi_mode to {ansi_conf[1]}")
        ps.set_option("compute.fail_on_ansi_mode", ansi_conf[1])
