from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.spark


@pytest.mark.parametrize("repositories", [None, "https://example.invalid/maven"])
def test_spark_session_uses_configured_repositories(monkeypatch, repositories):
    pyspark = pytest.importorskip("pyspark")
    pytest.importorskip("mlflow")
    from test.spark._init_spark import init_spark_session

    builder = Mock()
    builder.appName.return_value = builder
    builder.master.return_value = builder
    builder.config.return_value = builder
    monkeypatch.setattr(pyspark.sql.SparkSession, "builder", builder)
    if repositories is None:
        monkeypatch.delenv("FLAML_TEST_MAVEN_REPOSITORIES", raising=False)
    else:
        monkeypatch.setenv("FLAML_TEST_MAVEN_REPOSITORIES", repositories)

    init_spark_session()

    builder.config.assert_any_call("spark.jars.repositories", repositories or "https://mmlspark.azureedge.net/maven")
