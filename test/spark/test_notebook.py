import os
from pathlib import Path
from tempfile import TemporaryDirectory
from test._artifact_paths import TEST_DATA_HOME, artifact_path
from uuid import uuid4

import nbformat
import pytest
from nbconvert.preprocessors import ExecutePreprocessor

from flaml.tune.spark.utils import check_spark

spark_available, _ = check_spark()
skip_spark = not spark_available

pytestmark = [pytest.mark.skipif(skip_spark, reason="Spark is not installed. Skip all spark tests."), pytest.mark.spark]

here = os.path.abspath(os.path.dirname(__file__))
os.environ["FLAML_MAX_CONCURRENT"] = "2"


def run_notebook(input_nb, *, data_home=TEST_DATA_HOME):
    file_path = Path(here).parents[1] / "notebook" / input_nb
    nb = nbformat.read(file_path, as_version=4)
    report_name = f"{Path(input_nb).stem}-{uuid4().hex}.ipynb"
    diagnostics = os.environ.get("FLAML_TEST_SPARK_DIAGNOSTICS")
    report = Path(diagnostics) / report_name if diagnostics else Path(artifact_path(__file__, report_name))
    report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="flaml-spark-notebook-") as directory:
        code_directory = Path(directory) / "code"
        code_directory.mkdir()
        setup = (
            "import os\n"
            "from importlib import import_module\n"
            "os.environ.pop('FLAML_TEST_DATA_HOME', None)\n"
            + (f"os.environ['FLAML_TEST_DATA_HOME'] = {str(data_home)!r}\n" if data_home is not None else "")
            + "_spark_package = import_module('flaml.tune.spark')\n"
            "_spark_utils = import_module('flaml.tune.spark.utils')\n"
            f"_spark_utils.__file__ = {str(code_directory / 'utils.py')!r}\n"
            "_spark_package.__path__ = type(_spark_package.__path__)(\n"
            f"    [{str(code_directory)!r}, *_spark_package.__path__]\n"
            ")\n"
        )
        nb.cells.insert(0, nbformat.v4.new_code_cell(setup))
        try:
            ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
            ep.preprocess(nb, {"metadata": {"path": directory}})
        finally:
            nbformat.write(nb, report)


def test_automl_lightgbm_test():
    run_notebook("integrate_spark.ipynb")


@pytest.mark.live_openml
@pytest.mark.skipif(
    os.environ.get("FLAML_RUN_OPENML_LIVE") != "1",
    reason="Set FLAML_RUN_OPENML_LIVE=1 to run the live OpenML notebook",
)
def test_live_automl_lightgbm_test():
    run_notebook("integrate_spark.ipynb", data_home=None)


if __name__ == "__main__":
    test_automl_lightgbm_test()
