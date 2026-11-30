import subprocess
import sys
from pathlib import Path
from test._artifact_paths import artifact_path

import pytest


def test_artifact_paths_are_owned_by_module_and_process():
    first = artifact_path(__file__, "automl.pkl")
    other_module = str(Path(__file__).with_name("another_test.py"))
    second = artifact_path(other_module, "automl.pkl")
    assert first != second
    assert artifact_path(__file__, "automl.pkl") == first
    assert not Path(first).is_relative_to(Path(__file__).resolve().parents[1])
    child = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from test._artifact_paths import artifact_path; import sys; print(artifact_path(sys.argv[1], 'automl.pkl'))",
            __file__,
        ],
        text=True,
    ).strip()
    assert child != first


def test_artifact_path_rejects_escape():
    with pytest.raises(ValueError, match="owning module"):
        artifact_path(__file__, "../escape.pkl")


def test_shared_nlp_settings_allocate_distinct_logs():
    import ast

    path = Path(__file__).resolve().parent / "nlp" / "utils.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    definition = next(
        node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "get_automl_settings"
    )
    namespace = {"__file__": str(path)}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), namespace)
    first = namespace["get_automl_settings"]()["log_file_name"]
    second = namespace["get_automl_settings"]()["log_file_name"]
    assert first != second
    assert Path(first).parent == Path(second).parent


@pytest.mark.parametrize(
    "module",
    [
        "default/test_defaults.py",
        "automl/test_training_log.py",
        "automl/test_python_log.py",
        "automl/test_score.py",
        "automl/test_regression.py",
    ],
)
def test_housing_inputs_use_the_checked_in_cache_from_another_directory(tmp_path, monkeypatch, module):
    import ast

    from sklearn.datasets import fetch_california_housing

    path = Path(__file__).resolve().parent / module
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "test._artifact_paths"]
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "fetch_california_housing"
    ]
    assert calls

    def offline_housing(**kwargs):
        assert kwargs.get("download_if_missing", False) is False
        return fetch_california_housing(**{**kwargs, "download_if_missing": False})

    namespace = {"__file__": str(path), "as_frame": True, "fetch_california_housing": offline_housing}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.chdir(tmp_path)
    for call in calls:
        features, labels = eval(compile(ast.Expression(body=call), str(path), "eval"), namespace)
        assert len(features) == len(labels) > 0
