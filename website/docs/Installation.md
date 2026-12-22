# Installation

## Python

FLAML supports **Python 3.10 through 3.15**. It can be installed from pip:

```bash
pip install flaml
```

or conda:

```
conda install flaml -c conda-forge
```

### Upgrading from 2.8.0 to 3.0

FLAML 3.0 consolidates the previously separate Fabric implementation into the
public library. See the [feature guide](Use-Cases/Fabric-Integration) for examples
and a summary of changes since 2.8.0.

Upgrade with the optional dependencies your workload needs, for example:

```bash
python -m pip install --upgrade "flaml[automl]"
```

The base package still requires only NumPy. AutoFE remains off unless explicitly
enabled, and the AutoML extra does not require MLflow, Spark, or Fabric services.
Inside Fabric, runtime detection enables model retention and, when MLflow is
installed, trial-history collection. Explicit `model_history=False` and
`mlflow_logging=False` opt out of those features. Set `FLAML_FABRIC_RUNTIME=false`
before importing FLAML to select public runtime defaults instead.

For Python 3.14+ Spark environments,
follow the [Spark backend migration instructions](#distributed-tuning) below
before upgrading an existing `joblibspark` installation.

### Optional Dependencies

CatBoost and torchvision do not yet provide Python 3.15 wheels. If you need
either package, use Python 3.14 on a platform with compatible wheels. The
`test` extra also omits both packages on native Windows ARM64. On Python
3.15, the `test`, `synapse`, and `fabric_python` extras omit CatBoost,
and `test` also omits torchvision.

#### [Task-oriented AutoML](Use-Cases/Task-Oriented-AutoML)

```bash
pip install "flaml[automl]"
```

#### Tunable feature engineering

```bash
pip install "flaml[autofe]"
```

Feature engineering is off by default. Enable it explicitly with
`AutoML(featurization="auto")` or `"force"`.

#### Fabric Python integration

```bash
pip install "flaml[fabric_python]"
```

This optional profile includes AutoFE, MLflow, and plotting dependencies without
requiring Spark. Use `flaml[synapse]` for the Spark profile. Ordinary
`flaml[automl]` installations do not require MLflow or Fabric services.
See the [runtime contracts](https://github.com/microsoft/FLAML/blob/main/flaml/fabric/README.md)
for detection, explicit overrides, and logging opt-outs.
The [Fabric integration guide](Use-Cases/Fabric-Integration) includes examples
that also run outside Fabric.

#### Extra learners/models

- openai models

```bash
pip install "flaml[openai]"
```

- catboost

```bash
pip install "flaml[catboost]"
```

- vowpal wabbit

```bash
pip install "flaml[vw]"
```

- time series forecaster: prophet, statsmodels

```bash
pip install "flaml[forecast]"
```

On Python 3.15, the `forecast` and `test` extras omit `pytorch-forecasting`
because its current releases require Python below 3.15. For a single panel
model, use Python 3.14 with the Temporal Fusion Transformer (TFT), the
default for `ts_forecast_panel`.

On Python 3.15, install `flaml[automl,ts_forecast]` for Prophet and
statsmodels without PyTorch. Split the data by series and fit a separate
`ts_forecast` model for each series, for example with `estimator_list=["holt-winters"]`.
This keeps lagged targets from one series out of another.

- huggingface transformers

```bash
pip install "flaml[hf]"
```

#### Notebook

To run the [notebook examples](https://github.com/microsoft/FLAML/tree/main/notebook),
install flaml with the [notebook] option:

```bash
pip install "flaml[notebook]"
```

#### Distributed tuning

- ray

```bash
pip install "flaml[ray]"
```

- spark

> *Spark support is added in v1.1.0*

```bash
pip install "flaml[spark]>=1.1.0"
```

FLAML 3.1.0 adds Python 3.15 support. The distributed tests cover PySpark 4.3
on Python 3.15 and PySpark 4.2 and 4.3 on Python 3.14.

To run Spark 4.3 locally, install Java 17 (the version used in FLAML CI)
and set `JAVA_HOME` to the Java installation directory. Add its `bin`
directory to `PATH` and check `java -version`. The pip command below
installs the Python packages, not Java.

For a new Python 3.15 environment, run:

```bash
python -m pip install "flaml[automl,blendsearch,spark]>=3.1.0" "pyspark==4.3.0"
```

The `blendsearch` extra installs Optuna for parallel AutoML searches.

With `use_spark=True` and one learner whose search space contains only
constants or finite grids, every `hpo_method` uses the same deterministic
order. For example, for a custom learner named `fixed` with an empty search
space, these settings try one tree count at each starting depth:

```python
automl.fit(
    X_train,
    y_train,
    estimator_list=["fixed"],
    use_spark=True,
    custom_hp={"fixed": {"n_estimators": {"domain": {"grid_search": [4, 8]}}}},
    starting_points={"fixed": [{"max_depth": 3}, {"max_depth": 1}]},
    max_iter=2,
    n_concurrent_trials=2,
)
```

With more trials, the search continues through the other combinations.
Duplicates and points over `mem_thres` do not consume trials. Search stops
when the grid is exhausted or the time or trial budget runs out. Do not put
sampled domains inside grid options. Use `retrain_from_log` for training logs
or `flaml.default.suggest_config` for portfolios built from `save_best_config`
entries. Keep each complete entry, including its type metadata, to restore
NumPy parameters and numeric dictionary keys.

On Python 3.15, the Spark extra selects `joblibspark-fabric>=0.7.2`,
`pyarrow>=18.0.0` and `pandas>=3.0.6,<3.1`. PySpark 4.3 cannot import its pandas API with pandas 3.1.
PySpark does not yet fully support pandas 3. For workloads that require
pandas 2, use Python 3.14 with the Spark extra.

On Python 3.14 and newer, the Spark extra installs `joblibspark-fabric` instead
of `joblibspark`. Do not install both distributions in the same environment:
they provide the same `joblibspark` Python module.

When upgrading an existing Python 3.14+ environment that has `joblibspark`,
uninstall both distributions before upgrading FLAML. Uninstalling only the
legacy package after the upgrade can remove files shared with the fork.

```bash
python -m pip uninstall joblibspark joblibspark-fabric
python -m pip install --upgrade "flaml[spark]"
```

Use `flaml[synapse]` for the Synapse profile. For Spark development with the
test dependencies, install `flaml[spark,test]` together. The `test` extra
alone does not install PySpark or enforce the Spark-specific pandas range.

For cloud platforms such as [Azure Synapse](https://azure.microsoft.com/en-us/products/synapse-analytics/), Spark clusters are provided.
But you may also need to install `Spark` manually when setting up your own environment.
The following legacy Ubuntu example installs Spark 3.3.0 for Python 3.10.
Do not use it with Python 3.15. Use the PySpark 4.3 installation above and
ensure `SPARK_HOME` and `PYTHONPATH` do not point to an older Spark installation.
For more details of installing Spark, please refer to [Spark Doc](https://spark.apache.org/docs/latest/api/python/getting_started/install.html).

```bash
sudo apt-get update && sudo apt-get install -y --allow-downgrades --allow-change-held-packages --no-install-recommends \
    ca-certificates-java ca-certificates openjdk-17-jdk-headless \
    && sudo apt-get clean && sudo rm -rf /var/lib/apt/lists/*
wget --progress=dot:giga "https://www.apache.org/dyn/closer.lua/spark/spark-3.3.0/spark-3.3.0-bin-hadoop2.tgz?action=download" \
    -O - | tar -xzC /tmp; archive=$(basename "spark-3.3.0/spark-3.3.0-bin-hadoop2.tgz") \
    bash -c "sudo mv -v /tmp/\${archive/%.tgz/} /spark"
export SPARK_HOME=/spark
export PYTHONPATH=/spark/python/lib/py4j-0.10.9.5-src.zip:/spark/python
export PATH=$PATH:$SPARK_HOME/bin
```

- nni

```bash
pip install "flaml[nni]"
```

- blendsearch

```bash
pip install "flaml[blendsearch]"
```

- synapse

> *To install flaml in Azure Synapse and similar cloud platform*

```bash
pip install flaml[synapse]
```

#### Test and Benchmark

- test

```bash
pip install flaml[test]
```

- benchmark

```bash
pip install flaml[benchmark]
```

## .NET

FLAML has a .NET implementation in [ML.NET](http://dot.net/ml), an open-source, cross-platform machine learning framework for .NET.

You can use FLAML in .NET in the following ways:

**Low-code**

- [*Model Builder*](https://dotnet.microsoft.com/apps/machinelearning-ai/ml-dotnet/model-builder) - A Visual Studio extension for training ML models using FLAML. For more information on how to install, see the [install Model Builder](https://docs.microsoft.com/dotnet/machine-learning/how-to-guides/install-model-builder?tabs=visual-studio-2022) guide.
- [*ML.NET CLI*](https://docs.microsoft.com/dotnet/machine-learning/automate-training-with-cli) - A dotnet CLI tool for training machine learning models using FLAML on Windows, MacOS, and Linux. For more information on how to install the ML.NET CLI, see the [install the ML.NET CLI](https://docs.microsoft.com/dotnet/machine-learning/how-to-guides/install-ml-net-cli?tabs=windows) guide.

**Code-first**

- [*Microsoft.ML.AutoML*](https://www.nuget.org/packages/Microsoft.ML.AutoML/0.20.0-preview.22313.1) - NuGet package that provides direct access to the FLAML AutoML APIs that power low-code solutions like Model Builder and the ML.NET CLI. For more information on installing NuGet packages, see the install and use a NuGet package in [Visual Studio](https://docs.microsoft.com/nuget/quickstart/install-and-use-a-package-in-visual-studio) or [dotnet CLI](https://docs.microsoft.com/nuget/quickstart/install-and-use-a-package-using-the-dotnet-cli) guides.

To get started with the ML.NET API and AutoML, see the [csharp-notebooks](https://github.com/dotnet/csharp-notebooks#machine-learning).
