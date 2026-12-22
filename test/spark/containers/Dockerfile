ARG PYTHON_VERSION=3.11
FROM mcr.microsoft.com/devcontainers/python:${PYTHON_VERSION}-bookworm

USER root
ENV JAVA_HOME=/opt/java/openjdk
ENV VIRTUAL_ENV=/opt/flaml-env
ENV PATH="${VIRTUAL_ENV}/bin:${JAVA_HOME}/bin:${PATH}"
ENV SPARK_HOME=/opt/spark
ENV PYSPARK_PYTHON="${VIRTUAL_ENV}/bin/python"
ENV PYSPARK_DRIVER_PYTHON="${VIRTUAL_ENV}/bin/python"
ENV PYTHONPATH=/workspace
ENV PYARROW_IGNORE_TIMEZONE=1
ENV SPARK_LOCAL_DIRS=/tmp/spark
ENV SPARK_DAEMON_MEMORY=512m
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV COVERAGE_FILE=/coverage/.coverage

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 openjdk-17-jre-headless \
    && mkdir -p /opt/java \
    && ln -s "$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" /opt/java/openjdk \
    && python -m venv "${VIRTUAL_ENV}" \
    && apt-get clean

ARG SPARK_VERSION=3.5.1
WORKDIR /workspace
COPY pyproject.toml setup.py README.md LICENSE ./
COPY flaml ./flaml
# Python 3.15 runs the Spark compatibility suite without CatBoost or torchvision.
RUN python -m pip install --no-cache-dir --upgrade pip wheel "setuptools<82" \
    && case "$(python -c 'import platform; print(platform.python_version())')" in \
    3.15.*) \
        python -m pip install --no-cache-dir -e ".[automl,blendsearch,spark]" "pyspark==${SPARK_VERSION}" \
            "mlflow-skinny==2.22.1" rgf-python pytest pytest-rerunfailures coverage psutil ;; \
    *) \
        python -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
        && python -m pip install --no-cache-dir -e ".[test,forecast,spark]" "pyspark==${SPARK_VERSION}" "pandas>=2.0,<3" ;; \
    esac \
    && ln -s "$(python -c 'import os,pyspark; print(os.path.dirname(pyspark.__file__))')" /opt/spark \
    && mkdir -p /opt/spark/conf /shared /coverage \
    && python -c "import pathlib,sysconfig; (pathlib.Path(sysconfig.get_paths()['purelib'])/'coverage_subprocess.pth').write_text('import coverage; coverage.process_startup()\n')"

COPY test ./test
COPY notebook ./notebook
COPY pytest.ini .coveragerc ./
COPY test/spark/containers/spark-defaults.conf /opt/spark/conf/spark-defaults.conf
CMD ["python", "-m", "coverage", "run", "-m", "test.spark.containers.run_tests"]
