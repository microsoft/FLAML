[![PyPI version](https://badge.fury.io/py/FLAML.svg)](https://badge.fury.io/py/FLAML)
![Conda version](https://img.shields.io/conda/vn/conda-forge/flaml)
[![Build](https://github.com/microsoft/FLAML/actions/workflows/python-package.yml/badge.svg)](https://github.com/microsoft/FLAML/actions/workflows/python-package.yml)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/FLAML)](https://pypi.org/project/FLAML/)
[![Downloads](https://pepy.tech/badge/flaml)](https://pepy.tech/project/flaml)
[![](https://img.shields.io/discord/1025786666260111483?logo=discord&style=flat)](https://discord.gg/Cppx2vSPVP)

<!-- [![Join the chat at https://gitter.im/FLAMLer/community](https://badges.gitter.im/FLAMLer/community.svg)](https://gitter.im/FLAMLer/community?utm_source=badge&utm_medium=badge&utm_campaign=pr-badge&utm_content=badge) -->

# Une bibliothèque rapide pour l’apprentissage automatique automatisé et l’optimisation

<p align="center">
    <img src="https://github.com/microsoft/FLAML/blob/main/website/static/img/flaml.svg"  width=200>
    <br>
</p>

<p align="center">
  <a href="https://github.com/microsoft/FLAML/blob/main/README.md">English</a> · <a href="https://github.com/microsoft/FLAML/blob/main/README.zh.md">简体中文</a> · <b>Français</b>
</p>

:fire: **FLAML 3.1.0** ajoute la prise en charge de Python 3.15. Nous testons PySpark 4.3 sur Python 3.15 ainsi que PySpark 4.2 et 4.3 sur Python 3.14. Consultez le [guide d’installation de Spark](https://microsoft.github.io/FLAML/docs/Installation#distributed-tuning).

:fire: **FLAML 3.0** intègre à la bibliothèque publique des fonctionnalités jusqu’alors réservées à Fabric : l’ingénierie automatique des caractéristiques (AutoFE), les pipelines scikit-learn exportables, une intégration MLflow étendue et la visualisation interactive. Python public et [Microsoft Fabric Data Science](https://learn.microsoft.com/fr-fr/fabric/data-science/automated-machine-learning-fabric) utilisent désormais la même implémentation. Consultez les [nouveautés et le guide de démarrage](https://microsoft.github.io/FLAML/docs/Use-Cases/Fabric-Integration).

:fire: **Information importante** : [AutoGen](https://microsoft.github.io/autogen/) a migré vers un [dépôt GitHub dédié](https://github.com/microsoft/autogen). FLAML fournit toujours `flaml.autogen` pour assurer la compatibilité, mais ce module est obsolète. Utilisez directement AutoGen pour les nouveaux projets.

## Qu’est-ce que FLAML ?

FLAML est une bibliothèque Python légère dédiée à l’automatisation efficace de l’apprentissage automatique et des opérations d’IA. Elle automatise les workflows utilisant des grands modèles de langage, des modèles d’apprentissage automatique, etc., et optimise leurs performances.

- FLAML permet une automatisation et un réglage économiques des workflows ML/IA, notamment la sélection de modèles et l’optimisation des hyperparamètres sous contraintes de ressources.
- Pour les tâches courantes d’apprentissage automatique comme la classification et la régression, il trouve rapidement des modèles de qualité à partir des données fournies avec peu de ressources de calcul. Il est facile à personnaliser ou à étendre, grâce à un niveau de personnalisabilité progressif.
- Il prend en charge un réglage automatique rapide et économique, par exemple pour les hyperparamètres d’inférence des modèles fondamentaux, les configurations des workflows MLOps/LMOps, les pipelines, les modèles mathématiques ou statistiques, les algorithmes, les expériences de calcul et les configurations logicielles. Il peut gérer de grands espaces de recherche dont les évaluations ont des coûts hétérogènes et qui comportent des contraintes, des informations d’orientation ou un arrêt anticipé complexes.

FLAML s’appuie sur une série d’[études de recherche](https://microsoft.github.io/FLAML/docs/Research/) menées par Microsoft Research et des collaborateurs comme Penn State University, Stevens Institute of Technology, University of Washington et University of Waterloo.

FLAML dispose d’une implémentation .NET dans [ML.NET](http://dot.net/ml), un framework d’apprentissage automatique open source multiplateforme pour .NET.

## Installation

FLAML prend en charge **Python 3.10 à 3.15**. Les autres versions de Python peuvent fonctionner avec les composants principaux, mais la prise en charge complète des modèles n’est pas garantie. FLAML peut être installé avec `pip` :

```bash
pip install flaml
```

Les dépendances minimales sont installées sans option supplémentaire. Vous pouvez installer les options correspondant aux fonctionnalités dont vous avez besoin. Par exemple, utilisez la commande suivante pour installer les dépendances requises par le module [`automl`](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML).

```bash
pip install "flaml[automl]"
```

Vous trouverez davantage d’options dans la page [Installation](https://microsoft.github.io/FLAML/docs/Installation). Chaque [notebook d’exemple](https://github.com/microsoft/FLAML/tree/main/notebook) peut nécessiter l’installation d’une option spécifique.

Pour les fonctionnalités récemment publiées, utilisez `pip install "flaml[autofe]"` pour AutoFE, ou `pip install "flaml[fabric_python]"` pour AutoFE, MLflow et la visualisation sans Spark. AutoFE est optionnel : une installation classique de `flaml[automl]` ne nécessite toujours ni MLflow, ni Spark, ni les services Fabric. Les utilisateurs existants peuvent consulter les [notes de mise à niveau 3.0](https://microsoft.github.io/FLAML/docs/Installation#upgrading-from-280-to-30).

## Démarrage rapide

- Avec trois lignes de code, vous pouvez utiliser ce moteur AutoML économique et rapide comme un [estimateur respectant l’API scikit-learn](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML).

```python
from flaml import AutoML

automl = AutoML()
automl.fit(X_train, y_train, task="classification")
```

- Vous pouvez restreindre les apprenants et utiliser FLAML comme outil rapide d’optimisation des hyperparamètres pour XGBoost, LightGBM, Random Forest, etc., ou comme [apprenant personnalisé](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML#estimator-and-search-space).

```python
automl.fit(X_train, y_train, task="classification", estimator_list=["lgbm"])
```

- Vous pouvez également effectuer une optimisation générique des hyperparamètres pour une [fonction personnalisée](https://microsoft.github.io/FLAML/docs/Use-Cases/Tune-User-Defined-Function).

```python
from flaml import tune

tune.run(
    evaluation_function, config={...}, low_cost_partial_config={...}, time_budget_s=3600
)
```

- [Zero-shot AutoML](https://microsoft.github.io/FLAML/docs/Use-Cases/Zero-Shot-AutoML) permet d’utiliser les API d’entraînement existantes de LightGBM, XGBoost, etc., tout en bénéficiant d’AutoML pour sélectionner des configurations d’hyperparamètres performantes pour chaque tâche.

```python
from flaml.default import LGBMRegressor

# Utiliser LGBMRegressor comme lightgbm.LGBMRegressor.
estimator = LGBMRegressor()
# Les hyperparamètres sont automatiquement définis selon les données d’entraînement.
estimator.fit(X_train, y_train)
```

## Documentation

Vous trouverez une documentation détaillée de FLAML [ici](https://microsoft.github.io/FLAML/).

Vous pouvez également consulter :

- Les [travaux de recherche](https://microsoft.github.io/FLAML/docs/Research) et les [articles de blog](https://microsoft.github.io/FLAML/blog) consacrés à FLAML.

- [Discord](https://discord.gg/Cppx2vSPVP).

- Le [guide de contribution](https://microsoft.github.io/FLAML/docs/Contribute).

- La documentation et les tutoriels ML.NET pour [Model Builder](https://learn.microsoft.com/dotnet/machine-learning/tutorials/predict-prices-with-model-builder), [ML.NET CLI](https://learn.microsoft.com/dotnet/machine-learning/tutorials/sentiment-analysis-cli) et [l’API AutoML](https://learn.microsoft.com/dotnet/machine-learning/how-to-guides/how-to-use-the-automl-api).

## Contribution

Ce projet accueille les contributions et les suggestions. La plupart des contributions exigent l’accord sur un Contributor License Agreement (CLA), attestant que vous avez le droit d’accorder — et que vous accordez effectivement — les droits d’utilisation de votre contribution. Pour plus de détails, consultez <https://cla.opensource.microsoft.com>.

Si vous débutez sur GitHub, cette [documentation détaillée](https://docs.github.com/fr/pull-requests/collaborating-with-pull-requests) explique comment participer au développement.

Lors de l’envoi d’une pull request, un bot CLA détermine automatiquement si vous devez fournir un CLA puis ajoute l’état approprié à la pull request (statut, commentaire). Suivez simplement les instructions du bot. Cette étape ne doit être effectuée qu’une seule fois pour tous les dépôts utilisant notre CLA.

Ce projet a adopté le [Code de conduite open source de Microsoft](https://opensource.microsoft.com/codeofconduct/). Pour plus d’informations, consultez la [FAQ du Code de conduite](https://opensource.microsoft.com/codeofconduct/faq/) ou contactez [opencode@microsoft.com](mailto:opencode@microsoft.com) pour toute question ou remarque supplémentaire.

## Mur des contributeurs

<a href="https://github.com/microsoft/flaml/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=microsoft/flaml&max=204" />
</a>
