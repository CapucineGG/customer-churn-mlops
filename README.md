# customer-churn-mlops

Prédiction du désabonnement client (dataset Telco Customer Churn, Kaggle) avec optimisation des hyperparamètres par Optuna et suivi des expériences avec MLflow.

- Étudiant A (Valentin Oulevey) : Random Forest — branche `feat/optuna-random-forest`
- Étudiant B (Capucine Gombert-Gillmann) : Logistic Regression — branche `feat/optuna-logistic-regression`

## Structure

```
data/
  WA_Fn-UseC_-Telco-Customer-Churn.csv   dataset brut
  processed/                             X/y train, val, test normalisés
src/
  data_prep.py              EDA + prétraitement commun + split stratifié 80/10/10
  optuna_logreg.py          étude Optuna "study_LogisticRegression" (30 trials)
  optuna_random_forest.py   étude Optuna "study_RandomForest" (30 trials)
  train_best_model.py       réentraînement du meilleur modèle + test + MLflow Registry
```

## Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

## Configuration du serveur MLflow

Dans un premier terminal, à la racine du projet :

```bash
conda activate mlflow-env
mlflow server --host 127.0.0.1 --port 5000
```

L'interface est accessible sur http://127.0.0.1:5000. Les scripts s'y connectent avec :

```python
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")
```

Organisation des runs dans l'expérience `Telco_Customer_Churn_Optuna` :
- un run parent par étude (`study_RandomForest`, `study_LogisticRegression`)
- un run enfant par trial (`trial_0` … `trial_29`) avec paramètres, métriques (accuracy, precision, recall, F1, ROC-AUC), modèle, courbe ROC et matrice de confusion
- un run `final_best_model` pour le modèle final évalué sur le test

## Reproduction du meilleur modèle

Dans un second terminal, toujours à la racine du projet (le serveur doit tourner) :

```bash
conda activate mlflow-env
python src/data_prep.py              # régénère data/processed (optionnel, déjà versionné)
python src/optuna_logreg.py          # étude Logistic Regression
python src/optuna_random_forest.py   # étude Random Forest
python src/train_best_model.py       # meilleur trial -> train+val -> test -> Registry
```

`train_best_model.py` sélectionne automatiquement le trial avec le meilleur F1-score de validation parmi les deux études, réentraîne ce modèle sur train + validation, l'évalue sur le jeu de test (jamais utilisé pendant l'optimisation) et l'enregistre dans le registre sous le nom `telco-churn-best-model`.

Pour charger le modèle enregistré :

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.sklearn.load_model("models:/telco-churn-best-model/4")
```

## Résultats

### Meilleur trial de chaque étude (ensemble de validation)

| | Logistic Regression (étudiant B) | Random Forest (étudiant A) |
|---|---|---|
| Meilleur trial | `trial_7` | `trial_14` |
| **F1-score** | 0.5863 | **0.6096** |
| Accuracy | 0.7070 | 0.7340 |
| Precision | 0.4695 | 0.5000 |
| Recall | 0.7807 | 0.7807 |
| ROC-AUC | 0.8135 | 0.8186 |

Meilleurs hyperparamètres :
- **Logistic Regression** : `C=6.83`, `solver=lbfgs`, `penalty=l2`, `class_weight=balanced`, `max_iter=1000`
- **Random Forest** : `n_estimators=126`, `max_depth=13`, `min_samples_split=13`, `min_samples_leaf=8`, `max_features=sqrt`, `class_weight=balanced`

Dans les deux études, les meilleurs trials utilisent `class_weight=balanced` : le dataset est déséquilibré (environ 27 % de churn) et la pondération des classes améliore nettement le recall, donc le F1-score.

### Modèle final (réentraîné sur train + validation, évalué sur le test)

| Métrique (test) | Random Forest final |
|---|---|
| Accuracy | 0.7656 |
| Precision | 0.5387 |
| Recall | 0.8182 |
| **F1-score** | **0.6497** |
| ROC-AUC | 0.8585 |

Le modèle est enregistré dans le MLflow Model Registry sous le nom `telco-churn-best-model`, **version 4**. Les versions 1 à 3 correspondent à des exécutions de test réalisées avant la fin de l'étude Random Forest.

### Conclusion et choix du modèle

Le **Random Forest** est retenu :
- il obtient le meilleur F1-score de validation (0.6096 contre 0.5863), qui est la métrique optimisée par Optuna ;
- il est aussi meilleur ou égal sur toutes les autres métriques : accuracy, precision et ROC-AUC supérieures, recall identique ;
- sur le jeu de test, jamais utilisé pendant l'optimisation, il confirme ces performances (F1 = 0.65, ROC-AUC = 0.86). Il n'y a donc pas de sur-apprentissage sur la validation.

Pour un problème de churn, le recall élevé (0.82) est important : il est plus coûteux de rater un client qui part que de cibler à tort un client fidèle. La Logistic Regression reste une bonne alternative si l'interprétabilité des coefficients est prioritaire.

## Captures

| | |
|---|---|
| Serveur MLflow | ![](photos/01_serveur_mlfow.png) |
| Étude Random Forest (parent + trials) | ![](photos/02_trials_rf.png) |
| Étude Logistic Regression (parent + trials) | ![](photos/03_trials_logreg.png) |
| Artefacts d'un trial (courbe ROC) | ![](photos/04_artefacts.png) |
| Matrice de confusion | ![](photos/05_confusion_matrix.png) |
| Évolution du F1-score (Random Forest) | ![](photos/06_f1_history_rf.png) |
| Comparaison des meilleurs trials | ![](photos/08_comparaison.png) |
| Modèle final sur le test | ![](photos/09_modele_final.png) |
| MLflow Model Registry | ![](photos/10_registry.png) |
