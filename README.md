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
model = mlflow.sklearn.load_model("models:/telco-churn-best-model/1")
```

## Résultats

| | Logistic Regression | Random Forest |
|---|---|---|
| Meilleur F1 (validation) | à compléter | à compléter |
| Accuracy | | |
| Precision | | |
| Recall | | |
| ROC-AUC | | |

Modèle retenu : à compléter après comparaison dans l'interface MLflow (justification : F1-score de validation, métrique principale de l'optimisation, puis ROC-AUC et recall pour départager).
