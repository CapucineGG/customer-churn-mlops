import os
import matplotlib.pyplot as plt
import pandas as pd
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay)

# Chargement des données préparées par data_prep.py
X_train = pd.read_csv('data/processed/X_train.csv')
X_val = pd.read_csv('data/processed/X_val.csv')
y_train = pd.read_csv('data/processed/y_train.csv').squeeze()
y_val = pd.read_csv('data/processed/y_val.csv').squeeze()

os.makedirs('artifacts', exist_ok=True)

# Configuration du serveur MLflow
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")


def objective(trial):
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        # a. Hyperparamètres proposés par Optuna
        params = {
            "C": trial.suggest_float("C", 0.001, 100, log=True),
            "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
            "penalty": "l2",
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            "max_iter": 1000,
        }

        # b. Construction du modèle
        model = LogisticRegression(**params, random_state=42)

        # c. Entraînement sur l'ensemble train
        model.fit(X_train, y_train)

        # d. Prédictions sur l'ensemble de validation
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        # e. Métriques d'évaluation
        metriques = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred),
            "recall": recall_score(y_val, y_pred),
            "f1_score": f1_score(y_val, y_pred),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }

        # Enregistrement dans MLflow
        mlflow.log_params(params)
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(model, name="model", input_example=X_train.head())

        RocCurveDisplay.from_predictions(y_val, y_proba)
        plt.savefig('artifacts/roc_curve.png')
        plt.close()
        mlflow.log_artifact('artifacts/roc_curve.png')

        ConfusionMatrixDisplay.from_predictions(y_val, y_pred)
        plt.savefig('artifacts/confusion_matrix.png')
        plt.close()
        mlflow.log_artifact('artifacts/confusion_matrix.png')

        trial.set_user_attr("run_id", child_run.info.run_id)
        return metriques["f1_score"]


with mlflow.start_run(run_name="study_LogisticRegression") as run:
    n_trials = 30
    mlflow.log_param("n_trials", n_trials)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    # Meilleur trial
    mlflow.log_params(study.best_trial.params)
    mlflow.log_metrics({"best_f1_score": study.best_value})
    mlflow.log_param("best_child_run_id", study.best_trial.user_attrs["run_id"])
