import os
import matplotlib
matplotlib.use("Agg")  # pas de fenêtre graphique : évite le crash Tk avec n_jobs=-1
import matplotlib.pyplot as plt
import pandas as pd
import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay)

# Chargement des données préparées par data_prep.py (même découpage que la régression logistique)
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
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }

        # b. Construction du modèle
        model = RandomForestClassifier(**params, random_state=42, n_jobs=-1)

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
        mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(),
                                 skops_trusted_types=["sklearn.tree._tree.Tree"])

        RocCurveDisplay.from_predictions(y_val, y_proba)
        plt.title(f"Courbe ROC - trial {trial.number}")
        plt.savefig('artifacts/roc_curve.png')
        plt.close()
        mlflow.log_artifact('artifacts/roc_curve.png')

        ConfusionMatrixDisplay.from_predictions(y_val, y_pred)
        plt.title(f"Matrice de confusion - trial {trial.number}")
        plt.savefig('artifacts/confusion_matrix.png')
        plt.close()
        mlflow.log_artifact('artifacts/confusion_matrix.png')

        trial.set_user_attr("run_id", child_run.info.run_id)
        return metriques["f1_score"]


with mlflow.start_run(run_name="study_RandomForest") as run:
    n_trials = 30
    mlflow.log_param("n_trials", n_trials)

    # Study différente de celle de la régression logistique
    study = optuna.create_study(study_name="study_RandomForest", direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)

    # Meilleur trial
    mlflow.log_params(study.best_trial.params)
    mlflow.log_metrics({"best_f1_score": study.best_value})
    mlflow.log_param("best_child_run_id", study.best_trial.user_attrs["run_id"])

    # Évolution du F1-score au fil des trials (question 5.d)
    f1_values = [t.value for t in study.trials]
    best_so_far = pd.Series(f1_values).cummax()
    plt.figure(figsize=(8, 5))
    plt.plot(f1_values, marker='o', label='F1 du trial')
    plt.plot(best_so_far, linestyle='--', label='Meilleur F1 atteint')
    plt.xlabel('Trial')
    plt.ylabel('F1-score (validation)')
    plt.title('Random Forest - évolution du F1-score')
    plt.legend()
    plt.savefig('artifacts/f1_history_rf.png')
    plt.close()
    mlflow.log_artifact('artifacts/f1_history_rf.png')

    print(f"Meilleur F1 : {study.best_value:.4f}")
    print(f"Meilleurs hyperparamètres : {study.best_trial.params}")
