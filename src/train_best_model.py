import os
import matplotlib
matplotlib.use("Agg")  # pas de fenêtre graphique : évite le crash Tk avec n_jobs=-1
import matplotlib.pyplot as plt
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay)

EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
MODEL_NAME = "telco-churn-best-model"

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment(EXPERIMENT_NAME)

# 1. Récupération du meilleur trial parmi les deux études (RF + LogReg)
# Les runs "child" sont ceux qui ont un parent : on garde le meilleur F1 sur la validation
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string="tags.mlflow.parentRunId != ''",
    order_by=["metrics.f1_score DESC"],
)
best = runs.iloc[0]
parent_name = mlflow.get_run(best["tags.mlflow.parentRunId"]).data.tags["mlflow.runName"]
print(f"Meilleur trial : {best['tags.mlflow.runName']} ({parent_name}) - F1 validation = {best['metrics.f1_score']:.4f}")


def to_none(value):
    return None if value == "None" else value


# Les paramètres sont stockés en texte dans MLflow : on les reconvertit
if parent_name == "study_RandomForest":
    best_params = {
        "n_estimators": int(best["params.n_estimators"]),
        "max_depth": int(best["params.max_depth"]),
        "min_samples_split": int(best["params.min_samples_split"]),
        "min_samples_leaf": int(best["params.min_samples_leaf"]),
        "max_features": best["params.max_features"],
        "class_weight": to_none(best["params.class_weight"]),
    }
    model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
else:
    best_params = {
        "C": float(best["params.C"]),
        "solver": best["params.solver"],
        "penalty": best["params.penalty"],
        "class_weight": to_none(best["params.class_weight"]),
        "max_iter": int(best["params.max_iter"]),
    }
    model = LogisticRegression(**best_params, random_state=42)

print(f"Hyperparamètres retenus : {best_params}")

# 2. Réentraînement sur train + validation
X_train = pd.read_csv('data/processed/X_train.csv')
X_val = pd.read_csv('data/processed/X_val.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').squeeze()
y_val = pd.read_csv('data/processed/y_val.csv').squeeze()
y_test = pd.read_csv('data/processed/y_test.csv').squeeze()

X_full = pd.concat([X_train, X_val], ignore_index=True)
y_full = pd.concat([y_train, y_val], ignore_index=True)

os.makedirs('artifacts', exist_ok=True)

with mlflow.start_run(run_name="final_best_model") as run:
    model.fit(X_full, y_full)

    # 3. Évaluation sur le test (jamais utilisé pendant l'optimisation)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metriques = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_f1_score": f1_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
    }

    mlflow.log_params(best_params)
    mlflow.log_param("model_type", type(model).__name__)
    mlflow.log_param("source_study", parent_name)
    mlflow.log_param("source_trial_run_id", best["run_id"])
    mlflow.log_metric("val_f1_score", best["metrics.f1_score"])
    mlflow.log_metrics(metriques)
    mlflow.sklearn.log_model(model, name="model", input_example=X_full.head(),
                             skops_trusted_types=["sklearn.tree._tree.Tree"])

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("Courbe ROC - modèle final (test)")
    plt.savefig('artifacts/final_roc_curve.png')
    plt.close()
    mlflow.log_artifact('artifacts/final_roc_curve.png')

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion - modèle final (test)")
    plt.savefig('artifacts/final_confusion_matrix.png')
    plt.close()
    mlflow.log_artifact('artifacts/final_confusion_matrix.png')

    for nom, valeur in metriques.items():
        print(f"{nom} : {valeur:.4f}")

    # 4. Enregistrement dans le registre MLflow
    model_uri = f"runs:/{run.info.run_id}/model"
    result = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
    print(f"Modèle enregistré : {MODEL_NAME} (version {result.version})")
