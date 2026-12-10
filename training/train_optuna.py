"""
Скрипт оптимизации гиперпараметров через Optuna с логированием в MLflow.
HW07: Optuna + MLflow Nested Runs.
"""

import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
import mlflow
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from pyfunc_model import FraudPyFuncModel


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"

FEATURE_COLS = [
    "total_items_count",
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "order_hour",
    "order_dayofweek",
    "prior_orders_last_7d",
    "avg_payment_value",
    "max_installments_hist",
    "credit_card_ratio",
]


def load_data():
    return pd.read_parquet(Path(__file__).resolve().parents[1] / "dvc_pipeline/data/train_fraud.parquet")


def run_hpo_study(n_trials: int = 5):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X = df[FEATURE_COLS].astype(float)
    y = df["is_fraud"].copy()

    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    scale_pos_weight = float(n_neg / n_pos)
    fast = os.getenv("HPO_FAST") == "1"
    config = dict(iterations=12 if fast else 120, thread_count=2, random_seed=42,
                  scale_pos_weight=scale_pos_weight, verbose=False, allow_writing_files=False)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y))

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)

        def objective(trial: optuna.Trial) -> float:
            params = dict(
                depth=trial.suggest_int("depth", 4, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            )
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                scores = []
                for step, (train, val) in enumerate(folds):
                    model = CatBoostClassifier(**config, **params)
                    model.fit(X.iloc[train], y.iloc[train])
                    score = average_precision_score(y.iloc[val], model.predict_proba(X.iloc[val])[:, 1])
                    scores.append(score)
                    mlflow.log_metric("fold_pr_auc", score, step=step)
                result = float(np.mean(scores))
                mlflow.log_metric("val_pr_auc", result)
                return result

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)

        print(f"[✓] Лучший Trial: {study.best_trial.number}, PR-AUC: {study.best_value:.4f}")
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)

        best_model = CatBoostClassifier(**config, **study.best_params)
        best_model.fit(X, y)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "model.cbm")
            best_model.save_model(path)
            mlflow.pyfunc.log_model(name="model", python_model=FraudPyFuncModel(),
                                  code_paths=[str(Path(__file__).with_name("pyfunc_model.py"))],
                                  artifacts={"catboost_model": path}, input_example=X.head(3),
                                  pip_requirements=[f"{pkg}=={version(pkg)}" for pkg in
                                                    ("mlflow", "cloudpickle", "catboost", "numpy", "pandas")])
        print(f"RUN_ID={parent_run.info.run_id}")
        return parent_run.info.run_id


if __name__ == "__main__":
    run_hpo_study(n_trials=3)
