"""
Pipeline Machine Learning Prédictif pour le Jumeau Numérique Réseau.
Effectue le feature engineering temporel, entraîne un classifieur XGBoost
pour anticiper les dégradations (t+1) et exporte le modèle + les métriques.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLUMNS: List[str] = [
    "capacity_mbps",
    "utilization",
    "latency_ms",
    "packet_loss_pct",
    "util_roll_mean_3",
    "util_roll_std_3",
    "latency_roll_mean_3",
    "util_delta_1",
    "latency_delta_1",
]

LABEL_MAPPING = {"HEALTHY": 0, "WARNING": 1, "CRITICAL": 2}
INV_LABEL_MAPPING = {v: k for k, v in LABEL_MAPPING.items()}


def engineer_temporal_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """
    Calcule les indicateurs temporels (tendances et volatilité) par lien réseau.
    Si is_training=True, crée la cible future (target_status_t1).
    """
    df = df.sort_values(["link_id", "step"]).copy()

    grouped = df.groupby("link_id")

    # Moyennes et écarts-types glissants sur 3 intervalles (15 minutes)
    df["util_roll_mean_3"] = grouped["utilization"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    df["util_roll_std_3"] = grouped["utilization"].transform(
        lambda s: s.rolling(window=3, min_periods=1).std().fillna(0.0)
    )
    df["latency_roll_mean_3"] = grouped["latency_ms"].transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )

    # Vitesse de dégradation (dérivée première)
    df["util_delta_1"] = grouped["utilization"].diff().fillna(0.0)
    df["latency_delta_1"] = grouped["latency_ms"].diff().fillna(0.0)

    if is_training:
        # Cible : prédire l'état du lien au pas de temps suivant (t + 1)
        df["next_status"] = grouped["status"].shift(-1)
        df = df.dropna(subset=["next_status"]).copy()
        df["target"] = df["next_status"].map(LABEL_MAPPING).astype(int)

    return df


def train_and_evaluate(
    data_path: str = "data/raw/network_telemetry.csv",
    model_output_path: str = "models/incident_predictor.joblib",
    metrics_output_path: str = "models/metrics.json",
) -> Tuple[XGBClassifier, Dict]:
    """Entraîne le modèle XGBoost avec découpage temporel (sans fuite de données)."""
    logger.info(f"Chargement des données depuis {data_path}...")
    raw_df = pd.read_csv(data_path)

    df = engineer_temporal_features(raw_df, is_training=True)

    # Découpage temporel strict (80% passé pour train, 20% futur pour test)
    max_step = df["step"].max()
    split_step = int(max_step * 0.8)

    train_df = df[df["step"] <= split_step]
    test_df = df[df["step"] > split_step]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["target"]

    logger.info(f"Entraînement sur {len(X_train)} échantillons | Test sur {len(X_test)} échantillons...")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Évaluation
    y_pred = model.predict(X_test)
    f1_macro = round(float(f1_score(y_test, y_pred, average="macro")), 4)
    precision_macro = round(float(precision_score(y_test, y_pred, average="macro")), 4)
    recall_macro = round(float(recall_score(y_test, y_pred, average="macro")), 4)

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=["HEALTHY", "WARNING", "CRITICAL"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "f1_macro": f1_macro,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "feature_importances": {
            feat: round(float(imp), 4)
            for feat, imp in sorted(
                zip(FEATURE_COLUMNS, model.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )
        },
        "per_class": {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall": round(report[cls]["recall"], 4),
                "f1": round(report[cls]["f1-score"], 4),
            }
            for cls in ["HEALTHY", "WARNING", "CRITICAL"]
        },
    }

    Path(model_output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS, "labels": INV_LABEL_MAPPING}, model_output_path)

    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Modèle sauvegardé dans {model_output_path}")
    logger.info(f"Performances Test -> F1-Macro: {f1_macro} | Precision: {precision_macro} | Recall: {recall_macro}")
    return model, metrics


if __name__ == "__main__":
    train_and_evaluate()
