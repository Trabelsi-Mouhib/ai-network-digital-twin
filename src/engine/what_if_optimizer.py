"""
Moteur décisionnel "What-If" & Optimisation de Routage (Self-Healing Network).
Combine :
1. Simulateur NetworkX (M/M/1)
2. XGBoost Prédictif (t+1) + Explicabilité SHAP en temps réel (XAI)
3. Deep Autoencoder PyTorch (Détection d'anomalies non-supervisée Zero-Day)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import shap

from src.ml.anomaly_autoencoder import ZeroDayDetector, train_autoencoder
from src.ml.predictive_engine import engineer_temporal_features
from src.simulator.network_twin import EnterpriseNetworkTwin, IncidentConfig

FEATURE_READABLE_NAMES = {
    "capacity_mbps": "Capacité lien",
    "utilization": "Taux d'utilisation",
    "latency_ms": "Latence instantanée",
    "packet_loss_pct": "Perte de paquets",
    "util_roll_mean_3": "Charge moyenne (15m)",
    "util_roll_std_3": "Instabilité charge (Std)",
    "latency_roll_mean_3": "Latence moyenne (15m)",
    "util_delta_1": "Accélération trafic",
    "latency_delta_1": "Dérive de latence",
}


class DigitalTwinOptimizer:
    """Orchestre la simulation prédictive hybride (XGBoost + Deep Autoencoder + SHAP)."""

    def __init__(
        self,
        model_path: str = "models/incident_predictor.joblib",
        ae_model_path: str = "models/autoencoder_zero_day.pt",
        ae_scaler_path: str = "models/ae_scaler.joblib",
    ):
        self.twin = EnterpriseNetworkTwin(seed=42)
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.features = artifact["features"]
        self.labels = artifact["labels"]

        # Initialisation de l'explainer SHAP (XAI)
        self.explainer = shap.TreeExplainer(self.model)

        # Initialisation du détecteur Deep Learning (Autoencoder)
        if not Path(ae_model_path).exists():
            train_autoencoder(
                model_output_path=ae_model_path,
                scaler_output_path=ae_scaler_path,
            )
        self.ae_detector = ZeroDayDetector(model_path=ae_model_path, scaler_path=ae_scaler_path)

    def _compute_shap_explanations(self, X_df: pd.DataFrame, preds: np.ndarray) -> List[str]:
        """Extrait les 2 facteurs SHAP les plus influents pour la classe prédite de chaque lien."""
        shap_vals = self.explainer.shap_values(X_df)
        explanations = []

        for idx in range(len(X_df)):
            pred_cls = int(preds[idx])
            # Gestion compatibilité format shap_values (liste de arrays ou array 3D)
            if isinstance(shap_vals, list):
                row_shap = shap_vals[pred_cls][idx]
            else:
                row_shap = shap_vals[idx, :, pred_cls]

            top_indices = np.argsort(np.abs(row_shap))[::-1][:2]
            reasons = []
            for feat_idx in top_indices:
                feat_name = FEATURE_READABLE_NAMES.get(self.features[feat_idx], self.features[feat_idx])
                val = row_shap[feat_idx]
                sign = "+" if val >= 0 else ""
                reasons.append(f"{feat_name} ({sign}{val:.2f})")
            explanations.append(" | ".join(reasons))

        return explanations

    def run_what_if_simulation(
        self,
        incident_type: str = "normal",
        target_edge: Optional[Tuple[str, str]] = None,
        target_node: Optional[str] = None,
        severity: float = 1.0,
        step_idx: int = 72,
    ) -> pd.DataFrame:
        """Exécute la simulation hybride (Supervisé + Deep Autoencoder + SHAP)."""
        history_records = []
        for offset in range(-3, 1):
            current_step = step_idx + offset
            inc = (
                IncidentConfig(incident_type, target_edge, target_node, severity)
                if offset == 0
                else IncidentConfig("normal")
            )
            history_records.extend(self.twin.simulate_step(current_step, inc))

        df_hist = pd.DataFrame(history_records)
        df_feat = engineer_temporal_features(df_hist, is_training=False)
        current_df = df_feat[df_feat["step"] == step_idx].copy().reset_index(drop=True)

        # 1. Prédiction supervisée XGBoost (t+1)
        probs = self.model.predict_proba(current_df[self.features])
        preds = np.argmax(probs, axis=1)

        current_df["predicted_next_status"] = [self.labels[p] for p in preds]
        current_df["risk_score_pct"] = np.round((probs[:, 1] + probs[:, 2]) * 100, 1)

        # 2. Explicabilité SHAP (XAI)
        current_df["shap_root_cause"] = self._compute_shap_explanations(
            current_df[self.features], preds
        )

        # 3. Détection Deep Learning non-supervisée (Autoencoder MSE)
        ae_mse, ae_anomaly = self.ae_detector.score_anomalies(current_df)
        current_df["dl_anomaly_mse"] = ae_mse
        current_df["zero_day_alert"] = ae_anomaly

        # Gestion lien coupé physiquement
        mask_down = current_df["packet_loss_pct"] >= 99.0
        current_df.loc[mask_down, "predicted_next_status"] = "CRITICAL"
        current_df.loc[mask_down, "risk_score_pct"] = 100.0
        current_df.loc[mask_down, "shap_root_cause"] = "Perte physique de signal (Link Down)"

        return current_df.sort_values("risk_score_pct", ascending=False)

    def compute_remediation_plan(self, state_df: pd.DataFrame) -> Dict:
        """Calcule le plan de reroutage OSPF pour les liens à risque ou en anomalie Deep Learning."""
        at_risk = state_df[
            (
                state_df["predicted_next_status"].isin(["WARNING", "CRITICAL"])
                | state_df["zero_day_alert"]
            )
            & (state_df["packet_loss_pct"] < 99.0)
        ]

        if at_risk.empty:
            return {
                "action_required": False,
                "summary": "Topologie stable (XGBoost & Deep Autoencoder nominal).",
                "recommendations": [],
            }

        recommendations: List[Dict] = []
        G_opt = self.twin.base_graph.copy()
        for _, row in state_df.iterrows():
            u, v = row["source"], row["target"]
            if row["packet_loss_pct"] >= 99.0 and G_opt.has_edge(u, v):
                G_opt.remove_edge(u, v)
            elif G_opt.has_edge(u, v):
                penalty = 1 + (row["utilization"] ** 3) * 50
                G_opt[u][v]["dynamic_cost"] = G_opt[u][v]["cost"] * penalty

        for _, row in at_risk.iterrows():
            u, v = row["source"], row["target"]
            alt_path_str = "Aucun chemin alternatif disponible"
            if G_opt.has_edge(u, v):
                temp_g = G_opt.copy()
                temp_g.remove_edge(u, v)
                if nx.has_path(temp_g, u, v):
                    alt_path = nx.shortest_path(temp_g, u, v, weight="dynamic_cost")
                    alt_path_str = " -> ".join(alt_path)

            recommendations.append(
                {
                    "link_id": row["link_id"],
                    "current_util_pct": round(row["utilization"] * 100, 1),
                    "predicted_status": row["predicted_next_status"],
                    "risk_score_pct": row["risk_score_pct"],
                    "dl_anomaly_mse": row["dl_anomaly_mse"],
                    "zero_day_alert": bool(row["zero_day_alert"]),
                    "shap_root_cause": row["shap_root_cause"],
                    "recommended_action": f"Augmenter coût OSPF sur {row['link_id']} (x4) -> Délester via : {alt_path_str}",
                }
            )

        return {
            "action_required": True,
            "summary": f"{len(recommendations)} lien(s) critique(s) ou anomalie(s) Zero-Day détecté(s).",
            "recommendations": recommendations,
        }
