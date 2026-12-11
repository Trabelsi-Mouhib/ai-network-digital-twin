"""
Moteur décisionnel "What-If" & Optimisation de Routage (Self-Healing Network).
Combine 3 paradigmes IA :
1. XGBoost Prédictif (t+1) + Explicabilité SHAP (XAI)
2. Spatio-Temporal Graph Neural Network (ST-GNN PyTorch GCN + GRU)
3. Deep Autoencoder PyTorch (Détection non-supervisée Zero-Day)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import shap
import torch

from src.ml.anomaly_autoencoder import ZeroDayDetector, train_autoencoder
from src.ml.predictive_engine import engineer_temporal_features
from src.ml.st_gnn import SpatioTemporalGNN, train_and_benchmark_stgnn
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
    """Orchestre la simulation prédictive multi-modèles (XGBoost + ST-GNN + Autoencoder + SHAP)."""

    def __init__(
        self,
        model_path: str = "models/incident_predictor.joblib",
        ae_model_path: str = "models/autoencoder_zero_day.pt",
        ae_scaler_path: str = "models/ae_scaler.joblib",
        gnn_model_path: str = "models/st_gnn_model.pt",
    ):
        self.twin = EnterpriseNetworkTwin(seed=42)
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.features = artifact["features"]
        self.labels = artifact["labels"]

        self.explainer = shap.TreeExplainer(self.model)

        if not Path(ae_model_path).exists():
            train_autoencoder(model_output_path=ae_model_path, scaler_output_path=ae_scaler_path)
        self.ae_detector = ZeroDayDetector(model_path=ae_model_path, scaler_path=ae_scaler_path)

        if not Path(gnn_model_path).exists():
            train_and_benchmark_stgnn(gnn_output_path=gnn_model_path)
        gnn_ckpt = torch.load(gnn_model_path, map_location="cpu", weights_only=False)
        self.gnn_model = SpatioTemporalGNN(num_features=gnn_ckpt["num_features"], hidden_dim=32, num_classes=3)
        self.gnn_model.load_state_dict(gnn_ckpt["state_dict"])
        self.gnn_model.eval()
        self.gnn_adj = gnn_ckpt["adj_norm"]
        self.gnn_link_order = gnn_ckpt["link_order"]
        self.gnn_mean = gnn_ckpt["scaler_mean"]
        self.gnn_scale = gnn_ckpt["scaler_scale"]

    def _predict_stgnn(self, df_feat: pd.DataFrame) -> Dict[str, str]:
        """Exécute l'inférence spatio-temporelle sur la séquence de 4 graphes."""
        steps = sorted(df_feat["step"].unique())
        df_idx = df_feat.set_index(["step", "link_id"])
        seq_tensor = np.zeros((1, len(steps), len(self.gnn_link_order), len(self.features)), dtype=np.float32)

        for s_i, st in enumerate(steps):
            for l_i, lid in enumerate(self.gnn_link_order):
                vals = df_idx.loc[(st, lid)][self.features].values.astype(np.float32)
                seq_tensor[0, s_i, l_i, :] = (vals - self.gnn_mean) / self.gnn_scale

        with torch.no_grad():
            logits = self.gnn_model(torch.tensor(seq_tensor), self.gnn_adj)
            preds = torch.argmax(logits[0], dim=-1).numpy()

        return {lid: self.labels[int(preds[i])] for i, lid in enumerate(self.gnn_link_order)}

    def _compute_shap_explanations(self, X_df: pd.DataFrame, preds: np.ndarray) -> List[str]:
        shap_vals = self.explainer.shap_values(X_df)
        explanations = []

        for idx in range(len(X_df)):
            pred_cls = int(preds[idx])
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

        # Inférence ST-GNN sur la séquence spatio-temporelle complète
        gnn_preds_map = self._predict_stgnn(df_feat)

        current_df = df_feat[df_feat["step"] == step_idx].copy().reset_index(drop=True)

        # 1. Prédiction supervisée XGBoost (t+1)
        probs = self.model.predict_proba(current_df[self.features])
        preds = np.argmax(probs, axis=1)

        current_df["predicted_next_status"] = [self.labels[p] for p in preds]
        current_df["st_gnn_prediction"] = current_df["link_id"].map(gnn_preds_map)
        current_df["risk_score_pct"] = np.round((probs[:, 1] + probs[:, 2]) * 100, 1)

        # 2. Explicabilité SHAP (XAI)
        current_df["shap_root_cause"] = self._compute_shap_explanations(
            current_df[self.features], preds
        )

        # 3. Détection Deep Learning non-supervisée (Autoencoder MSE)
        ae_mse, ae_anomaly = self.ae_detector.score_anomalies(current_df)
        current_df["dl_anomaly_mse"] = ae_mse
        current_df["zero_day_alert"] = ae_anomaly

        mask_down = current_df["packet_loss_pct"] >= 99.0
        current_df.loc[mask_down, "predicted_next_status"] = "CRITICAL"
        current_df.loc[mask_down, "st_gnn_prediction"] = "CRITICAL"
        current_df.loc[mask_down, "risk_score_pct"] = 100.0
        current_df.loc[mask_down, "shap_root_cause"] = "Perte physique de signal (Link Down)"

        return current_df.sort_values("risk_score_pct", ascending=False)

    def compute_remediation_plan(self, state_df: pd.DataFrame) -> Dict:
        at_risk = state_df[
            (
                state_df["predicted_next_status"].isin(["WARNING", "CRITICAL"])
                | state_df["st_gnn_prediction"].isin(["WARNING", "CRITICAL"])
                | state_df["zero_day_alert"]
            )
            & (state_df["packet_loss_pct"] < 99.0)
        ]

        if at_risk.empty:
            return {
                "action_required": False,
                "summary": "Topologie stable (XGBoost, ST-GNN & Deep Autoencoder nominal).",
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
                    "st_gnn_prediction": row["st_gnn_prediction"],
                    "risk_score_pct": row["risk_score_pct"],
                    "dl_anomaly_mse": row["dl_anomaly_mse"],
                    "zero_day_alert": bool(row["zero_day_alert"]),
                    "shap_root_cause": row["shap_root_cause"],
                    "recommended_action": f"Augmenter coût OSPF sur {row['link_id']} (x4) -> Délester via : {alt_path_str}",
                }
            )

        return {
            "action_required": True,
            "summary": f"{len(recommendations)} lien(s) critique(s) ou anomalie(s) détecté(s) par le consensus IA.",
            "recommendations": recommendations,
        }
