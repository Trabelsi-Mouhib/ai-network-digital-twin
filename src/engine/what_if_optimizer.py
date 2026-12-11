"""
Moteur décisionnel "What-If" & Optimisation de Routage (Self-Healing Network).
Combine le simulateur NetworkX et le modèle XGBoost pour anticiper les cascades
de pannes et calculer un plan de reroutage préventif.
"""

from typing import Dict, List, Optional, Tuple
import joblib
import networkx as nx
import numpy as np
import pandas as pd

from src.ml.predictive_engine import engineer_temporal_features
from src.simulator.network_twin import EnterpriseNetworkTwin, IncidentConfig


class DigitalTwinOptimizer:
    """Orchestre la simulation prédictive et le reroutage intelligent."""

    def __init__(self, model_path: str = "models/incident_predictor.joblib"):
        self.twin = EnterpriseNetworkTwin(seed=42)
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.features = artifact["features"]
        self.labels = artifact["labels"]

    def run_what_if_simulation(
        self,
        incident_type: str = "normal",
        target_edge: Optional[Tuple[str, str]] = None,
        target_node: Optional[str] = None,
        severity: float = 1.0,
        step_idx: int = 72,
    ) -> pd.DataFrame:
        """
        Simule une séquence récente (4 pas de temps) aboutissant au scénario choisi,
        puis utilise l'IA pour prédire l'état futur (t+1) de chaque lien.
        """
        history_records = []
        # 3 pas normaux pour initialiser l'historique glissant, puis le scénario à t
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

        # On ne garde que l'instant présent (step == step_idx) pour la prédiction t+1
        current_df = df_feat[df_feat["step"] == step_idx].copy()

        probs = self.model.predict_proba(current_df[self.features])
        preds = np.argmax(probs, axis=1)

        current_df["predicted_next_status"] = [self.labels[p] for p in preds]
        current_df["risk_score_pct"] = np.round((probs[:, 1] + probs[:, 2]) * 100, 1)

        # Si le lien est déjà physiquement coupé, le statut futur reste CRITICAL
        mask_down = current_df["packet_loss_pct"] >= 99.0
        current_df.loc[mask_down, "predicted_next_status"] = "CRITICAL"
        current_df.loc[mask_down, "risk_score_pct"] = 100.0

        return current_df.sort_values("risk_score_pct", ascending=False)

    def compute_remediation_plan(self, state_df: pd.DataFrame) -> Dict:
        """
        Calcule des ajustements de métriques OSPF (traffic engineering) pour dévier
        le trafic des liens à haut risque vers des chemins alternatifs.
        """
        at_risk = state_df[
            (state_df["predicted_next_status"].isin(["WARNING", "CRITICAL"]))
            & (state_df["packet_loss_pct"] < 99.0)
        ]

        if at_risk.empty:
            return {
                "action_required": False,
                "summary": "Topologie stable. Aucun reroutage préventif nécessaire.",
                "recommendations": [],
            }

        recommendations: List[Dict] = []
        # Construction d'un graphe pondéré par la charge actuelle pour trouver des détours
        G_opt = self.twin.base_graph.copy()
        for _, row in state_df.iterrows():
            u, v = row["source"], row["target"]
            if row["packet_loss_pct"] >= 99.0 and G_opt.has_edge(u, v):
                G_opt.remove_edge(u, v)
            elif G_opt.has_edge(u, v):
                # Pénalise fortement le coût des liens chargés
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
                    "recommended_action": f"Augmenter coût OSPF sur {row['link_id']} (x4) pour délester vers : {alt_path_str}",
                }
            )

        return {
            "action_required": True,
            "summary": f"{len(recommendations)} lien(s) à risque détecté(s) à t+1. Plan de reroutage calculé.",
            "recommendations": recommendations,
        }


if __name__ == "__main__":
    optimizer = DigitalTwinOptimizer()
    print("=== Simulation What-If : Coupure du lien CORE-PAR-01 <-> DIST-SUD-01 ===")
    res = optimizer.run_what_if_simulation(
        incident_type="link_failure",
        target_edge=("CORE-PAR-01", "DIST-SUD-01"),
        severity=1.2,
    )
    print(res[["link_id", "utilization", "latency_ms", "status", "predicted_next_status", "risk_score_pct"]].head(6))
    print("\n=== Plan de remédiation IA ===")
    plan = optimizer.compute_remediation_plan(res)
    print(plan["summary"])
    for rec in plan["recommendations"]:
        print("-", rec["recommended_action"])
