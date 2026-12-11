"""
Moteur de Jumeau Numérique Réseau (Network Digital Twin Core).
Modélise une topologie d'entreprise/opérateur, simule le routage dynamique (OSPF-like)
et génère des métriques télémétriques avec injection d'incidents réalistes.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class IncidentConfig:
    incident_type: str  # "normal", "congestion", "ddos", "link_failure"
    target_edge: Optional[Tuple[str, str]] = None
    target_node: Optional[str] = None
    severity: float = 1.0


class EnterpriseNetworkTwin:
    """Représentation numérique d'une infrastructure réseau."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.graph = self._build_enterprise_topology()
        self.base_graph = self.graph.copy()

    def _build_enterprise_topology(self) -> nx.Graph:
        """Construit une topologie hiérarchique réaliste (Core -> Distribution -> Edge)."""
        G = nx.Graph()

        # Définition des nœuds avec coordonnées (x, y) pour la visualisation
        nodes = [
            ("CORE-PAR-01", {"tier": "core", "pos": (0.4, 0.8), "cpu_cap": 100}),
            ("CORE-PAR-02", {"tier": "core", "pos": (0.6, 0.8), "cpu_cap": 100}),
            ("DIST-NORD-01", {"tier": "dist", "pos": (0.2, 0.5), "cpu_cap": 100}),
            ("DIST-SUD-01", {"tier": "dist", "pos": (0.5, 0.5), "cpu_cap": 100}),
            ("DIST-EST-01", {"tier": "dist", "pos": (0.8, 0.5), "cpu_cap": 100}),
            ("EDGE-DC-01", {"tier": "edge", "pos": (0.1, 0.2), "cpu_cap": 100}),
            ("EDGE-DC-02", {"tier": "edge", "pos": (0.3, 0.2), "cpu_cap": 100}),
            ("EDGE-CLOUD-01", {"tier": "edge", "pos": (0.5, 0.2), "cpu_cap": 100}),
            ("EDGE-SITE-A", {"tier": "edge", "pos": (0.7, 0.2), "cpu_cap": 100}),
            ("EDGE-SITE-B", {"tier": "edge", "pos": (0.9, 0.2), "cpu_cap": 100}),
        ]
        G.add_nodes_from(nodes)

        # Définition des liens (capacité en Mbps, latence de base en ms, coût OSPF)
        links = [
            # Backbone Core (Haute capacité)
            ("CORE-PAR-01", "CORE-PAR-02", {"capacity": 10000, "base_latency": 1.2, "cost": 1}),
            # Core vers Distribution (Redondance croisée)
            ("CORE-PAR-01", "DIST-NORD-01", {"capacity": 5000, "base_latency": 2.5, "cost": 2}),
            ("CORE-PAR-01", "DIST-SUD-01", {"capacity": 5000, "base_latency": 3.0, "cost": 2}),
            ("CORE-PAR-02", "DIST-SUD-01", {"capacity": 5000, "base_latency": 2.8, "cost": 2}),
            ("CORE-PAR-02", "DIST-EST-01", {"capacity": 5000, "base_latency": 3.2, "cost": 2}),
            ("DIST-NORD-01", "DIST-SUD-01", {"capacity": 2500, "base_latency": 4.0, "cost": 4}),
            ("DIST-SUD-01", "DIST-EST-01", {"capacity": 2500, "base_latency": 4.2, "cost": 4}),
            # Distribution vers Edge
            ("DIST-NORD-01", "EDGE-DC-01", {"capacity": 1000, "base_latency": 5.0, "cost": 5}),
            ("DIST-NORD-01", "EDGE-DC-02", {"capacity": 1000, "base_latency": 5.5, "cost": 5}),
            ("DIST-SUD-01", "EDGE-DC-02", {"capacity": 1000, "base_latency": 6.0, "cost": 6}),
            ("DIST-SUD-01", "EDGE-CLOUD-01", {"capacity": 2000, "base_latency": 4.5, "cost": 3}),
            ("DIST-EST-01", "EDGE-CLOUD-01", {"capacity": 1000, "base_latency": 6.5, "cost": 6}),
            ("DIST-EST-01", "EDGE-SITE-A", {"capacity": 1000, "base_latency": 5.0, "cost": 5}),
            ("DIST-EST-01", "EDGE-SITE-B", {"capacity": 1000, "base_latency": 5.8, "cost": 5}),
        ]
        G.add_edges_from(links)
        return G

    def reset_topology(self) -> None:
        """Restaure l'état sain initial du réseau."""
        self.graph = self.base_graph.copy()

    def simulate_step(
        self, step_idx: int, incident: Optional[IncidentConfig] = None
    ) -> List[Dict]:
        """
        Simule un pas de temps (ex: tranche de 5 minutes) et calcule la charge,
        la latence (loi de file d'attente M/M/1) et la perte de paquets par lien.
        """
        self.reset_topology()
        incident = incident or IncidentConfig(incident_type="normal")

        # Si coupure de lien, on retire le lien -> le routage va basculer ailleurs !
        broken_edge = None
        if incident.incident_type == "link_failure" and incident.target_edge:
            u, v = incident.target_edge
            if self.graph.has_edge(u, v):
                self.graph.remove_edge(u, v)
                broken_edge = (u, v)

        # Cycle journalier sinusoïdal (288 pas de 5 min = 24h)
        hour_factor = 0.55 + 0.35 * np.sin(2 * np.pi * (step_idx % 288) / 288)

        # Initialisation du trafic par lien
        edge_loads = {edge: 0.0 for edge in self.graph.edges()}
        edge_nodes = [n for n, d in self.graph.nodes(data=True) if d["tier"] == "edge"]

        # Génération de flux entre tous les sites Edge (matrice de trafic)
        for i, src in enumerate(edge_nodes):
            for dst in edge_nodes[i + 1 :]:
                base_flow = self.rng.uniform(80, 180) * hour_factor

                # Injection DDoS sur un nœud cible
                if incident.incident_type == "ddos" and incident.target_node in (src, dst):
                    base_flow += 650 * incident.severity

                try:
                    path = nx.shortest_path(self.graph, source=src, target=dst, weight="cost")
                    for u, v in zip(path[:-1], path[1:]):
                        edge_key = (u, v) if (u, v) in edge_loads else (v, u)
                        edge_loads[edge_key] += base_flow
                except nx.NetworkXNoPath:
                    pass

        records = []
        # Calcul des métriques télémétriques pour tous les liens (y compris le lien coupé)
        for u, v, data in self.base_graph.edges(data=True):
            is_down = (
                broken_edge is not None
                and ((u, v) == broken_edge or (v, u) == broken_edge)
            )
            capacity = data["capacity"]
            base_lat = data["base_latency"]

            if is_down:
                utilization = 0.0
                latency = 999.0
                packet_loss = 100.0
                status = "CRITICAL"
            else:
                edge_key = (u, v) if (u, v) in edge_loads else (v, u)
                load = edge_loads[edge_key] + self.rng.normal(0, 15)

                # Injection congestion directe sur un lien
                if (
                    incident.incident_type == "congestion"
                    and incident.target_edge
                    and set(incident.target_edge) == {u, v}
                ):
                    load += capacity * 0.55 * incident.severity

                load = max(10.0, load)
                utilization = min(1.05, load / capacity)

                # Modèle de file d'attente M/M/1 : la latence explose quand utilization -> 1
                effective_util = min(0.96, utilization)
                queue_delay = (effective_util / (1.0 - effective_util)) * 4.5
                latency = round(base_lat + queue_delay + abs(self.rng.normal(0, 0.3)), 2)

                # Perte de paquets si utilisation > 80%
                packet_loss = (
                    round(max(0.0, (utilization - 0.80) * 45 + self.rng.uniform(0, 0.5)), 2)
                    if utilization > 0.80
                    else round(abs(self.rng.normal(0, 0.02)), 3)
                )

                if utilization >= 0.85 or packet_loss > 2.0:
                    status = "CRITICAL"
                elif utilization >= 0.70 or latency > base_lat * 2.5:
                    status = "WARNING"
                else:
                    status = "HEALTHY"

            records.append(
                {
                    "step": step_idx,
                    "link_id": f"{u}<->{v}",
                    "source": u,
                    "target": v,
                    "capacity_mbps": capacity,
                    "utilization": round(utilization, 4),
                    "latency_ms": latency,
                    "packet_loss_pct": packet_loss,
                    "incident_type": incident.incident_type,
                    "status": status,
                }
            )

        return records

    def generate_dataset(self, num_steps: int = 2000) -> pd.DataFrame:
        """Génère un dataset historique complet avec épisodes normaux et incidents."""
        logger.info(f"Démarrage de la simulation sur {num_steps} pas de temps...")
        all_records = []
        edges = list(self.base_graph.edges())
        edge_nodes = [n for n, d in self.base_graph.nodes(data=True) if d["tier"] == "edge"]

        current_incident = IncidentConfig("normal")
        incident_remaining = 0

        for step in range(num_steps):
            if incident_remaining <= 0:
                # 25% de chance de déclencher un épisode d'incident durant 8 à 20 pas
                if self.rng.random() < 0.25:
                    inc_type = self.rng.choice(["congestion", "ddos", "link_failure"])
                    target_e = edges[self.rng.integers(0, len(edges))]
                    target_n = edge_nodes[self.rng.integers(0, len(edge_nodes))]
                    current_incident = IncidentConfig(
                        incident_type=inc_type,
                        target_edge=target_e,
                        target_node=target_n,
                        severity=float(self.rng.uniform(0.8, 1.3)),
                    )
                    incident_remaining = int(self.rng.integers(8, 20))
                else:
                    current_incident = IncidentConfig("normal")
                    incident_remaining = int(self.rng.integers(15, 40))

            step_records = self.simulate_step(step, current_incident)
            all_records.extend(step_records)
            incident_remaining -= 1

        df = pd.DataFrame(all_records)
        logger.info(f"Simulation terminée : {len(df)} enregistrements générés.")
        return df


if __name__ == "__main__":
    twin = EnterpriseNetworkTwin(seed=42)
    df_telemetry = twin.generate_dataset(num_steps=3000)
    output_path = "data/raw/network_telemetry.csv"
    df_telemetry.to_csv(output_path, index=False)
    print(f"\nDataset sauvegardé dans {output_path}")
    print("\nRépartition des états réseau :")
    print(df_telemetry["status"].value_counts())
