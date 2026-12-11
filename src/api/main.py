"""
API REST FastAPI pour le Jumeau Numérique Réseau.
Expose la topologie, les métriques ML et la simulation prédictive What-If.
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.engine.what_if_optimizer import DigitalTwinOptimizer

app = FastAPI(
    title="AI Network Digital Twin API",
    description="API de simulation réseau, prédiction d'incidents (XGBoost) et reroutage OSPF intelligent.",
    version="1.0.0",
)

optimizer = DigitalTwinOptimizer()


class SimulationRequest(BaseModel):
    incident_type: str = Field(
        default="normal",
        description="Type d'incident : normal, congestion, ddos, link_failure",
    )
    target_edge: Optional[Tuple[str, str]] = Field(
        default=None,
        description="Paire de nœuds (ex: ['CORE-PAR-01', 'DIST-SUD-01'])",
    )
    target_node: Optional[str] = Field(
        default=None,
        description="Nœud cible pour DDoS (ex: 'EDGE-CLOUD-01')",
    )
    severity: float = Field(default=1.0, ge=0.5, le=2.0)
    step_idx: int = Field(default=72, ge=3, le=2880)


@app.get("/health")
def health_check():
    return {"status": "online", "service": "ai-network-digital-twin"}


@app.get("/metrics")
def get_model_metrics():
    metrics_path = Path("models/metrics.json")
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Fichier metrics.json introuvable.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/topology")
def get_topology():
    G = optimizer.twin.base_graph
    nodes = [
        {"id": n, "tier": d["tier"], "pos": d["pos"]}
        for n, d in G.nodes(data=True)
    ]
    edges = [
        {
            "source": u,
            "target": v,
            "capacity_mbps": d["capacity"],
            "base_latency_ms": d["base_latency"],
            "cost": d["cost"],
        }
        for u, v, d in G.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}


@app.post("/simulate")
def simulate_scenario(req: SimulationRequest):
    valid_types = {"normal", "congestion", "ddos", "link_failure"}
    if req.incident_type not in valid_types:
        raise HTTPException(status_code=400, detail=f"incident_type doit être dans {valid_types}")

    state_df = optimizer.run_what_if_simulation(
        incident_type=req.incident_type,
        target_edge=req.target_edge,
        target_node=req.target_node,
        severity=req.severity,
        step_idx=req.step_idx,
    )
    remediation = optimizer.compute_remediation_plan(state_df)

    return {
        "scenario": req.model_dump(),
        "remediation": remediation,
        "links_telemetry": state_df.to_dict(orient="records"),
    }
