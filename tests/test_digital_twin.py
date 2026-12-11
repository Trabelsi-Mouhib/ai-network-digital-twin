"""Suite de tests unitaires pour le Jumeau Numérique Réseau et le moteur IA."""

import pandas as pd
import pytest

from src.engine.what_if_optimizer import DigitalTwinOptimizer
from src.ml.predictive_engine import engineer_temporal_features, train_and_evaluate
from src.simulator.network_twin import EnterpriseNetworkTwin, IncidentConfig


def test_topology_structure():
    twin = EnterpriseNetworkTwin(seed=42)
    assert twin.base_graph.number_of_nodes() == 10
    assert twin.base_graph.number_of_edges() == 14


def test_link_failure_simulation():
    twin = EnterpriseNetworkTwin(seed=42)
    target = ("CORE-PAR-01", "DIST-SUD-01")
    records = twin.simulate_step(
        step_idx=50,
        incident=IncidentConfig(incident_type="link_failure", target_edge=target),
    )
    df = pd.DataFrame(records)
    broken_row = df[df["link_id"] == "CORE-PAR-01<->DIST-SUD-01"].iloc[0]
    assert broken_row["status"] == "CRITICAL"
    assert broken_row["packet_loss_pct"] == 100.0


def test_end_to_end_ml_and_optimizer(tmp_path):
    twin = EnterpriseNetworkTwin(seed=42)
    df_raw = twin.generate_dataset(num_steps=400)
    csv_file = tmp_path / "telemetry.csv"
    model_file = tmp_path / "model.joblib"
    metrics_file = tmp_path / "metrics.json"
    df_raw.to_csv(csv_file, index=False)

    _, metrics = train_and_evaluate(
        data_path=str(csv_file),
        model_output_path=str(model_file),
        metrics_output_path=str(metrics_file),
    )
    assert 0.0 <= metrics["f1_macro"] <= 1.0

    optimizer = DigitalTwinOptimizer(model_path=str(model_file))
    sim_df = optimizer.run_what_if_simulation(
        incident_type="ddos", target_node="EDGE-CLOUD-01", severity=1.5
    )
    assert "predicted_next_status" in sim_df.columns
    assert "risk_score_pct" in sim_df.columns

    plan = optimizer.compute_remediation_plan(sim_df)
    assert isinstance(plan["action_required"], bool)
