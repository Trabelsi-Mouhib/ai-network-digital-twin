"""Suite de tests unitaires pour le Jumeau Numérique Réseau et le moteur IA hybride."""

import pandas as pd
import pytest

from src.engine.what_if_optimizer import DigitalTwinOptimizer
from src.ml.anomaly_autoencoder import train_autoencoder
from src.ml.predictive_engine import train_and_evaluate
from src.ml.st_gnn import train_and_benchmark_stgnn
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
    df_raw = twin.generate_dataset(num_steps=500)

    csv_file = tmp_path / "telemetry.csv"
    xgb_file = tmp_path / "xgb_model.joblib"
    metrics_file = tmp_path / "metrics.json"
    ae_file = tmp_path / "ae_model.pt"
    ae_scaler = tmp_path / "ae_scaler.joblib"
    gnn_file = tmp_path / "gnn_model.pt"
    bench_file = tmp_path / "benchmark.json"

    df_raw.to_csv(csv_file, index=False)

    # 1. Entraînement XGBoost
    _, metrics = train_and_evaluate(
        data_path=str(csv_file),
        model_output_path=str(xgb_file),
        metrics_output_path=str(metrics_file),
    )
    assert 0.0 <= metrics["f1_macro"] <= 1.0

    # 2. Entraînement Deep Autoencoder (PyTorch)
    ae_stats = train_autoencoder(
        data_path=str(csv_file),
        model_output_path=str(ae_file),
        scaler_output_path=str(ae_scaler),
        epochs=5,
    )
    assert "anomaly_threshold_mse" in ae_stats

    # 3. Entraînement Spatio-Temporal GNN (PyTorch)
    bench = train_and_benchmark_stgnn(
        data_path=str(csv_file),
        xgb_metrics_path=str(metrics_file),
        gnn_output_path=str(gnn_file),
        benchmark_output_path=str(bench_file),
        epochs=5,
    )
    assert len(bench["models"]) == 2

    # 4. Inférence hybride What-If + SHAP + Reroutage
    optimizer = DigitalTwinOptimizer(
        model_path=str(xgb_file),
        ae_model_path=str(ae_file),
        ae_scaler_path=str(ae_scaler),
        gnn_model_path=str(gnn_file),
    )
    sim_df = optimizer.run_what_if_simulation(
        incident_type="ddos", target_node="EDGE-CLOUD-01", severity=1.5
    )
    assert "predicted_next_status" in sim_df.columns
    assert "st_gnn_prediction" in sim_df.columns
    assert "shap_root_cause" in sim_df.columns
    assert "dl_anomaly_mse" in sim_df.columns

    plan = optimizer.compute_remediation_plan(sim_df)
    assert isinstance(plan["action_required"], bool)
