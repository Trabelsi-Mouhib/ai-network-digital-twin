"""
Interface Interactive Streamlit — AI Network Digital Twin (NOC Command Center).
Intègre : Topologie interactive, XGBoost (t+1), Spatio-Temporal GNN (PyTorch GCN+GRU),
Deep Autoencoder (Zero-Day) et Explicabilité SHAP (XAI).
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.engine.what_if_optimizer import DigitalTwinOptimizer
from src.engine.noc_copilot import ask_noc_copilot
from src.ml.anomaly_autoencoder import train_autoencoder
from src.ml.predictive_engine import train_and_evaluate
from src.ml.st_gnn import train_and_benchmark_stgnn
from src.simulator.network_twin import EnterpriseNetworkTwin

st.set_page_config(
    page_title="AI Network Digital Twin | NOC",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_optimizer() -> DigitalTwinOptimizer:
    model_path = ROOT_DIR / "models" / "incident_predictor.joblib"
    ae_model_path = ROOT_DIR / "models" / "autoencoder_zero_day.pt"
    ae_scaler_path = ROOT_DIR / "models" / "ae_scaler.joblib"
    gnn_model_path = ROOT_DIR / "models" / "st_gnn_model.pt"
    data_path = ROOT_DIR / "data" / "raw" / "network_telemetry.csv"
    metrics_path = ROOT_DIR / "models" / "metrics.json"
    bench_path = ROOT_DIR / "models" / "benchmark.json"

    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        twin = EnterpriseNetworkTwin(seed=42)
        df = twin.generate_dataset(num_steps=2000)
        df.to_csv(data_path, index=False)

    if not model_path.exists():
        with st.spinner("Entraînement du modèle prédictif XGBoost..."):
            train_and_evaluate(
                data_path=str(data_path),
                model_output_path=str(model_path),
                metrics_output_path=str(metrics_path),
            )

    if not ae_model_path.exists():
        with st.spinner("Entraînement du Deep Autoencoder PyTorch..."):
            train_autoencoder(
                data_path=str(data_path),
                model_output_path=str(ae_model_path),
                scaler_output_path=str(ae_scaler_path),
            )

    if not gnn_model_path.exists():
        with st.spinner("Entraînement du Spatio-Temporal GNN (PyTorch)..."):
            train_and_benchmark_stgnn(
                data_path=str(data_path),
                xgb_metrics_path=str(metrics_path),
                gnn_output_path=str(gnn_model_path),
                benchmark_output_path=str(bench_path),
            )

    return DigitalTwinOptimizer(
        model_path=str(model_path),
        ae_model_path=str(ae_model_path),
        ae_scaler_path=str(ae_scaler_path),
        gnn_model_path=str(gnn_model_path),
    )


def build_network_figure(twin: EnterpriseNetworkTwin, state_df: pd.DataFrame) -> go.Figure:
    G = twin.base_graph
    fig = go.Figure()

    color_map = {
        "HEALTHY": "#10B981",
        "WARNING": "#F59E0B",
        "CRITICAL": "#EF4444",
    }

    for _, row in state_df.iterrows():
        u, v = row["source"], row["target"]
        x0, y0 = G.nodes[u]["pos"]
        x1, y1 = G.nodes[v]["pos"]

        pred_status = row["predicted_next_status"]
        gnn_status = row["st_gnn_prediction"]
        is_down = row["packet_loss_pct"] >= 99.0

        # Priorité d'alerte visuelle (Consensus XGBoost + ST-GNN)
        effective_status = pred_status
        if "CRITICAL" in (pred_status, gnn_status):
            effective_status = "CRITICAL"
        elif "WARNING" in (pred_status, gnn_status):
            effective_status = "WARNING"

        color = color_map.get(effective_status, "#94A3B8")
        if effective_status == "HEALTHY" and row["zero_day_alert"]:
            color = "#A855F7"

        dash_style = "dash" if is_down else "solid"
        width = 2.5 if is_down else max(2.5, min(8.0, row["utilization"] * 7))

        hover_text = (
            f"<b>Lien : {row['link_id']}</b><br>"
            f"Utilisation : {row['utilization']*100:.1f}% | Latence : {row['latency_ms']} ms<br>"
            f"<b>XGBoost (t+1) : {pred_status} ({row['risk_score_pct']}%)</b><br>"
            f"<b>ST-GNN Graph AI (t+1) : {gnn_status}</b><br>"
            f"<b>Autoencoder MSE : {row['dl_anomaly_mse']}</b><br>"
            f"Cause SHAP : {row['shap_root_cause']}"
        )

        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color=color, dash=dash_style),
                hoverinfo="text",
                text=hover_text,
                showlegend=False,
            )
        )

        mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
        label_txt = "COUPÉ" if is_down else f"{row['utilization']*100:.0f}%"
        fig.add_trace(
            go.Scatter(
                x=[mid_x],
                y=[mid_y],
                mode="text",
                text=[label_txt],
                textfont=dict(size=10, color="#F8FAFC"),
                hoverinfo="text",
                textposition="middle center",
                hovertext=hover_text,
                showlegend=False,
            )
        )

    tier_colors = {"core": "#3B82F6", "dist": "#8B5CF6", "edge": "#06B6D4"}
    tier_sizes = {"core": 34, "dist": 28, "edge": 24}

    for tier, label_name in [("core", "Core Routers"), ("dist", "Distribution"), ("edge", "Edge Gateways")]:
        tier_nodes = [n for n, d in G.nodes(data=True) if d["tier"] == tier]
        fig.add_trace(
            go.Scatter(
                x=[G.nodes[n]["pos"][0] for n in tier_nodes],
                y=[G.nodes[n]["pos"][1] for n in tier_nodes],
                mode="markers+text",
                name=label_name,
                marker=dict(
                    size=tier_sizes[tier],
                    color=tier_colors[tier],
                    line=dict(width=2, color="#FFFFFF"),
                ),
                text=tier_nodes,
                textposition="top center",
                textfont=dict(size=11, color="#E2E8F0"),
                hoverinfo="text",
                hovertext=[f"Équipement : {n} (Couche {tier.upper()})" for n in tier_nodes],
            )
        )

    fig.update_layout(
        template="plotly_dark",
        height=500,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0.0, 1.0]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0.05, 0.95]),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        plot_bgcolor="#0F172A",
        paper_bgcolor="#0F172A",
    )
    return fig


optimizer = load_optimizer()
all_edges = [f"{u}<->{v}" for u, v in optimizer.twin.base_graph.edges()]
edge_nodes = [n for n, d in optimizer.twin.base_graph.nodes(data=True) if d["tier"] == "edge"]

st.title("🌐 AI Network Digital Twin — NOC Command Center")
st.markdown(
    "Consensus Multi-Modèles : **Spatio-Temporal GNN (PyTorch GCN+GRU)** + **XGBoost (t+1)** + **Deep Autoencoder (Zero-Day)** + **SHAP**."
)

# --- BARRE LATÉRALE ---
st.sidebar.header("🎛️ Simulateur de Scénarios (What-If)")
hour_of_day = st.sidebar.slider("Heure simulée (Charge trafic)", 0, 23, 14)
step_idx = hour_of_day * 12 + 36

scenario_label = st.sidebar.selectbox(
    "Injecter un incident réseau :",
    [
        "Trafic Nominal (Normal)",
        "Coupure de Fibre / Lien (Link Failure)",
        "Congestion Critique sur un Lien",
        "Attaque DDoS sur Passerelle Edge",
    ],
)

target_edge = None
target_node = None
severity = 1.0

if scenario_label == "Coupure de Fibre / Lien (Link Failure)":
    incident_type = "link_failure"
    selected_edge_str = st.sidebar.selectbox("Lien à couper :", all_edges, index=3)
    target_edge = tuple(selected_edge_str.split("<->"))
elif scenario_label == "Congestion Critique sur un Lien":
    incident_type = "congestion"
    selected_edge_str = st.sidebar.selectbox("Lien congestionné :", all_edges, index=10)
    target_edge = tuple(selected_edge_str.split("<->"))
    severity = st.sidebar.slider("Intensité de la congestion", 0.8, 1.8, 1.3, 0.1)
elif scenario_label == "Attaque DDoS sur Passerelle Edge":
    incident_type = "ddos"
    target_node = st.sidebar.selectbox("Routeur Edge ciblé :", edge_nodes, index=2)
    severity = st.sidebar.slider("Volume de l'attaque (Multiplicateur)", 0.8, 2.0, 1.4, 0.1)
else:
    incident_type = "normal"

state_df = optimizer.run_what_if_simulation(
    incident_type=incident_type,
    target_edge=target_edge,
    target_node=target_node,
    severity=severity,
    step_idx=step_idx,
)
remediation = optimizer.compute_remediation_plan(state_df)

st.sidebar.divider()
st.sidebar.header("🤖 Copilote GenAI (Optionnel)")
llm_provider = st.sidebar.selectbox("Fournisseur LLM :", ["Groq (Gratuit - Llama 3.3 70B)", "Google Gemini (Gratuit - Flash)"])
llm_api_key = st.sidebar.text_input("Clé API (laisser vide = mode local) :", type="password")

# --- KPIS ---
col1, col2, col3, col4 = st.columns(4)
avg_util = state_df[state_df["packet_loss_pct"] < 99]["utilization"].mean() * 100
max_lat = state_df[state_df["packet_loss_pct"] < 99]["latency_ms"].max()
at_risk_count = len(state_df[state_df["predicted_next_status"].isin(["WARNING", "CRITICAL"])])
gnn_risk_count = len(state_df[state_df["st_gnn_prediction"].isin(["WARNING", "CRITICAL"])])

col1.metric("Charge Moyenne Réseau", f"{avg_util:.1f} %")
col2.metric("Latence Max (Liens Actifs)", f"{max_lat:.1f} ms")
col3.metric("Alertes XGBoost (Tabulaire)", f"{at_risk_count} / {len(state_df)}")
col4.metric("Alertes ST-GNN (Graph AI)", f"{gnn_risk_count} / {len(state_df)}")

# --- ONGLETS ---
tab_topo, tab_telemetry, tab_ml, tab_copilot = st.tabs(
    ["🗺️ Topologie & Remédiation XAI", "📊 Télémétrie & Consensus IA", "🧠 Deep Learning & Benchmarks", "🤖 Copilote Agentique NOC"]
)

with tab_topo:
    left_col, right_col = st.columns([2, 1])
    with left_col:
        st.subheader("Carte Prédictive de l'Infrastructure (Horizon t+1)")
        fig_net = build_network_figure(optimizer.twin, state_df)
        st.plotly_chart(fig_net, use_container_width=True)
        st.caption(
            "🟢 Sain | 🟠 Risque prédit | 🔴 Critique | 🟣 Anomalie Deep Learning | Pointillés = Lien coupé"
        )

    with right_col:
        st.subheader("🤖 Moteur Self-Healing & Diagnostic SHAP")
        if remediation["action_required"]:
            st.error(remediation["summary"])
            for rec in remediation["recommendations"]:
                badge = "🟣 ZERO-DAY" if rec["zero_day_alert"] else "⚠️ RISQUE"
                with st.expander(f"{badge} | {rec['link_id']} (Risque: {rec['risk_score_pct']}%)", expanded=True):
                    st.write(f"**Consensus :** XGBoost=`{rec['predicted_status']}` | ST-GNN=`{rec['st_gnn_prediction']}`")
                    st.write(f"**Cause Racine (SHAP) :** `{rec['shap_root_cause']}`")
                    st.info(rec["recommended_action"])
        else:
            st.success(remediation["summary"])
            st.markdown(
                "Les 3 moteurs (**ST-GNN**, **XGBoost** et **Deep Autoencoder**) confirment la stabilité nominale."
            )

with tab_telemetry:
    st.subheader("Télémétrie Temps Réel, Consensus ST-GNN/XGBoost et Causes Racines SHAP")
    display_cols = [
        "link_id",
        "utilization",
        "latency_ms",
        "predicted_next_status",
        "st_gnn_prediction",
        "risk_score_pct",
        "dl_anomaly_mse",
        "shap_root_cause",
    ]
    st.dataframe(state_df[display_cols], use_container_width=True, hide_index=True)

with tab_ml:
    st.subheader("Benchmark Scientifique : Tabular ML vs Spatio-Temporal Graph Neural Network")
    bench_file = ROOT_DIR / "models" / "benchmark.json"
    if bench_file.exists():
        with open(bench_file, "r", encoding="utf-8") as f:
            bench_data = pd.DataFrame(json.load(f)["models"])
        st.dataframe(bench_data, use_container_width=True, hide_index=True)

        bench_melted = bench_data.melt(
            id_vars=["Model"],
            value_vars=["F1_Macro", "Precision_Macro", "Recall_Macro"],
            var_name="Métrique",
            value_name="Score",
        )
        fig_bench = px.bar(
            bench_melted,
            x="Métrique",
            y="Score",
            color="Model",
            barmode="group",
            title="Comparaison des Performances de Prédiction (Validation Temporelle Stricte)",
            template="plotly_dark",
            range_y=[0.5, 1.0],
        )
        st.plotly_chart(fig_bench, use_container_width=True)

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        fig_ae = px.bar(
            state_df.sort_values("dl_anomaly_mse", ascending=True),
            x="dl_anomaly_mse",
            y="link_id",
            color="zero_day_alert",
            orientation="h",
            title="Erreur de Reconstruction Deep Autoencoder (MSE)",
            template="plotly_dark",
        )
        fig_ae.add_vline(
            x=optimizer.ae_detector.threshold,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text="Seuil Zero-Day",
        )
        st.plotly_chart(fig_ae, use_container_width=True)

    with col_b:
        metrics_file = ROOT_DIR / "models" / "metrics.json"
        if metrics_file.exists():
            with open(metrics_file, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            feat_imp = pd.DataFrame(
                list(metrics["feature_importances"].items()),
                columns=["Variable Télémétrique", "Importance"],
            ).sort_values("Importance", ascending=True)

            fig_imp = px.bar(
                feat_imp,
                x="Importance",
                y="Variable Télémétrique",
                orientation="h",
                title="Importance Globale des Variables (XGBoost)",
                template="plotly_dark",
            )
            st.plotly_chart(fig_imp, use_container_width=True)


with tab_copilot:
    st.subheader("🤖 Copilote Agentique NOC — Diagnostic & Génération CLI Routeur")
    st.markdown(
        "Posez une question en langage naturel sur l'état du réseau. L'agent inspecte les prédictions **ST-GNN / XGBoost**, "
        "les causes **SHAP** et génère les commandes **OSPF Traffic Engineering**."
    )
    user_q = st.text_input(
        "Votre question à l'assistant NOC :",
        value="Analyse les risques actuels sur le réseau et génère le plan de reroutage OSPF.",
    )
    if st.button("Lancer l'analyse Agentique", type="primary"):
        res_copilot = ask_noc_copilot(
            user_question=user_q,
            state_df=state_df,
            remediation_plan=remediation,
            api_key=llm_api_key,
            provider=llm_provider,
        )
        st.caption(f"Mode d'exécution : `{res_copilot['mode']}`")
        st.markdown(res_copilot["response"])
        st.subheader("📟 Configuration Routeur Générée (Cisco IOS / FRR OSPF)")
        st.code(res_copilot["cli_commands"], language="bash")
