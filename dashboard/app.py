"""
Interface Interactive Streamlit — AI Network Digital Twin (NOC Command Center).
Visualise la topologie en temps réel, exécute des simulations What-If,
affiche les prédictions XGBoost (t+1) et propose des plans de reroutage.
"""

import json
import sys
from pathlib import Path

# Assure que la racine du projet est dans le PYTHONPATH (indispensable pour Streamlit Cloud)
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.engine.what_if_optimizer import DigitalTwinOptimizer
from src.ml.predictive_engine import train_and_evaluate
from src.simulator.network_twin import EnterpriseNetworkTwin

st.set_page_config(
    page_title="AI Network Digital Twin | NOC",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_optimizer() -> DigitalTwinOptimizer:
    """Charge l'optimiseur (et génère/entraîne le modèle automatiquement si absent)."""
    model_path = ROOT_DIR / "models" / "incident_predictor.joblib"
    data_path = ROOT_DIR / "data" / "raw" / "network_telemetry.csv"
    metrics_path = ROOT_DIR / "models" / "metrics.json"

    if not model_path.exists():
        with st.spinner("Initialisation du Jumeau Numérique et entraînement du modèle IA..."):
            if not data_path.exists():
                data_path.parent.mkdir(parents=True, exist_ok=True)
                twin = EnterpriseNetworkTwin(seed=42)
                df = twin.generate_dataset(num_steps=2000)
                df.to_csv(data_path, index=False)
            train_and_evaluate(
                data_path=str(data_path),
                model_output_path=str(model_path),
                metrics_output_path=str(metrics_path),
            )
    return DigitalTwinOptimizer(model_path=str(model_path))


def build_network_figure(twin: EnterpriseNetworkTwin, state_df: pd.DataFrame) -> go.Figure:
    """Construit la visualisation interactive Plotly de la topologie réseau."""
    G = twin.base_graph
    fig = go.Figure()

    color_map = {
        "HEALTHY": "#10B981",   # Vert émeraude
        "WARNING": "#F59E0B",   # Orange ambré
        "CRITICAL": "#EF4444",  # Rouge alerte
    }

    # Tracé des liens (arêtes)
    for _, row in state_df.iterrows():
        u, v = row["source"], row["target"]
        x0, y0 = G.nodes[u]["pos"]
        x1, y1 = G.nodes[v]["pos"]

        pred_status = row["predicted_next_status"]
        is_down = row["packet_loss_pct"] >= 99.0
        color = color_map.get(pred_status, "#94A3B8")
        dash_style = "dash" if is_down else "solid"
        width = 2.5 if is_down else max(2.5, min(8.0, row["utilization"] * 7))

        hover_text = (
            f"<b>Lien : {row['link_id']}</b><br>"
            f"Capacité : {row['capacity_mbps']} Mbps<br>"
            f"Utilisation actuelle : {row['utilization']*100:.1f}%<br>"
            f"Latence : {row['latency_ms']} ms | Perte : {row['packet_loss_pct']}%<br>"
            f"<b>Prédiction IA (t+1) : {pred_status} (Risque : {row['risk_score_pct']}%)</b>"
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

        # Étiquette centrale sur chaque lien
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

    # Tracé des routeurs/switchs (nœuds)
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


# --- INTERFACE PRINCIPALE ---
optimizer = load_optimizer()
all_edges = [f"{u}<->{v}" for u, v in optimizer.twin.base_graph.edges()]
edge_nodes = [n for n, d in optimizer.twin.base_graph.nodes(data=True) if d["tier"] == "edge"]

st.title("🌐 AI Network Digital Twin — NOC Command Center")
st.markdown(
    "Simulation prédictive d'infrastructure réseau, détection proactive d'incidents (**XGBoost**) "
    "et ingénierie de trafic automatisée (**OSPF Traffic Engineering**)."
)

# --- BARRE LATÉRALE : CONTRÔLES WHAT-IF ---
st.sidebar.header("🎛️ Simulateur de Scénarios (What-If)")

hour_of_day = st.sidebar.slider("Heure simulée (Charge trafic)", 0, 23, 14)
step_idx = hour_of_day * 12 + 36  # Conversion en pas de 5 min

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

# Exécution de la simulation temps réel
state_df = optimizer.run_what_if_simulation(
    incident_type=incident_type,
    target_edge=target_edge,
    target_node=target_node,
    severity=severity,
    step_idx=step_idx,
)
remediation = optimizer.compute_remediation_plan(state_df)

# --- KPIS EN HAUT DE PAGE ---
col1, col2, col3, col4 = st.columns(4)
avg_util = state_df[state_df["packet_loss_pct"] < 99]["utilization"].mean() * 100
max_lat = state_df[state_df["packet_loss_pct"] < 99]["latency_ms"].max()
at_risk_count = len(state_df[state_df["predicted_next_status"].isin(["WARNING", "CRITICAL"])])
max_risk = state_df["risk_score_pct"].max()

col1.metric("Charge Moyenne Réseau", f"{avg_util:.1f} %")
col2.metric("Latence Max (Liens Actifs)", f"{max_lat:.1f} ms")
col3.metric("Liens à Risque (Prédiction t+1)", f"{at_risk_count} / {len(state_df)}")
col4.metric("Indice de Risque Max IA", f"{max_risk:.1f} %")

# --- ONGLETS PRINCIPAUX ---
tab_topo, tab_telemetry, tab_ml = st.tabs(
    ["🗺️ Topologie & Remédiation IA", "📊 Télémétrie Détaillée", "🧠 Performance & Explicabilité IA"]
)

with tab_topo:
    left_col, right_col = st.columns([2, 1])
    with left_col:
        st.subheader("Carte Prédictive de l'Infrastructure (Horizon t+1)")
        fig_net = build_network_figure(optimizer.twin, state_df)
        st.plotly_chart(fig_net, use_container_width=True)
        st.caption(
            "Légende liens : 🟢 Sain (HEALTHY) | 🟠 Risque prédit (WARNING) | 🔴 Saturation/Panne (CRITICAL) | Pointillés = Lien coupé"
        )

    with right_col:
        st.subheader("🤖 Moteur Self-Healing (Reroutage)")
        if remediation["action_required"]:
            st.error(remediation["summary"])
            for rec in remediation["recommendations"]:
                with st.expander(f"⚠️ {rec['link_id']} (Risque: {rec['risk_score_pct']}%)", expanded=True):
                    st.write(f"**Charge actuelle :** {rec['current_util_pct']}%")
                    st.write(f"**Statut futur prédit :** `{rec['predicted_status']}`")
                    st.info(rec["recommended_action"])
        else:
            st.success(remediation["summary"])
            st.markdown(
                "Le modèle prédictif n'anticipe aucune saturation au prochain pas de temps. "
                "La redondance OSPF absorbe correctement le trafic."
            )

with tab_telemetry:
    st.subheader("Métriques Télémétriques et Scores de Risque par Lien")
    display_cols = [
        "link_id",
        "capacity_mbps",
        "utilization",
        "latency_ms",
        "packet_loss_pct",
        "status",
        "predicted_next_status",
        "risk_score_pct",
    ]
    st.dataframe(state_df[display_cols], use_container_width=True, hide_index=True)

with tab_ml:
    st.subheader("Validation du Modèle Prédictif XGBoost")
    metrics_file = ROOT_DIR / "models" / "metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        m1, m2, m3 = st.columns(3)
        m1.metric("F1-Score Macro (Test)", f"{metrics['f1_macro']:.4f}")
        m2.metric("Précision Macro", f"{metrics['precision_macro']:.4f}")
        m3.metric("Rappel (Recall) Macro", f"{metrics['recall_macro']:.4f}")

        feat_imp = pd.DataFrame(
            list(metrics["feature_importances"].items()),
            columns=["Variable Télémétrique", "Importance"],
        ).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            feat_imp,
            x="Importance",
            y="Variable Télémétrique",
            orientation="h",
            title="Importance des Variables dans la Prédiction d'Incidents (Feature Importance)",
            template="plotly_dark",
        )
        st.plotly_chart(fig_imp, use_container_width=True)
