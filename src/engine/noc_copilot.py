"""
Copilote Agentique NOC (AIOps Assistant).
Combine l'inspection des outils du Jumeau Numérique (télémétrie, SHAP, ST-GNN, reroutage OSPF)
avec un LLM (API compatible OpenAI/Groq/Gemini) ou un moteur expert déterministe hors-ligne.
"""

import json
import urllib.request
from typing import Dict, Optional
import pandas as pd


def generate_router_cli_commands(remediation_plan: Dict) -> str:
    """Outil 1 : Génère les commandes de configuration Cisco IOS-XR / FRRouting OSPF."""
    if not remediation_plan.get("action_required"):
        return "! Aucune modification de routage requise. Configuration OSPF nominale."

    lines = [
        "! ========================================================",
        "! PLAN DE REMÉDIATION AUTOMATISÉ — AI NETWORK DIGITAL TWIN",
        "! Protocole : OSPFv2 Traffic Engineering (Délestage préventif)",
        "! ========================================================",
        "configure terminal",
    ]
    for rec in remediation_plan["recommendations"]:
        u, v = rec["link_id"].split("<->")
        lines.extend(
            [
                f"! Alerte sur {rec['link_id']} | Risque IA: {rec['risk_score_pct']}% | Cause SHAP: {rec['shap_root_cause']}",
                f"router ospf 100",
                f" ! Action : {rec['recommended_action']}",
                f" interface Link-to-{v}",
                f"  ip ospf cost 400",
                f" exit",
            ]
        )
    lines.append("end\nwrite memory")
    return "\n".join(lines)


def build_network_context_summary(state_df: pd.DataFrame, remediation_plan: Dict) -> str:
    """Outil 2 : Extrait l'état critique du réseau pour le contexte du Copilote IA."""
    critical_links = state_df[
        (state_df["predicted_next_status"] != "HEALTHY")
        | (state_df["st_gnn_prediction"] != "HEALTHY")
        | (state_df["zero_day_alert"])
    ]
    summary_data = {
        "total_links": len(state_df),
        "avg_utilization_pct": round(float(state_df[state_df["packet_loss_pct"] < 99]["utilization"].mean() * 100), 1),
        "alerts_count": len(critical_links),
        "critical_links_details": critical_links[
            [
                "link_id",
                "utilization",
                "latency_ms",
                "predicted_next_status",
                "st_gnn_prediction",
                "risk_score_pct",
                "shap_root_cause",
            ]
        ].to_dict(orient="records"),
        "remediation_plan": remediation_plan,
    }
    return json.dumps(summary_data, indent=2, ensure_ascii=False)


def ask_noc_copilot(
    user_question: str,
    state_df: pd.DataFrame,
    remediation_plan: Dict,
    api_key: Optional[str] = None,
    provider: str = "Groq (Gratuit - Llama 3.3 70B)",
) -> Dict[str, str]:
    """
    Interroge le Copilote NOC. Si une clé API est fournie, appelle le LLM avec le contexte
    télémétrique en temps réel. Sinon, utilise le moteur de synthèse expert intégré.
    """
    context_json = build_network_context_summary(state_df, remediation_plan)
    cli_script = generate_router_cli_commands(remediation_plan)

    if api_key and api_key.strip():
        system_prompt = (
            "Tu es un Architecte Réseau Senior et Expert AIOps dans un centre d'opérations (NOC). "
            "Analyse la télémétrie JSON du Jumeau Numérique (prédictions XGBoost, ST-GNN, Deep Autoencoder et explications SHAP) "
            "et réponds précisément en français à l'ingénieur. Sois concis, technique et actionnable."
        )
        full_prompt = f"TÉLÉMÉTRIE TEMPS RÉEL DU JUMEAU NUMÉRIQUE :\n{context_json}\n\nQUESTION DE L'INGÉNIEUR :\n{user_question}"

        try:
            if "Groq" in provider:
                url = "https://api.groq.com/openai/v1/chat/completions"
                model_name = "llama-3.3-70b-versatile"
            else:
                url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
                model_name = "gemini-2.0-flash"

            payload = json.dumps(
                {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": full_prompt},
                    ],
                    "temperature": 0.2,
                }
            ).encode("utf-8")

            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key.strip()}",
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                answer = result["choices"][0]["message"]["content"]
                return {"response": answer, "cli_commands": cli_script, "mode": f"LLM Live ({model_name})"}
        except Exception as exc:
            fallback_note = f"*(Appel API échoué : {exc} — Bascule sur le moteur expert local)*\n\n"
    else:
        fallback_note = ""

    # Moteur expert déterministe (fonctionne 100% hors-ligne sans clé API)
    if not remediation_plan.get("action_required"):
        diagnosis = (
            f"{fallback_note}### ✅ Diagnostic NOC : Infrastructure Nominale\n"
            f"L'analyse conjointe du **ST-GNN**, de **XGBoost** et du **Deep Autoencoder PyTorch** "
            f"ne révèle aucune dérive critique pour la requête *« {user_question} »*.\n"
            f"- **Charge moyenne globale :** {round(float(state_df[state_df['packet_loss_pct'] < 99]['utilization'].mean() * 100), 1)} %\n"
            f"- **Recommandation :** Maintenir la topologie OSPF actuelle."
        )
    else:
        top_rec = remediation_plan["recommendations"][0]
        diagnosis = (
            f"{fallback_note}### 🚨 Diagnostic NOC & Analyse de Cause Racine (AIOps)\n"
            f"Suite à votre demande (*« {user_question} »*), le Jumeau Numérique signale **{len(remediation_plan['recommendations'])} lien(s) critique(s)** :\n\n"
            f"1. **Point de défaillance principal :** `{top_rec['link_id']}` (Charge actuelle : **{top_rec['current_util_pct']}%**, Risque IA : **{top_rec['risk_score_pct']}%**).\n"
            f"2. **Explicabilité SHAP :** Dégradation pilotée par `{top_rec['shap_root_cause']}`.\n"
            f"3. **Consensus Multi-Modèles :** XGBoost prédit `{top_rec['predicted_status']}` | ST-GNN prédit `{top_rec['st_gnn_prediction']}`.\n"
            f"4. **Action recommandée :** {top_rec['recommended_action']}.\n\n"
            f"Vous trouverez ci-dessous le **patch de configuration routeur OSPF** généré automatiquement pour délester le trafic."
        )

    return {"response": diagnosis, "cli_commands": cli_script, "mode": "Moteur Expert Local (Zero-API)"}
