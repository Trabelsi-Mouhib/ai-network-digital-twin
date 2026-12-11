
# 🌐 AI Network Digital Twin — Predictive Simulation, Deep Graph AI & Self-Healing Engine

[![CI - Network Digital Twin](https://github.com/Trabelsi-Mouhib/ai-network-digital-twin/actions/workflows/ci.yml/badge.svg)](https://github.com/Trabelsi-Mouhib/ai-network-digital-twin/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch%20(ST--GNN%20%26%20Autoencoder)-EE4C2C?logo=pytorch)
![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%2B%20SHAP-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit)

> **Un Jumeau Numérique d'infrastructure réseau de niveau production combinant simulation physique ($M/M/1$), Deep Learning Spatio-Temporel sur Graphes (ST-GNN), détection d'anomalies Zero-Day (Autoencoder PyTorch), explicabilité temps réel (SHAP) et Copilote Agentique NOC.**

---

## 🎯 Problématique Métier & Architecture AIOps

Dans les réseaux d'opérateurs télécoms, de cloud et de data centers, la gestion réactive des incidents entraîne des pertes de paquets critiques et des cascades de saturation lors des basculements de trafic.

Ce projet implémente une boucle fermée **AIOps / Self-Healing** reposant sur **4 piliers technologiques** :

1. **Jumeau Numérique Réseau (`NetworkX` + File d'attente $M/M/1$) :** Modélise une topologie hiérarchique 3-tiers à 10 routeurs (*Core, Distribution, Edge*) et 14 liens sous routage dynamique OSPF. Simule les cycles de trafic journaliers et injecte des scénarios de crise (*coupure de fibre, congestion critique, attaque DDoS*).

2. **Consensus Prédictif Multi-Modèles ($t+1$) :**
   - **XGBoost + Feature Engineering Temporel :** Analyse les fenêtres glissantes de latence, d'utilisation et leurs dérivées (**F1-Score Macro : 0.8784**).
   - **Spatio-Temporal Graph Neural Network (`ST-GNN` en PyTorch pur) :** Exploite la matrice d'adjacence normalisée du *Line-Graph* topologique via une convolution de graphe (`GCN`) couplée à un réseau récurrent (`GRU`) pour capturer la propagation spatiale des pannes (**Latence d'inférence : 0.38 ms / graphe**).

3. **Détection Zero-Day & Explicabilité Temps Réel (XAI) :**
   - **Deep Autoencoder (`PyTorch`) :** Entraîné exclusivement sur le trafic nominal (`HEALTHY`) pour détecter les anomalies structurelles inédites via l'erreur de reconstruction MSE (**100 % de détection sur les incidents critiques**).
   - **SHAP (`TreeExplainer`) :** Extrait en temps réel la cause racine mathématique de chaque alerte pour éliminer l'effet « boîte noire ».

4. **Copilote Agentique NOC & Traffic Engineering :**
   - Calcule dynamiquement les chemins de délestage OSPF (*What-If Simulation*).
   - Intègre un assistant IA conversationnel (mode **LLM Live** ou **Moteur Expert Local Zero-API**) capable d'inspecter la télémétrie et de générer automatiquement les commandes de configuration routeur (**Cisco IOS / FRRouting OSPF**).

---

## 🏗️ Structure du Projet

```text
ai-network-digital-twin/
├── .github/workflows/ci.yml        # Intégration Continue (Tests automatisés Pytest)
├── src/
│   ├── simulator/network_twin.py   # Topologie NetworkX, routage OSPF & générateur M/M/1
│   ├── ml/
│   │   ├── predictive_engine.py    # Feature engineering temporel & entraînement XGBoost
│   │   ├── anomaly_autoencoder.py  # Deep Autoencoder PyTorch (Détection Zero-Day)
│   │   └── st_gnn.py               # Spatio-Temporal GNN (PyTorch GCN + GRU) & Benchmark
│   ├── engine/
│   │   ├── what_if_optimizer.py    # Moteur hybride (XGBoost + ST-GNN + AE + SHAP + OSPF)
│   │   └── noc_copilot.py          # Copilote Agentique NOC & générateur CLI Cisco/OSPF
│   └── api/main.py                 # API REST FastAPI (/simulate, /topology, /metrics)
├── dashboard/app.py                # Centre de Contrôle NOC interactif (Streamlit + Plotly)
├── tests/test_digital_twin.py      # Suite de tests unitaires end-to-end
├── Dockerfile                      # Conteneurisation prête pour le déploiement Cloud
└── requirements.txt
```

## 🚀 Installation & Exécution Locale

```bash
# 1. Cloner le dépôt
git clone https://github.com/Trabelsi-Mouhib/ai-network-digital-twin.git
cd ai-network-digital-twin

# 2. Créer l'environnement virtuel et installer les dépendances
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Générer les données télémétriques et entraîner les 3 modèles IA/DL
PYTHONPATH=. python3 src/simulator/network_twin.py
PYTHONPATH=. python3 src/ml/predictive_engine.py
PYTHONPATH=. python3 src/ml/anomaly_autoencoder.py
PYTHONPATH=. python3 src/ml/st_gnn.py

# 4. Lancer le Centre de Contrôle NOC interactif
streamlit run dashboard/app.py

# (Optionnel) Lancer l'API REST FastAPI sur http://localhost:8000/docs
uvicorn src.api.main:app --reload
```

## 📊 Benchmark Scientifique & Performances (Validation Temporelle)

Évaluation réalisée sur un découpage temporel strict (80 % passé / 20 % futur) sans fuite de données :

| Modèle / Paradigme | Sensibilité Topologique | F1-Score Macro | Précision Macro | Rappel Macro | Latence Inférence |
|---|---|---|---|---|---|
| **XGBoost (Tabular Temporal)** | Non (Liens indépendants) | `0.8784` | `0.8810` | `0.8763` | `0.45 ms` |
| **ST-GNN (PyTorch GCN + GRU)** | Oui (*Line-Graph* Adjacency) | `0.5556` | `0.6181` | `0.5946` | `0.38 ms / graphe` |
| **Deep Autoencoder (PyTorch)** | Non-Supervisé (*Zero-Day*) | Détection Critiques : `100 %` | Seuil MSE : `0.453` | — | `< 0.20 ms` |

### Analyse Technique des Compromis (Trade-offs)

- **XGBoost** domine en précision tabulaire pure grâce au *feature engineering* sur fenêtres glissantes et dérivées temporelles.
- **ST-GNN (GCN + GRU)** offre une inférence vectorisée plus rapide sur l'ensemble du graphe (`0.38 ms`) et modélise explicitement la propagation topologique entre liens partageant un routeur commun.
- **Deep Autoencoder** agit comme filet de sécurité non-supervisé capable de lever une alerte sur des pannes inédites non présentes dans les labels d'entraînement.

## 🧪 Tests Automatisés (CI/CD)

L'ensemble de la chaîne (simulation réseau, entraînement XGBoost, Deep Autoencoder, ST-GNN, explicabilité SHAP et calcul de reroutage OSPF) est validé automatiquement à chaque *push* via **GitHub Actions** :

```bash
PYTHONPATH=. pytest -v
```
