
# 🌐 AI Network Digital Twin — Predictive Simulation & Self-Healing Engine

[![CI - Network Digital Twin](https://github.com/Trabelsi-Mouhib/ai-network-digital-twin/actions/workflows/ci.yml/badge.svg)](https://github.com/Trabelsi-Mouhib/ai-network-digital-twin/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit)

> **Un Jumeau Numérique d'infrastructure réseau capable de simuler des topologies d'entreprise, d'anticiper les saturations et pannes avant leur apparition ($t+1$), et de calculer automatiquement des plans de reroutage OSPF.**

---

## 🎯 Problématique Métier & Solution

Dans les réseaux d'opérateurs télécoms et de data centers, la gestion réactive des incidents entraîne des pertes de paquets critiques et des cascades de saturation lors des basculements de trafic.

Ce projet implémente une boucle fermée **AIOps / Self-Healing** :

1. **Jumeau Numérique (`NetworkX` + Modèle de file d'attente $M/M/1$) :** Modélise une topologie hiérarchique à 10 routeurs (*Core, Distribution, Edge*), simule les cycles de trafic journaliers et injecte des scénarios de crise (coupure de fibre, congestion, attaque DDoS).

2. **IA Prédictive (`XGBoost` + Feature Engineering Temporel) :** Analyse les fenêtres glissantes de latence, d'utilisation de bande passante et leurs dérivées pour prédire l'état futur ($t+1$) de chaque lien avec un **F1-Score Macro de 0.88**.

3. **Moteur Décisionnel "What-If" & Traffic Engineering :** Simule l'impact d'une panne avant qu'elle ne survienne et recalcule dynamiquement les coûts OSPF pour délester les liens à haut risque.

4. **Architecture Découplée :** API REST prête pour la production (`FastAPI`) + Centre de Contrôle NOC interactif (`Streamlit` & `Plotly`).

---

## 🏗️ Architecture du Projet

```text
ai-network-digital-twin/
├── .github/workflows/ci.yml        # Intégration Continue (Tests automatisés Pytest)
├── src/
│   ├── simulator/network_twin.py   # Topologie NetworkX, routage OSPF & générateur de télémétrie
│   ├── ml/predictive_engine.py     # Feature engineering temporel & entraînement XGBoost
│   ├── engine/what_if_optimizer.py # Simulation What-If & calcul de reroutage préventif
│   └── api/main.py                 # API REST FastAPI (/simulate, /topology, /metrics)
├── dashboard/app.py                # Interface NOC interactive (Streamlit + Plotly)
├── tests/test_digital_twin.py      # Tests unitaires end-to-end
├── Dockerfile                      # Conteneurisation prête pour le Cloud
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
pip install -r requirements.txt

# 3. Générer les données télémétriques et entraîner le modèle IA
python3 src/simulator/network_twin.py
python3 src/ml/predictive_engine.py

# 4. Lancer le Dashboard NOC interactif
streamlit run dashboard/app.py

# (Optionnel) Lancer l'API REST FastAPI sur http://localhost:8000/docs
uvicorn src.api.main:app --reload
```

## 📊 Performances du Modèle Prédictif (Validation Temporelle)

Évaluation réalisée sur un découpage temporel strict (80 % passé / 20 % futur) sans fuite de données :

- **F1-Score Macro :** `0.8784`
- **Précision Macro :** `0.8810`
- **Rappel Macro :** `0.8763`
