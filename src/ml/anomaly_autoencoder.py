"""
Modèle Deep Learning (Autoencoder PyTorch) pour la détection d'anomalies Zero-Day.
Entraîné exclusivement sur le trafic nominal (HEALTHY) pour apprendre la variété
normale du réseau et détecter toute déviation structurelle inédite via l'erreur MSE.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.ml.predictive_engine import FEATURE_COLUMNS, engineer_temporal_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class TelemetryAutoencoder(nn.Module):
    """Architecture Deep Autoencoder symétrique avec goulot d'étranglement (Bottleneck)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Linear(16, 8),
            nn.GELU(),
            nn.Linear(8, 3),  # Espace latent compressé (3 dimensions)
        )
        self.decoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.GELU(),
            nn.Linear(8, 16),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed


def train_autoencoder(
    data_path: str = "data/raw/network_telemetry.csv",
    model_output_path: str = "models/autoencoder_zero_day.pt",
    scaler_output_path: str = "models/ae_scaler.joblib",
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> Dict:
    """Entraîne l'Autoencoder uniquement sur les séquences saines (HEALTHY)."""
    torch.manual_seed(42)
    np.random.seed(42)

    logger.info("Préparation des données saines pour l'Autoencoder Deep Learning...")
    if not Path(data_path).exists():
        Path(data_path).parent.mkdir(parents=True, exist_ok=True)
        from src.simulator.network_twin import EnterpriseNetworkTwin
        EnterpriseNetworkTwin(seed=42).generate_dataset(num_steps=800).to_csv(data_path, index=False)
    raw_df = pd.read_csv(data_path)
    df = engineer_temporal_features(raw_df, is_training=False)

    # Filtrage strict : on n'entraîne QUE sur le comportement sain
    healthy_df = df[df["status"] == "HEALTHY"].copy()
    max_step = healthy_df["step"].max()
    split_step = int(max_step * 0.8)

    train_df = healthy_df[healthy_df["step"] <= split_step]
    val_df = healthy_df[healthy_df["step"] > split_step]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS].values)
    X_val = scaler.transform(val_df[FEATURE_COLUMNS].values)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    device = torch.device("cpu")
    model = TelemetryAutoencoder(input_dim=len(FEATURE_COLUMNS)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        if epoch % 5 == 0 or epoch == 1:
            avg_loss = total_loss / len(X_train)
            logger.info(f"Epoch [{epoch}/{epochs}] - Reconstruction MSE Loss: {avg_loss:.5f}")

    # Calcul du seuil d'anomalie sur les données saines de validation (98.5e percentile)
    model.eval()
    with torch.no_grad():
        val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
        val_recon = model(val_tensor)
        val_mse = torch.mean((val_tensor - val_recon) ** 2, dim=1).numpy()

    threshold = float(np.percentile(val_mse, 98.5))

    # Évaluation de la capacité de détection sur les incidents réels du dataset
    all_scaled = scaler.transform(df[FEATURE_COLUMNS].values)
    with torch.no_grad():
        all_tensor = torch.tensor(all_scaled, dtype=torch.float32).to(device)
        all_recon = model(all_tensor)
        all_mse = torch.mean((all_tensor - all_recon) ** 2, dim=1).numpy()

    df["ae_mse"] = all_mse
    df["ae_anomaly"] = df["ae_mse"] > threshold
    critical_recall = float(df[df["status"] == "CRITICAL"]["ae_anomaly"].mean())

    Path(model_output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": len(FEATURE_COLUMNS),
            "threshold": threshold,
            "features": FEATURE_COLUMNS,
        },
        model_output_path,
    )
    joblib.dump(scaler, scaler_output_path)

    ae_stats = {
        "architecture": "Deep Autoencoder (9 -> 16 -> 8 -> 3 -> 8 -> 16 -> 9, GELU + BatchNorm)",
        "anomaly_threshold_mse": round(threshold, 5),
        "critical_incident_detection_rate": round(critical_recall, 4),
    }
    logger.info(f"Autoencoder sauvegardé. Seuil MSE: {threshold:.5f} | Détection incidents critiques: {critical_recall*100:.1f}%")
    return ae_stats


class ZeroDayDetector:
    """Inférence temps réel de l'Autoencoder PyTorch."""

    def __init__(
        self,
        model_path: str = "models/autoencoder_zero_day.pt",
        scaler_path: str = "models/ae_scaler.joblib",
    ):
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model = TelemetryAutoencoder(input_dim=checkpoint["input_dim"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.threshold = checkpoint["threshold"]
        self.features = checkpoint["features"]
        self.scaler = joblib.load(scaler_path)

    def score_anomalies(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Retourne l'erreur de reconstruction MSE et un booléen d'anomalie Zero-Day."""
        X_scaled = self.scaler.transform(df[self.features].values)
        with torch.no_grad():
            tensor_x = torch.tensor(X_scaled, dtype=torch.float32)
            recon = self.model(tensor_x)
            mse = torch.mean((tensor_x - recon) ** 2, dim=1).numpy()
        is_anomaly = mse > self.threshold
        return np.round(mse, 4), is_anomaly


if __name__ == "__main__":
    train_autoencoder()
