"""Modèle de séquence : réseau LSTM (PyTorch) sur fenêtres glissantes.

Pour prévoir la consommation à t + 1 h, le LSTM lit les ``window`` dernières
observations (96 pas = 24 h) jusqu'à *t* inclus. Chaque pas contient la
consommation, les 4 mesures électriques et le calendrier (heure de *t* et de
la cible en sinus / cosinus, jour de la semaine de la cible, week-end).

Règles anti-fuite :

* les normalisations (``StandardScaler``) sont ajustées sur la partie
  d'apprentissage du train uniquement ;
* l'arrêt anticipé (early stopping) surveille les 10 % **les plus récents** du
  train : la validation (septembre – octobre), qui sert à choisir le champion,
  n'est jamais vue pendant l'entraînement ;
* les fenêtres sont parcourues dans l'ordre chronologique, sans mélange.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler
from torch import nn

from steelwatt.data.validate import SECONDS_PER_DAY
from steelwatt.features.build import (
    CURRENT_USAGE,
    ELECTRICAL_COLUMNS,
    TARGET,
    TARGET_TIMESTAMP,
    TIMESTAMP,
)
from steelwatt.models.context import check_regular

PREDICT_BATCH: int = 2048


def sequence_inputs(frame: pd.DataFrame) -> np.ndarray:
    """Construit les variables lues à chaque pas de la fenêtre.

    Args:
        frame: Lignes de features (``timestamp``, ``target_timestamp``,
            consommation, mesures électriques, ``NSM``, ``NSM_target``,
            ``WeekStatus``).

    Returns:
        Une matrice ``(n, 12)`` en ``float32``.
    """
    nsm = 2 * np.pi * frame["NSM"].to_numpy(float) / SECONDS_PER_DAY
    nsm_target = 2 * np.pi * frame["NSM_target"].to_numpy(float) / SECONDS_PER_DAY
    dow = 2 * np.pi * pd.to_datetime(frame[TARGET_TIMESTAMP]).dt.day_of_week / 7
    weekend = (frame["WeekStatus"] == "Weekend").to_numpy(float)
    return np.column_stack(
        [
            frame[CURRENT_USAGE].to_numpy(float),
            frame[list(ELECTRICAL_COLUMNS)].to_numpy(float),
            np.sin(nsm),
            np.cos(nsm),
            np.sin(nsm_target),
            np.cos(nsm_target),
            np.sin(dow),
            np.cos(dow),
            weekend,
        ]
    ).astype(np.float32)


class LSTMNet(nn.Module):
    """LSTM suivi d'une couche linéaire qui lit le dernier état caché.

    Args:
        n_features: Variables par pas de temps.
        hidden_size: Taille de l'état caché.
        num_layers: Nombre de couches LSTM empilées.
        dropout: Dropout entre couches (si ``num_layers > 1``).
    """

    def __init__(
        self, n_features: int, hidden_size: int, num_layers: int, dropout: float
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Prévoit une valeur (normalisée) par fenêtre ``(batch, window, f)``."""
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :]).squeeze(-1)


class LSTMForecaster(BaseEstimator):
    """Prévision à t + 1 h par un LSTM sur les ``window`` derniers pas.

    Args:
        window: Longueur des fenêtres glissantes (96 = 24 h).
        hidden_size: Taille de l'état caché du LSTM.
        num_layers: Couches LSTM.
        dropout: Dropout entre couches.
        learning_rate: Pas d'apprentissage d'Adam.
        batch_size: Fenêtres par mise à jour.
        max_epochs: Passages maximum sur le train.
        patience: Époques sans amélioration avant l'arrêt anticipé.
        validation_fraction: Part la plus récente du train réservée à l'arrêt
            anticipé.
        random_state: Graine (initialisation des poids).
    """

    def __init__(
        self,
        window: int = 96,
        hidden_size: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 30,
        patience: int = 5,
        validation_fraction: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.window = window
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    @property
    def requires_context(self) -> int:
        """Lignes passées nécessaires avant la première prévision."""
        return self.window - 1

    @property
    def input_columns(self) -> list[str]:
        """Colonnes lues par le modèle."""
        return [
            TIMESTAMP,
            TARGET_TIMESTAMP,
            CURRENT_USAGE,
            *ELECTRICAL_COLUMNS,
            "NSM",
            "NSM_target",
            "WeekStatus",
        ]

    def _windows(self, frame: pd.DataFrame) -> np.ndarray:
        """Fenêtres normalisées ``(n - window + 1, window, f)`` (vue, sans copie)."""
        scaled = self.x_scaler_.transform(sequence_inputs(frame)).astype(np.float32)
        return sliding_window_view(scaled, self.window, axis=0).transpose(0, 2, 1)

    def _network(self) -> LSTMNet:
        """Reconstruit le réseau avec les poids appris."""
        net = LSTMNet(self.n_features_, self.hidden_size, self.num_layers, self.dropout)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in self.state_.items()})
        net.eval()
        return net

    @staticmethod
    def _batches(n: int, size: int) -> range:
        """Débuts de lots dans l'ordre chronologique (aucun mélange)."""
        return range(0, n, size)

    def _loss(self, net: LSTMNet, windows: np.ndarray, target: np.ndarray) -> float:
        """Erreur quadratique moyenne (normalisée) sur des fenêtres, sans gradient."""
        net.eval()
        total = 0.0
        with torch.no_grad():
            for start in self._batches(len(windows), PREDICT_BATCH):
                x = torch.from_numpy(
                    np.ascontiguousarray(windows[start : start + PREDICT_BATCH])
                )
                y = torch.from_numpy(target[start : start + PREDICT_BATCH])
                total += float(nn.functional.mse_loss(net(x), y, reduction="sum"))
        return total / len(windows)

    def fit(self, train: pd.DataFrame, y: Any = None) -> LSTMForecaster:
        """Entraîne le réseau avec arrêt anticipé sur la fin du train.

        Args:
            train: Lignes d'entraînement consécutives (features et cible).
            y: Ignoré (la cible est lue dans ``train``).

        Returns:
            Le modèle entraîné.

        Raises:
            ValueError: Si le train est trop court pour former des fenêtres.
        """
        check_regular(train)
        n_fit = int(len(train) * (1 - self.validation_fraction))
        if n_fit < self.window + 1 or len(train) - n_fit < 1:
            raise ValueError("Train trop court pour la fenêtre du LSTM.")
        torch.manual_seed(self.random_state)

        inputs = sequence_inputs(train)
        self.n_features_ = inputs.shape[1]
        # Normalisations ajustées sur la partie d'apprentissage seulement.
        self.x_scaler_ = StandardScaler().fit(inputs[:n_fit])
        target = train[TARGET].to_numpy(float).reshape(-1, 1)
        self.y_scaler_ = StandardScaler().fit(target[:n_fit])
        y_all = self.y_scaler_.transform(target).ravel().astype(np.float32)

        windows = self._windows(train)  # fenêtre k se termine à la ligne k + window - 1
        y_win = y_all[self.window - 1 :]
        n_fit_win = n_fit - self.window + 1
        x_fit, y_fit = windows[:n_fit_win], y_win[:n_fit_win]
        x_stop, y_stop = windows[n_fit_win:], y_win[n_fit_win:]

        net = LSTMNet(self.n_features_, self.hidden_size, self.num_layers, self.dropout)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        best_loss, best_state, wait = np.inf, copy.deepcopy(net.state_dict()), 0
        self.history_: list[dict[str, float]] = []
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            running = 0.0
            for start in self._batches(len(x_fit), self.batch_size):
                end = start + self.batch_size
                x = torch.from_numpy(np.ascontiguousarray(x_fit[start:end]))
                y_batch = torch.from_numpy(y_fit[start:end])
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(net(x), y_batch)
                loss.backward()
                optimizer.step()
                running += loss.item() * len(x)
            stop_loss = self._loss(net, x_stop, y_stop)
            self.history_.append(
                {
                    "epoch": epoch,
                    "train_loss": running / len(x_fit),
                    "val_loss": stop_loss,
                }
            )
            if stop_loss < best_loss:
                best_loss, best_state, wait = (
                    stop_loss,
                    copy.deepcopy(net.state_dict()),
                    0,
                )
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.best_epoch_ = int(min(self.history_, key=lambda h: h["val_loss"])["epoch"])
        # On garde les poids de la meilleure époque, pas ceux de la dernière.
        self.state_ = {k: v.detach().cpu().numpy() for k, v in best_state.items()}
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Prévoit chaque ligne à partir de la fenêtre qui se termine sur elle.

        Args:
            frame: Lignes consécutives (contexte passé puis période à prévoir).

        Returns:
            Une prévision par ligne ; ``NaN`` pour les ``window - 1`` premières
            lignes, qui n'ont pas assez d'historique.
        """
        out = np.full(len(frame), np.nan)
        if len(frame) < self.window:
            return out
        check_regular(frame)
        windows = self._windows(frame)
        net = self._network()
        scaled = []
        with torch.no_grad():
            for start in self._batches(len(windows), PREDICT_BATCH):
                batch = np.ascontiguousarray(windows[start : start + PREDICT_BATCH])
                scaled.append(net(torch.from_numpy(batch)).numpy())
        pred = self.y_scaler_.inverse_transform(np.concatenate(scaled).reshape(-1, 1))
        out[self.window - 1 :] = pred.ravel()
        return out


def plot_loss_curve(history: list[dict[str, float]], best_epoch: int) -> Figure:
    """Trace la courbe d'apprentissage (train et arrêt anticipé).

    Args:
        history: Pertes par époque (``LSTMForecaster.history_``).
        best_epoch: Époque retenue.

    Returns:
        La figure matplotlib.
    """
    epochs = [h["epoch"] for h in history]
    fig = Figure(figsize=(7, 3.6))
    ax = fig.subplots()
    ax.plot(epochs, [h["train_loss"] for h in history], color="#2a78d6", label="Train")
    ax.plot(
        epochs,
        [h["val_loss"] for h in history],
        color="#eb6834",
        label="Fin du train (arrêt anticipé)",
    )
    ax.axvline(best_epoch, color="#52514e", ls="--", lw=1, label="Époque retenue")
    ax.set_xlabel("Époque")
    ax.set_ylabel("MSE (cible normalisée)")
    ax.set_title("LSTM — courbe d'apprentissage")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
