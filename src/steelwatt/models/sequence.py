"""LSTM (PyTorch) sur fenêtres glissantes de ``window`` pas (96 = 24 h).

Pour éviter toute fuite : les normalisations sont ajustées sur le début du
train seulement, l'arrêt anticipé regarde les 10 % les plus récents du train
(jamais la validation), et les fenêtres restent dans l'ordre chronologique.
"""

import copy

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from sklearn.preprocessing import StandardScaler
from torch import nn

from steelwatt.data.validate import SECONDS_PER_DAY
from steelwatt.features.build import (
    CURRENT_USAGE,
    ELECTRICAL_COLUMNS,
    TARGET,
    TARGET_TIMESTAMP,
    TIMESTAMP,
    check_regular,
)

PREDICT_BATCH = 2048


def sequence_inputs(frame: pd.DataFrame) -> np.ndarray:
    """Variables lues à chaque pas : consommation, mesures électriques, calendrier."""
    nsm = 2 * np.pi * frame["NSM"].to_numpy(float) / SECONDS_PER_DAY
    nsm_target = 2 * np.pi * frame["NSM_target"].to_numpy(float) / SECONDS_PER_DAY
    dow = 2 * np.pi * pd.to_datetime(frame[TARGET_TIMESTAMP]).dt.day_of_week / 7
    weekend = (frame["WeekStatus"] == "Weekend").to_numpy(float)
    columns = [frame[CURRENT_USAGE].to_numpy(float)]
    for col in ELECTRICAL_COLUMNS:
        columns.append(frame[col].to_numpy(float))
    columns += [
        np.sin(nsm),
        np.cos(nsm),
        np.sin(nsm_target),
        np.cos(nsm_target),
        np.sin(dow),
        np.cos(dow),
        weekend,
    ]
    return np.column_stack(columns).astype(np.float32)


def make_windows(x: np.ndarray, window: int) -> np.ndarray:
    """Tableau (n - window + 1, window, n_features) : une fenêtre par instant."""
    return np.stack([x[i : i + window] for i in range(len(x) - window + 1)])


class LSTMNet(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :]).squeeze(-1)


def run_network(net: LSTMNet, windows: np.ndarray) -> np.ndarray:
    """Passe les fenêtres dans le réseau par lots, sans calcul de gradient."""
    outputs = []
    with torch.no_grad():
        for start in range(0, len(windows), PREDICT_BATCH):
            batch = torch.from_numpy(windows[start : start + PREDICT_BATCH])
            outputs.append(net(batch).numpy())
    return np.concatenate(outputs)


class LSTMForecaster:
    def __init__(
        self,
        window=96,
        hidden_size=64,
        num_layers=1,
        dropout=0.0,
        learning_rate=1e-3,
        batch_size=256,
        max_epochs=30,
        patience=5,
        validation_fraction=0.1,
        random_state=42,
    ):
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
        self.context_rows = (
            window - 1
        )  # lignes passées nécessaires avant la 1re prévision
        self.input_columns = [
            TIMESTAMP,
            TARGET_TIMESTAMP,
            CURRENT_USAGE,
            *ELECTRICAL_COLUMNS,
            "NSM",
            "NSM_target",
            "WeekStatus",
        ]

    def _windows(self, frame: pd.DataFrame) -> np.ndarray:
        scaled = self.x_scaler_.transform(sequence_inputs(frame)).astype(np.float32)
        return make_windows(scaled, self.window)

    def _network(self) -> LSTMNet:
        net = LSTMNet(self.n_features_, self.hidden_size, self.num_layers, self.dropout)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in self.state_.items()})
        net.eval()
        return net

    def fit(self, train: pd.DataFrame, y=None):
        check_regular(train)
        n_fit = int(len(train) * (1 - self.validation_fraction))
        if n_fit < self.window + 1 or len(train) - n_fit < 1:
            raise ValueError("Train trop court pour la fenêtre du LSTM.")
        torch.manual_seed(self.random_state)

        inputs = sequence_inputs(train)
        self.n_features_ = inputs.shape[1]
        self.x_scaler_ = StandardScaler().fit(inputs[:n_fit])
        target = train[TARGET].to_numpy(float).reshape(-1, 1)
        self.y_scaler_ = StandardScaler().fit(target[:n_fit])
        y_all = self.y_scaler_.transform(target).ravel().astype(np.float32)

        # La fenêtre k se termine sur la ligne k + window - 1 : sa cible est celle-ci.
        windows = self._windows(train)
        y_win = y_all[self.window - 1 :]
        n_fit_win = n_fit - self.window + 1
        x_fit, y_fit = windows[:n_fit_win], y_win[:n_fit_win]
        x_stop, y_stop = windows[n_fit_win:], y_win[n_fit_win:]

        net = LSTMNet(self.n_features_, self.hidden_size, self.num_layers, self.dropout)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        best_loss, best_state, wait = np.inf, copy.deepcopy(net.state_dict()), 0
        self.history_ = []
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            running = 0.0
            for start in range(0, len(x_fit), self.batch_size):
                x = torch.from_numpy(x_fit[start : start + self.batch_size])
                y_batch = torch.from_numpy(y_fit[start : start + self.batch_size])
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(net(x), y_batch)
                loss.backward()
                optimizer.step()
                running += loss.item() * len(x)
            net.eval()
            stop_loss = float(np.mean((run_network(net, x_stop) - y_stop) ** 2))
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
        # On garde les poids de la meilleure époque, pas ceux de la dernière.
        self.best_epoch_ = min(self.history_, key=lambda h: h["val_loss"])["epoch"]
        self.state_ = {k: v.detach().cpu().numpy() for k, v in best_state.items()}
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Une prévision par ligne ; NaN pour les ``window - 1`` premières."""
        out = np.full(len(frame), np.nan)
        if len(frame) < self.window:
            return out
        check_regular(frame)
        scaled = run_network(self._network(), self._windows(frame))
        out[self.window - 1 :] = self.y_scaler_.inverse_transform(
            scaled.reshape(-1, 1)
        ).ravel()
        return out


def plot_loss_curve(history: list, best_epoch: int) -> Figure:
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
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
