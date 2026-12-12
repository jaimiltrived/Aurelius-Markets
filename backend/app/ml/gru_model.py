import logging
import os
from typing import Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class TemporalGRUClassifier(nn.Module):
    """2-layer GRU with LayerNorm and dropout for directional probability estimation."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_hidden = self.norm(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


class GRUSequenceWrapper:
    """
    Leakage-free wrapper around TemporalGRUClassifier.
    Fits StandardScaler strictly on training windows and builds rolling sequences.
    """

    def __init__(self, seq_len: int = 15, hidden_dim: int = 24, epochs: int = 8, lr: float = 2e-3, seed: int = 42):
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.scaler = StandardScaler()
        self.model: TemporalGRUClassifier | None = None
        self.device = torch.device("cpu")
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled = False

    def _build_sequences(self, X_scaled: np.ndarray, y: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray | None]:
        n = len(X_scaled)
        if n <= self.seq_len:
            return np.empty((0, self.seq_len, X_scaled.shape[1])), None
        seqs = np.lib.stride_tricks.sliding_window_view(X_scaled, window_shape=self.seq_len, axis=0)
        # sliding_window_view returns (n - seq_len + 1, n_features, seq_len) -> transpose to (N, seq_len, n_features)
        seqs = np.transpose(seqs, (0, 2, 1)).copy()
        if y is not None:
            targets = y[self.seq_len - 1 :]
            return seqs, targets
        return seqs, None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "GRUSequenceWrapper":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_scaled = self.scaler.fit_transform(X_train)
        seqs, targets = self._build_sequences(X_scaled, y_train)
        if len(seqs) < 20:
            logger.warning("Insufficient sequence samples (%d) for GRU training", len(seqs))
            return self

        self.model = TemporalGRUClassifier(input_dim=X_train.shape[1], hidden_dim=self.hidden_dim).to(self.device)
        x_tensor = torch.tensor(seqs, dtype=torch.float32)
        y_tensor = torch.tensor(targets, dtype=torch.float32)

        pos_count = float(np.sum(targets == 1))
        neg_count = float(np.sum(targets == 0))
        pos_weight = torch.tensor([max(0.5, min(2.0, neg_count / max(1.0, pos_count)))], dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-3)

        n_seq = len(x_tensor)
        batch_size = 128
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_seq)
            for start in range(0, n_seq, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                logits = self.model(x_tensor[idx])
                loss = criterion(logits, y_tensor[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

        self.model.eval()
        return self

    def predict_proba_aligned(self, X_context_plus_target: np.ndarray, target_len: int) -> np.ndarray:
        """
        Predict probabilities for the last `target_len` rows of `X_context_plus_target`,
        using preceding rows as lookback context so every test row gets a full seq_len window.
        """
        if self.model is None:
            return np.full(target_len, 0.5, dtype=float)

        X_scaled = self.scaler.transform(X_context_plus_target)
        seqs, _ = self._build_sequences(X_scaled)
        if len(seqs) < target_len:
            pad = np.full(target_len - len(seqs), 0.5, dtype=float)
            if len(seqs) == 0:
                return pad
            with torch.no_grad():
                probs = torch.sigmoid(self.model(torch.tensor(seqs, dtype=torch.float32))).numpy()
            return np.concatenate([pad, probs])

        eval_seqs = seqs[-target_len:]
        with torch.no_grad():
            probs = torch.sigmoid(self.model(torch.tensor(eval_seqs, dtype=torch.float32))).numpy()
        return np.clip(probs.astype(float), 0.01, 0.99)
