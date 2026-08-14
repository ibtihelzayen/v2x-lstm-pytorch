"""
Neural network model definitions for RAT performance prediction.

Migrated from TensorFlow/Keras to PyTorch (Strict Keras-Alignment Version).

This module provides:
- Dual-output RNN architectures (LSTM, GRU, SimpleRNN) for latency and PDR prediction
- Custom RMSE metric for training evaluation
- Data streaming generators for memory-efficient training
- Incremental learning functions for online model updates
- A Keras-compatible API (fit/predict/evaluate/compile/save/load) on top of PyTorch

Fidelity & Convergence Notes
----------------------------
- Weights are initialized with Xavier Uniform (Linear/RNN input) and Orthogonal
  (recurrent weights) to match Keras's default initialization exactly.
- LSTM forget-gate bias is initialized to 1.0 (unit_forget_bias=True).
- Adam uses eps=1e-7 to match Keras's Adam default.
- Loss reporting uses sample-weighted averaging to avoid batch-size distortion on tail batches.
- EarlyStopping is strictly reset per fit() call to prevent premature termination.
"""

import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from config import (
    MODEL_DIR,
    create_gps_scaler, create_latency_scaler, create_pdr_scaler,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_RNN_LAYERS = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}

# Keras Adam default epsilon (PyTorch's default is 1e-8)
_ADAM_EPS = 1e-7


def rmse(y_true, y_pred, eps=1e-8):
    """
    Root Mean Square Error metric with numerical stability guard.
    """
    if not torch.is_tensor(y_true):
        y_true = torch.as_tensor(y_true, dtype=torch.float32, device=y_pred.device)
    else:
        y_true = y_true.to(dtype=torch.float32, device=y_pred.device)
    y_pred = y_pred.to(torch.float32)
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2) + eps)


# ---------------------------------------------------------------------------
# Weight & Bias Initializers (Keras Alignment)
# ---------------------------------------------------------------------------

def init_forget_gate_bias(lstm_layer, hidden_size):
    """Reproduce Keras LSTM(unit_forget_bias=True)."""
    with torch.no_grad():
        start, end = hidden_size, 2 * hidden_size
        lstm_layer.bias_ih_l0[start:end].fill_(1.0)
        lstm_layer.bias_hh_l0[start:end].zero_()


def init_keras_weights(m):
    """
    Applies Keras's default weight initializations to PyTorch modules:
    - Linear/Dense: Xavier (Glorot) Uniform, Zero Biases
    - RNN input weights (weight_ih): Xavier Uniform
    - RNN recurrent weights (weight_hh): Orthogonal
    """
    if isinstance(m, (nn.LSTM, nn.GRU, nn.RNN)):
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight.data)
        if m.bias is not None:
            nn.init.zeros_(m.bias.data)


# ---------------------------------------------------------------------------
# Network Definition
# ---------------------------------------------------------------------------

class _RATNet(nn.Module):
    """
    Dual-output RNN: one recurrent layer (LSTM/GRU/SimpleRNN, 64 units)
    -> Dense(32, relu) -> two Dense(1, sigmoid) heads (latency_ms, pdr).
    """

    def __init__(self, model_type, features, hidden_size=64, dense_size=32):
        super().__init__()
        model_type = model_type.lower()
        rnn_cls = _RNN_LAYERS.get(model_type)
        if rnn_cls is None:
            raise ValueError(f"Unknown model type: {model_type}")
        self.model_type = model_type

        if model_type == "lstm":
            self.rnn = nn.LSTM(input_size=features, hidden_size=hidden_size, batch_first=True)
        elif model_type == "gru":
            self.rnn = nn.GRU(input_size=features, hidden_size=hidden_size, batch_first=True)
        else:  # "rnn"
            self.rnn = nn.RNN(input_size=features, hidden_size=hidden_size,
                              nonlinearity="tanh", batch_first=True)

        self.dense = nn.Linear(hidden_size, dense_size)
        self.latency_head = nn.Linear(dense_size, 1)
        self.pdr_head = nn.Linear(dense_size, 1)

        # Apply exact Keras weight initialization defaults
        self.apply(init_keras_weights)

        # For LSTM, ensure unit forget bias is explicitly enforced
        if model_type == "lstm":
            init_forget_gate_bias(self.rnn, hidden_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        last_step = out[:, -1, :]  # Keras return_sequences=False
        h = F.relu(self.dense(last_step))
        latency = torch.sigmoid(self.latency_head(h))
        pdr = torch.sigmoid(self.pdr_head(h))
        return latency, pdr


# ---------------------------------------------------------------------------
# Keras Callback Shims
# ---------------------------------------------------------------------------

class Callback:
    """Drop-in replacement for keras.callbacks.Callback."""

    def set_model(self, model):
        self.model = model

    def on_train_begin(self, logs=None):
        pass

    def on_epoch_begin(self, epoch, logs=None):
        pass

    def on_epoch_end(self, epoch, logs=None):
        pass

    def on_train_end(self, logs=None):
        pass


class EarlyStopping(Callback):
    """Drop-in replacement for keras.callbacks.EarlyStopping strictly aligned with Keras."""

    def __init__(self, monitor="val_loss", patience=5, min_delta=1e-4, restore_best_weights=True):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best = np.inf
        self.wait = 0
        self.best_weights = None
        self.stopped = False
        self.model = None

    def on_train_begin(self, logs=None):
        self.best = np.inf
        self.wait = 0
        self.best_weights = None
        self.stopped = False

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)

        # Fallback to 'loss' if the monitored metric is not present
        if current is None:
            current = logs.get("loss")
            if current is None:
                return

        if (self.best - current) > self.min_delta:
            self.best = current
            self.wait = 0
            if self.restore_best_weights and self.model is not None:
                self.best_weights = copy.deepcopy(self.model.net.state_dict())
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped = True
                if self.restore_best_weights and self.best_weights is not None:
                    self.model.net.load_state_dict(self.best_weights)
                print(f"\n[EarlyStopping] Arrêt précoce à l'époque {epoch + 1}. Meilleur {self.monitor}: {self.best:.4f}")


class History:
    """Drop-in replacement for keras.callbacks.History."""

    def __init__(self):
        self.history = {}

    def _append(self, metrics):
        for k, v in metrics.items():
            self.history.setdefault(k, []).append(v)


# ---------------------------------------------------------------------------
# Optimizer Shims
# ---------------------------------------------------------------------------

class _OptimizerProxy:
    """
    Exposes .learning_rate / .clipnorm like Keras, dynamically updating PyTorch's param_groups.
    """

    def __init__(self, torch_optimizer, learning_rate, clipnorm=None):
        self.torch_optimizer = torch_optimizer
        self._learning_rate = learning_rate
        self.clipnorm = clipnorm

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, new_lr):
        self._learning_rate = new_lr
        for param_group in self.torch_optimizer.param_groups:
            param_group['lr'] = new_lr


class _PendingOptimizerSpec:
    """Deferred optimizer configuration prior to compile()."""

    def __init__(self, learning_rate, clipnorm=None):
        self.learning_rate = learning_rate
        self.clipnorm = clipnorm


def Adam(learning_rate=0.001, clipnorm=None):
    """Drop-in replacement for keras.optimizers.Adam(...)."""
    return _PendingOptimizerSpec(learning_rate, clipnorm)


# ---------------------------------------------------------------------------
# Keras-Model-Compatible Wrapper
# ---------------------------------------------------------------------------

class KerasCompatModel:
    """
    Wraps a PyTorch dual-output RNN (_RATNet) and exposes the Keras API:
    fit / predict / evaluate / save / get_weights / set_weights / compile.
    """

    def __init__(self, model_type, timesteps, features, hidden_size=64, dense_size=32):
        self.model_type = model_type.lower()
        self.timesteps = timesteps
        self.features = features
        self.net = _RATNet(self.model_type, features, hidden_size, dense_size).to(DEVICE)
        self.loss_weights = {"latency_ms": 1.0, "pdr": 1.5}

        lr = 0.001
        torch_opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=_ADAM_EPS)
        self.optimizer = _OptimizerProxy(torch_opt, lr)

    def compile(self, optimizer=None, loss=None, loss_weights=None, metrics=None):
        if loss_weights:
            self.loss_weights = dict(loss_weights)
        if optimizer is not None:
            if isinstance(optimizer, _PendingOptimizerSpec):
                torch_opt = torch.optim.Adam(self.net.parameters(),
                                             lr=optimizer.learning_rate, eps=_ADAM_EPS)
                self.optimizer = _OptimizerProxy(torch_opt, optimizer.learning_rate, optimizer.clipnorm)
            elif isinstance(optimizer, _OptimizerProxy):
                self.optimizer = optimizer

    def get_weights(self):
        return copy.deepcopy(self.net.state_dict())

    def set_weights(self, weights):
        self.net.load_state_dict(weights)

    @staticmethod
    def _to_tensor(x):
        if torch.is_tensor(x):
            return x.to(device=DEVICE, dtype=torch.float32, non_blocking=True)
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEVICE)

    def _forward_loss(self, x_t, y_lat_t, y_pdr_t):
        pred_lat, pred_pdr = self.net(x_t)
        loss_lat = F.mse_loss(pred_lat.squeeze(-1), y_lat_t)
        loss_pdr = F.mse_loss(pred_pdr.squeeze(-1), y_pdr_t)
        total = (self.loss_weights.get("latency_ms", 1.0) * loss_lat
                 + self.loss_weights.get("pdr", 1.0) * loss_pdr)
        return total, loss_lat, loss_pdr

    def _evaluate_arrays(self, X, y_dict):
        self.net.eval()
        with torch.no_grad():
            xb = self._to_tensor(X)
            yb_lat = self._to_tensor(y_dict["latency_ms"])
            yb_pdr = self._to_tensor(y_dict["pdr"])
            total, loss_lat, loss_pdr = self._forward_loss(xb, yb_lat, yb_pdr)
            lat_rmse = float(np.sqrt(max(loss_lat.item(), 0.0)))
            pdr_rmse = float(np.sqrt(max(loss_pdr.item(), 0.0)))
        return [total.item(), loss_lat.item(), loss_pdr.item(), lat_rmse, pdr_rmse]

    def evaluate(self, x, y, verbose=0):
        y_dict = {k: np.asarray(v) for k, v in y.items()}
        return self._evaluate_arrays(np.asarray(x), y_dict)

    def predict(self, x, batch_size=256, verbose=0):
        self.net.eval()
        X_arr = np.asarray(x)
        n = len(X_arr)

        if n <= batch_size:
            with torch.no_grad():
                xb = self._to_tensor(X_arr)
                pred_lat, pred_pdr = self.net(xb)
                return [pred_lat.cpu().numpy(), pred_pdr.cpu().numpy()]

        lat_preds, pdr_preds = [], []
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                xb = self._to_tensor(X_arr[start:end])
                plat, ppdr = self.net(xb)
                lat_preds.append(plat.cpu().numpy())
                pdr_preds.append(ppdr.cpu().numpy())

        return [np.concatenate(lat_preds, axis=0), np.concatenate(pdr_preds, axis=0)]

    def fit(self, x, y=None, epochs=1, batch_size=32, callbacks=None,
            validation_split=0.0, validation_data=None, verbose=1):
        callbacks = callbacks or []
        for cb in callbacks:
            cb.set_model(self)

        if y is None and hasattr(x, "X_data") and hasattr(x, "y_data_dict"):
            X_arr = np.asarray(x.X_data)
            y_dict = {k: np.asarray(v) for k, v in x.y_data_dict.items()}
            step_batch_size = x.batch_size
        else:
            X_arr = np.asarray(x)
            y_dict = {k: np.asarray(v) for k, v in y.items()}
            step_batch_size = batch_size

        n = len(X_arr)

        if validation_data is not None:
            X_val, y_val_dict = validation_data
            X_val = np.asarray(X_val)
            y_val_dict = {k: np.asarray(v) for k, v in y_val_dict.items()}
            X_tr, y_tr_dict = X_arr, y_dict
        elif validation_split and validation_split > 0 and n > 0:
            n_val = int(round(n * validation_split))
            n_val = min(max(n_val, 0), n)
            X_tr, X_val = X_arr[:n - n_val], X_arr[n - n_val:]
            y_tr_dict = {k: v[:n - n_val] for k, v in y_dict.items()}
            y_val_dict = {k: v[n - n_val:] for k, v in y_dict.items()}
        else:
            X_tr, y_tr_dict = X_arr, y_dict
            X_val, y_val_dict = None, None

        history = History()
        for cb in callbacks:
            cb.on_train_begin()

        n_tr = len(X_tr)
        step_batch_size = max(step_batch_size, 1)
        total_batches = int(np.ceil(n_tr / step_batch_size))

        for epoch in range(epochs):
            for cb in callbacks:
                cb.on_epoch_begin(epoch)

            self.net.train()
            sum_loss_samples = sum_lat_samples = sum_pdr_samples = 0.0
            total_samples = 0
            start_time = time.time()

            if verbose:
                print(f"Epoch {epoch + 1}/{epochs}")
                pbar = tqdm(
                    range(0, n_tr, step_batch_size),
                    total=total_batches,
                    bar_format="{l_bar}{bar:20}{r_bar}",
                    ascii="=> ",
                    unit="batch",
                    leave=True
                )
            else:
                pbar = range(0, n_tr, step_batch_size)

            n_batches = 0
            for start in pbar:
                end = min(start + step_batch_size, n_tr)
                current_batch_size = end - start

                xb = self._to_tensor(X_tr[start:end])
                yb_lat = self._to_tensor(y_tr_dict["latency_ms"][start:end])
                yb_pdr = self._to_tensor(y_tr_dict["pdr"][start:end])

                self.optimizer.torch_optimizer.zero_grad()
                total, loss_lat, loss_pdr = self._forward_loss(xb, yb_lat, yb_pdr)
                total.backward()

                if self.optimizer.clipnorm:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.optimizer.clipnorm)

                self.optimizer.torch_optimizer.step()

                # Sample-weighted accumulation for exact average calculation
                sum_loss_samples += total.item() * current_batch_size
                sum_lat_samples += loss_lat.item() * current_batch_size
                sum_pdr_samples += loss_pdr.item() * current_batch_size
                total_samples += current_batch_size
                n_batches += 1

                if verbose:
                    curr_loss = sum_loss_samples / total_samples
                    curr_lat = sum_lat_samples / total_samples
                    curr_pdr = sum_pdr_samples / total_samples
                    pbar.set_postfix({
                        'loss': f"{curr_loss:.4f}",
                        'lat_loss': f"{curr_lat:.4f}",
                        'pdr_loss': f"{curr_pdr:.4f}",
                        'lat_rmse': f"{np.sqrt(max(curr_lat, 0)):.4f}",
                        'pdr_rmse': f"{np.sqrt(max(curr_pdr, 0)):.4f}"
                    })

            elapsed = time.time() - start_time
            safe_total = max(total_samples, 1)
            train_loss = sum_loss_samples / safe_total
            train_lat_loss = sum_lat_samples / safe_total
            train_pdr_loss = sum_pdr_samples / safe_total

            logs = {
                "loss": train_loss,
                "latency_ms_loss": train_lat_loss,
                "pdr_loss": train_pdr_loss,
                "latency_ms_rmse": float(np.sqrt(max(train_lat_loss, 0.0))),
                "pdr_rmse": float(np.sqrt(max(train_pdr_loss, 0.0))),
            }

            if X_val is not None and len(X_val) > 0:
                val_total, val_lat, val_pdr, val_lat_rmse, val_pdr_rmse = self._evaluate_arrays(X_val, y_val_dict)
                logs.update({
                    "val_loss": val_total,
                    "val_latency_ms_loss": val_lat,
                    "val_pdr_loss": val_pdr,
                    "val_latency_ms_rmse": val_lat_rmse,
                    "val_pdr_rmse": val_pdr_rmse,
                })

            history._append(logs)

            if verbose:
                ms_per_step = (elapsed / max(n_batches, 1)) * 1000
                summary = (f"{n_batches}/{n_batches} - {elapsed:.0f}s {ms_per_step:.0f}ms/step "
                           f"- loss: {train_loss:.4f} - latency_ms_loss: {train_lat_loss:.4f} "
                           f"- pdr_loss: {train_pdr_loss:.4f} "
                           f"- latency_ms_rmse: {logs['latency_ms_rmse']:.4f} "
                           f"- pdr_rmse: {logs['pdr_rmse']:.4f}")
                if "val_loss" in logs:
                    summary += (f" - val_loss: {logs['val_loss']:.4f} "
                                f"- val_latency_ms_loss: {logs['val_latency_ms_loss']:.4f} "
                                f"- val_pdr_loss: {logs['val_pdr_loss']:.4f} "
                                f"- val_latency_ms_rmse: {logs['val_latency_ms_rmse']:.4f} "
                                f"- val_pdr_rmse: {logs['val_pdr_rmse']:.4f}")
                print(summary)

            for cb in callbacks:
                cb.on_epoch_end(epoch, logs)

            if any(getattr(cb, "stopped", False) for cb in callbacks):
                break

        for cb in callbacks:
            cb.on_train_end()

        return history

    def save(self, path):
        torch.save({
            "state_dict": self.net.state_dict(),
            "model_type": self.model_type,
            "timesteps": self.timesteps,
            "features": self.features,
        }, path)


def load_model(path, custom_objects=None):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    model = KerasCompatModel(checkpoint["model_type"], checkpoint["timesteps"], checkpoint["features"])
    model.net.load_state_dict(checkpoint["state_dict"])
    model.net.to(DEVICE)
    return model


def build_model(model_type, timesteps, features):
    return KerasCompatModel(model_type, timesteps, features)


# ---------------------------------------------------------------------------
# Streaming / Incremental Training Helpers
# ---------------------------------------------------------------------------

class DataStreamGenerator:
    """Batch generator for streaming training data."""

    def __init__(self, X_data, y_data_dict, batch_size=1):
        self.X_data = X_data
        self.y_data_dict = y_data_dict
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.X_data) / self.batch_size))

    def __getitem__(self, idx):
        start, end = idx * self.batch_size, (idx + 1) * self.batch_size
        batch_x = self.X_data[start:end]
        batch_y_latency = self.y_data_dict["latency_ms"][start:end]
        batch_y_pdr = self.y_data_dict["pdr"][start:end]
        return np.asarray(batch_x), {"latency_ms": np.asarray(batch_y_latency), "pdr": np.asarray(batch_y_pdr)}


def incremental_train(model, new_X, new_y, epochs=1, batch_size=1):
    print("Retraining with new data...")
    generator = DataStreamGenerator(new_X, new_y, batch_size=batch_size)
    model.fit(generator, epochs=epochs, verbose=1, callbacks=[EarlyStopping(patience=5)])


def generate_new_measurement(x_new_data, y_new_data, index):
    if index >= len(x_new_data):
        raise IndexError("No more new measurements available in dataset.")

    x_new = x_new_data[index]
    y_new = y_new_data[index]
    return x_new.reshape(1, *x_new.shape), y_new.reshape(1, *y_new.shape)


def predict_and_retrain(model, x_data, y_data, steps, start=0):
    for step in range(start, steps):
        new_x, new_y = generate_new_measurement(x_data, y_data, step)

        prediction = model.predict(new_x)
        pred_latency = prediction[0][0, 0]
        pred_pdr = prediction[1][0, 0]
        actual_latency = new_y[0, 0]
        actual_pdr = new_y[0, 1]

        print(f"Step {step + 1}: Predicted: {pred_latency:.4f},{pred_pdr:.4f}, "
              f"Actual: {actual_latency:.4f},{actual_pdr:.4f}")

        print(f"Retraining model with new data at step {step + 1}...")
        incremental_train(model, new_x, {"latency_ms": new_y[:, 0], "pdr": new_y[:, 1]})

    print("Updated model ready for future predictions.")


def _process_batch(model, x_new, y_new, gps_scaler, latency_scaler):
    x_batch = np.array(x_new)
    preds = model.predict(x_batch, verbose=0)
    pred_latencies_norm = preds[0].flatten()
    pred_pdrs_norm = preds[1].flatten()

    lat_lons = gps_scaler.inverse_transform(x_batch[:, -1, :2])
    pred_latencies_norm = np.clip(pred_latencies_norm, 0.0, 1.0)
    pred_latencies = latency_scaler.inverse_transform(
        pred_latencies_norm.reshape(-1, 1)).flatten()
    pred_pdrs = np.clip(pred_pdrs_norm, 0.0, 1.0)

    y_arr = np.array(y_new)
    actual_latencies = latency_scaler.inverse_transform(
        y_arr[:, 0].reshape(-1, 1)).flatten()
    actual_pdrs = np.clip(y_arr[:, 1], 0.0, 1.0)

    mae_lats = np.abs(pred_latencies - actual_latencies)
    rmse_lat = np.sqrt(np.mean((pred_latencies - actual_latencies) ** 2))
    mae_pdrs_arr = np.abs(pred_pdrs - actual_pdrs)
    rmse_pdr = np.sqrt(np.mean((pred_pdrs - actual_pdrs) ** 2))

    entries = []
    for j in range(len(x_new)):
        entries.append(
            f"{lat_lons[j, 0]},{lat_lons[j, 1]},"
            f"{pred_latencies[j]},{actual_latencies[j]},{mae_lats[j]},{rmse_lat},"
            f"{pred_pdrs[j]},{actual_pdrs[j]},{mae_pdrs_arr[j]},{rmse_pdr}")
    return entries


def automatic_train(model, X_new_data, y_new_data, batch_size=32, N=500, validation=0.15,
                    log_file="prediction_log.csv", rat="dsrc", model_type="lstm"):
    gps_scaler = create_gps_scaler()
    latency_scaler = create_latency_scaler(rat)

    with open(log_file, "w") as f:
        f.write("latitude,longitude,pred_latency,actual_latency,mae_latency,rmse_latency,pred_pdr,actual_pdr,mae_pdr,rmse_pdr\n")

    x_new, y_new = [], []
    log_entries = []

    validation_split = int(validation * len(X_new_data))
    X_val, y_val = X_new_data[:validation_split], y_new_data[:validation_split]
    X_new_data, y_new_data = X_new_data[validation_split:], y_new_data[validation_split:]

    for i in tqdm(range(len(X_new_data)), desc="Processing new data", unit="seq"):
        x_new.append(X_new_data[i])
        y_new.append(y_new_data[i])

        if len(x_new) >= N:
            log_entries.extend(_process_batch(model, x_new, y_new, gps_scaler, latency_scaler))

            y_new_dict = {
                "latency_ms": np.array(y_new)[:, 0],
                "pdr": np.array(y_new)[:, 1]
            }
            y_val_dict = {
                "latency_ms": np.array(y_val)[:, 0],
                "pdr": np.array(y_val)[:, 1]
            }

            generator = DataStreamGenerator(x_new, y_new_dict, batch_size)
            model.fit(generator, epochs=1, verbose=1, callbacks=[EarlyStopping(patience=5)],
                      validation_data=(np.array(X_val), y_val_dict))

            x_new, y_new = [], []

            with open(log_file, "a") as f:
                for entry in log_entries:
                    f.write(entry + "\n")
            log_entries = []

    if len(x_new) > 0:
        log_entries.extend(_process_batch(model, x_new, y_new, gps_scaler, latency_scaler))
        with open(log_file, "a") as f:
            for entry in log_entries:
                f.write(entry + "\n")
        log_entries = []

    save_path = os.path.join(MODEL_DIR, f"retrained_{model_type}_{rat}_{int(time.time())}.keras")
    model.save(save_path)
    print(f"Retrained model saved to {save_path}")