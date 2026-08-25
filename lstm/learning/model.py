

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
    create_gps_scaler,
    create_latency_scaler,
    create_pdr_scaler,
)


# ============================================================================
# DEVICE
# ============================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Backward compatibility
device = DEVICE


# ============================================================================
# KERAS-COMPATIBILITY SETTINGS
# ============================================================================

# Keras Adam uses epsilon = 1e-7.
_ADAM_EPS = 1e-7


# ============================================================================
# RANDOM SEED
# ============================================================================

def set_seed(seed):
    """
    Set NumPy and PyTorch random seeds.

    The seed is NOT automatically set here.
    The upper-level program, such as run_batch.py, should call this function.
    """

    if seed is None:
        return

    seed = int(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# DETERMINISTIC MODE
# ============================================================================

def set_deterministic(enabled=True):
    """
    Enable or disable deterministic PyTorch operations.
    """

    if enabled:

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass

    else:

        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass


# ============================================================================
# RMSE
# ============================================================================

def rmse(y_true, y_pred):
    """
    Root Mean Square Error.

    Equivalent to the original Keras implementation:

        sqrt(mean((y_pred - y_true)^2))
    """

    if not torch.is_tensor(y_true):

        y_true = torch.as_tensor(
            y_true,
            dtype=torch.float32,
            device=y_pred.device,
        )

    else:

        y_true = y_true.to(
            dtype=torch.float32,
            device=y_pred.device,
        )

    y_pred = y_pred.to(
        dtype=torch.float32,
        device=y_pred.device,
    )

    return torch.sqrt(
        torch.mean(
            (y_pred - y_true) ** 2
        )
    )


# ============================================================================
# KERAS-LIKE WEIGHT INITIALIZATION
# ============================================================================

def init_forget_gate_bias(
    lstm_layer,
    hidden_size,
):
    """
    Reproduce the important part of Keras:

        LSTM(..., unit_forget_bias=True)

    Keras initializes the forget-gate bias to 1.
    """

    with torch.no_grad():

        start = hidden_size
        end = 2 * hidden_size

        # Input-hidden bias
        lstm_layer.bias_ih_l0[
            start:end
        ].fill_(1.0)

        # Hidden-hidden bias
        lstm_layer.bias_hh_l0[
            start:end
        ].zero_()


def init_keras_weights(module):
    """
    Initialize PyTorch layers approximately like Keras.

    Dense:
        Glorot/Xavier uniform
        zero bias

    RNN:
        input weights -> Xavier uniform
        recurrent weights -> orthogonal
        biases -> zero

    IMPORTANT:
        nn.LSTM / nn.GRU store all gates STACKED in a single
        matrix:
            weight_ih_l0 : (n_gates * hidden_size, input_size)
            weight_hh_l0 : (n_gates * hidden_size, hidden_size)

        Keras initializes each gate's kernel INDEPENDENTLY
        (fan_out = hidden_size per gate, and a true square
        (hidden_size, hidden_size) orthogonal matrix per gate).

        Calling xavier_uniform_ / orthogonal_ directly on the
        stacked matrix is WRONG:
        - fan_out is computed as n_gates * hidden_size instead
          of hidden_size, making Xavier-initialized weights too
          small.
        - orthogonal_ on the stacked (n_gates*hidden, hidden)
          matrix produces a matrix that is only "semi-orthogonal"
          as a whole -- each individual gate block is NOT
          orthogonal anymore.

        We therefore split each weight matrix into its n_gates
        chunks along dim 0 and initialize each chunk
        independently, exactly like Keras.
    """

    if isinstance(
        module,
        (nn.LSTM, nn.GRU, nn.RNN),
    ):

        if isinstance(module, nn.LSTM):
            n_gates = 4
        elif isinstance(module, nn.GRU):
            n_gates = 3
        else:
            n_gates = 1

        for name, parameter in module.named_parameters():

            if "weight_ih" in name:

                for chunk in parameter.data.chunk(n_gates, dim=0):
                    nn.init.xavier_uniform_(chunk)

            elif "weight_hh" in name:

                for chunk in parameter.data.chunk(n_gates, dim=0):
                    nn.init.orthogonal_(chunk)

            elif "bias" in name:

                nn.init.zeros_(
                    parameter
                )

    elif isinstance(
        module,
        nn.Linear,
    ):

        nn.init.xavier_uniform_(
            module.weight
        )

        if module.bias is not None:

            nn.init.zeros_(
                module.bias
            )


# ============================================================================
# RNN NETWORK
# ============================================================================

class _RATNet(nn.Module):
    """
    Dual-output RNN network.

    Equivalent to:

        input
          |
        LSTM/GRU/SimpleRNN(64)
          |
        Dense(32, relu)
          |
          +---- latency sigmoid
          |
          +---- pdr sigmoid
    """

    def __init__(
        self,
        model_type,
        features,
        hidden_size=64,
        dense_size=32,
    ):

        super().__init__()

        model_type = model_type.lower()

        if model_type not in (
            "lstm",
            "gru",
            "rnn",
        ):

            raise ValueError(
                f"Unknown model type: {model_type}"
            )

        self.model_type = model_type

        # ------------------------------------------------------------
        # RNN
        # ------------------------------------------------------------

        if model_type == "lstm":

            self.rnn = nn.LSTM(
                input_size=features,
                hidden_size=hidden_size,
                batch_first=True,
            )

        elif model_type == "gru":

            self.rnn = nn.GRU(
                input_size=features,
                hidden_size=hidden_size,
                batch_first=True,
            )

        else:

            # Keras SimpleRNN default activation = tanh
            self.rnn = nn.RNN(
                input_size=features,
                hidden_size=hidden_size,
                nonlinearity="tanh",
                batch_first=True,
            )

        # ------------------------------------------------------------
        # Dense
        # ------------------------------------------------------------

        self.dense = nn.Linear(
            hidden_size,
            dense_size,
        )

        # ------------------------------------------------------------
        # Outputs
        # ------------------------------------------------------------

        self.latency_head = nn.Linear(
            dense_size,
            1,
        )

        self.pdr_head = nn.Linear(
            dense_size,
            1,
        )

        # ------------------------------------------------------------
        # Initialization
        # ------------------------------------------------------------

        self.apply(
            init_keras_weights
        )

        # Keras LSTM uses unit_forget_bias=True
        if model_type == "lstm":

            init_forget_gate_bias(
                self.rnn,
                hidden_size,
            )
    # ========================================================================
    # FORWARD
    # ========================================================================

    def forward(self, x):

        if self.model_type == "lstm":

            output, (h_n, c_n) = self.rnn(x)

        else:

            output, h_n = self.rnn(x)

        # Equivalent to:
        #
        # return_sequences=False
        #
        # Keep last timestep.

        last_step = output[:, -1, :]

        # Dense(32, activation='relu')

        hidden = F.relu(
            self.dense(last_step)
        )

        # latency_ms

        latency = torch.sigmoid(
            self.latency_head(hidden)
        )

        # pdr

        pdr = torch.sigmoid(
            self.pdr_head(hidden)
        )

        return latency, pdr

    # ========================================================================
    # FORWARD DEBUG
    # ========================================================================

    def forward_debug(self, x):

        output, state = self.rnn(x)

        last_step = output[:, -1, :]

        dense_linear = self.dense(last_step)

        hidden = F.relu(dense_linear)

        latency_linear = self.latency_head(hidden)
        pdr_linear = self.pdr_head(hidden)

        latency = torch.sigmoid(latency_linear)
        pdr = torch.sigmoid(pdr_linear)

        result = {
            "rnn_output": output,
            "last_step": last_step,
            "dense_linear": dense_linear,
            "dense_relu": hidden,
            "latency_linear": latency_linear,
            "pdr_linear": pdr_linear,
            "latency_sigmoid": latency,
            "pdr_sigmoid": pdr,
        }

        if self.model_type == "lstm":

            h_n, c_n = state

            result["hidden_state"] = h_n
            result["cell_state"] = c_n

        elif self.model_type == "gru":

            result["hidden_state"] = state

        elif self.model_type == "rnn":

            result["hidden_state"] = state

        return result
# ============================================================================
# CALLBACK
# ============================================================================

class Callback:
    """
    Minimal Keras-compatible callback.
    """

    def set_model(self, model):
        self.model = model

    def on_train_begin(self, logs=None):
        pass

    def on_epoch_begin(
        self,
        epoch,
        logs=None,
    ):
        pass

    def on_epoch_end(
        self,
        epoch,
        logs=None,
    ):
        pass

    def on_train_end(self, logs=None):
        pass


# ============================================================================
# EARLY STOPPING
# ============================================================================

class EarlyStopping(Callback):
    """
    Keras-compatible EarlyStopping.

    IMPORTANT:
    The original TensorFlow code uses:

        EarlyStopping(patience=2)

    Keras default:
        monitor = "val_loss"
        min_delta = 0
        restore_best_weights = False

    We reproduce that behavior here.
    """

    def __init__(
        self,
        monitor="val_loss",
        patience=2,
        min_delta=0.0,
        restore_best_weights=False,
    ):

        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = (
            restore_best_weights
        )

        self.best = np.inf
        self.wait = 0
        self.best_weights = None
        self.stopped = False

        self.model = None

    def set_model(self, model):

        self.model = model

    def on_train_begin(self, logs=None):

        # Reset state at every fit() call.

        self.best = np.inf
        self.wait = 0
        self.best_weights = None
        self.stopped = False

    def on_epoch_end(
        self,
        epoch,
        logs=None,
    ):

        logs = logs or {}

        current = logs.get(
            self.monitor
        )

        # If validation loss doesn't exist,
        # use training loss as fallback.

        if current is None:

            current = logs.get(
                "loss"
            )

        if current is None:
            return

        # ------------------------------------------------------------
        # Improvement
        # ------------------------------------------------------------

        if current < (
            self.best - self.min_delta
        ):

            self.best = current

            self.wait = 0

            if (
                self.restore_best_weights
                and self.model is not None
            ):

                self.best_weights = (
                    copy.deepcopy(
                        self.model.net.state_dict()
                    )
                )

        # ------------------------------------------------------------
        # No improvement
        # ------------------------------------------------------------

        else:

            self.wait += 1

            if self.wait >= self.patience:

                self.stopped = True

                if (
                    self.restore_best_weights
                    and self.best_weights is not None
                ):

                    self.model.net.load_state_dict(
                        self.best_weights
                    )

                print(
                    f"\n[EarlyStopping] "
                    f"Arrêt précoce à l'époque "
                    f"{epoch + 1}. "
                    f"Meilleur "
                    f"{self.monitor}: "
                    f"{self.best:.6f}"
                )


# ============================================================================
# HISTORY
# ============================================================================

class History:

    def __init__(self):

        self.history = {}

    def _append(
        self,
        metrics,
    ):

        for key, value in metrics.items():

            self.history.setdefault(
                key,
                []
            ).append(value)


# ============================================================================
# OPTIMIZER COMPATIBILITY
# ============================================================================

class _OptimizerProxy:
    """
    Compatibility wrapper exposing:

        optimizer.learning_rate
        optimizer.clipnorm
    """

    def __init__(
        self,
        torch_optimizer,
        learning_rate,
        clipnorm=None,
    ):

        self.torch_optimizer = (
            torch_optimizer
        )

        self._learning_rate = (
            learning_rate
        )

        self.clipnorm = clipnorm

    @property
    def learning_rate(self):

        return self._learning_rate

    @learning_rate.setter
    def learning_rate(
        self,
        new_lr,
    ):

        self._learning_rate = (
            new_lr
        )

        for param_group in (
            self.torch_optimizer.param_groups
        ):

            param_group["lr"] = new_lr


class _PendingOptimizerSpec:

    def __init__(
        self,
        learning_rate,
        clipnorm=None,
    ):

        self.learning_rate = (
            learning_rate
        )

        self.clipnorm = clipnorm


def Adam(
    learning_rate=0.001,
    clipnorm=None,
):

    return _PendingOptimizerSpec(
        learning_rate,
        clipnorm,
    )


# ============================================================================
# KERAS-COMPATIBLE MODEL
# ============================================================================

class KerasCompatModel:

    def __init__(
        self,
        model_type,
        timesteps,
        features,
        hidden_size=64,
        dense_size=32,
    ):

        self.model_type = (
            model_type.lower()
        )

        self.timesteps = timesteps

        self.features = features

        # ------------------------------------------------------------
        # Network
        # ------------------------------------------------------------

        self.net = _RATNet(
            self.model_type,
            features,
            hidden_size,
            dense_size,
        ).to(DEVICE)

        # ------------------------------------------------------------
        # Loss weights
        #
        # Same as TensorFlow:
        #
        # latency = 1.0
        # pdr     = 1.5
        # ------------------------------------------------------------

        self.loss_weights = {
            "latency_ms": 1.0,
            "pdr": 1.5,
        }

        # ------------------------------------------------------------
        # Default optimizer
        # ------------------------------------------------------------

        torch_optimizer = (
            torch.optim.Adam(
                self.net.parameters(),
                lr=0.001,
                eps=_ADAM_EPS,
            )
        )

        self.optimizer = (
            _OptimizerProxy(
                torch_optimizer,
                0.001,
            )
        )

    # ========================================================================
    # COMPILE
    # ========================================================================

    def compile(
        self,
        optimizer=None,
        loss=None,
        loss_weights=None,
        metrics=None,
    ):

        if loss_weights is not None:

            self.loss_weights = dict(
                loss_weights
            )

        if optimizer is not None:

            if isinstance(
                optimizer,
                _PendingOptimizerSpec,
            ):

                torch_optimizer = (
                    torch.optim.Adam(
                        self.net.parameters(),
                        lr=optimizer.learning_rate,
                        eps=_ADAM_EPS,
                    )
                )

                self.optimizer = (
                    _OptimizerProxy(
                        torch_optimizer,
                        optimizer.learning_rate,
                        optimizer.clipnorm,
                    )
                )

            elif isinstance(
                optimizer,
                _OptimizerProxy,
            ):

                self.optimizer = (
                    optimizer
                )

    # ========================================================================
    # WEIGHTS
    # ========================================================================

    def get_weights(self):

        return copy.deepcopy(
            self.net.state_dict()
        )

    def set_weights(
        self,
        weights,
    ):

        self.net.load_state_dict(
            weights
        )

    # ========================================================================
    # NUMPY -> TORCH
    # ========================================================================

    @staticmethod
    def _to_tensor(x):

        if torch.is_tensor(x):

            return x.to(
                device=DEVICE,
                dtype=torch.float32,
            )

        return torch.as_tensor(
            np.asarray(x),
            dtype=torch.float32,
            device=DEVICE,
        )

    # ========================================================================
    # LOSS
    # ========================================================================

    def _forward_loss(
        self,
        x_t,
        y_lat_t,
        y_pdr_t,
    ):

        pred_lat, pred_pdr = (
            self.net(x_t)
        )

        # ------------------------------------------------------------
        # Latency MSE
        # ------------------------------------------------------------

        loss_lat = F.mse_loss(
            pred_lat.squeeze(-1),
            y_lat_t,
        )

        # ------------------------------------------------------------
        # PDR MSE
        # ------------------------------------------------------------

        loss_pdr = F.mse_loss(
            pred_pdr.squeeze(-1),
            y_pdr_t,
        )

        # ------------------------------------------------------------
        # Weighted total loss
        #
        # TensorFlow:
        #
        # latency: 1.0
        # pdr:     1.5
        # ------------------------------------------------------------

        total = (
            self.loss_weights.get(
                "latency_ms",
                1.0,
            )
            * loss_lat
            +
            self.loss_weights.get(
                "pdr",
                1.0,
            )
            * loss_pdr
        )

        return (
            total,
            loss_lat,
            loss_pdr,
        )

    # ========================================================================
    # EVALUATE
    # ========================================================================

    def _evaluate_arrays(
        self,
        X,
        y_dict,
        batch_size=32,
    ):
        """
        Evaluate loss + metrics over X / y_dict.

        IMPORTANT (Keras parity):
        Keras' model.evaluate() / validation step during fit()
        processes data in chunks of `batch_size` and, for a
        custom metric function passed via metrics=[rmse], wraps
        it in a MeanMetricWrapper that computes the metric PER
        BATCH and then takes a batch-size-weighted AVERAGE of
        those per-batch values.

        sqrt() is concave, so:

            mean(sqrt(mse_batch_1), sqrt(mse_batch_2), ...)
                <=
            sqrt(mean(mse_batch_1, mse_batch_2, ...))

        Computing a single sqrt() over the aggregated MSE (as a
        previous version of this function did) therefore gives a
        RMSE that is systematically slightly HIGHER than Keras'.
        Loss (MSE) itself is linear, so aggregation order does not
        matter there -- only the RMSE metric is affected.

        We replicate Keras exactly by chunking through the data
        and accumulating a weighted average of per-batch RMSE.
        """

        self.net.eval()

        X = np.asarray(X)

        n = len(X)

        batch_size = max(int(batch_size), 1)

        sum_loss = 0.0
        sum_lat = 0.0
        sum_pdr = 0.0
        sum_lat_rmse = 0.0
        sum_pdr_rmse = 0.0
        total_samples = 0

        with torch.no_grad():

            for start in range(0, n, batch_size):

                end = min(start + batch_size, n)
                current_batch_size = end - start

                xb = self._to_tensor(X[start:end])

                yb_lat = self._to_tensor(
                    y_dict["latency_ms"][start:end]
                )

                yb_pdr = self._to_tensor(
                    y_dict["pdr"][start:end]
                )

                (
                    total,
                    loss_lat,
                    loss_pdr,
                ) = self._forward_loss(
                    xb,
                    yb_lat,
                    yb_pdr,
                )

                batch_lat_rmse = float(
                    torch.sqrt(
                        torch.clamp(loss_lat, min=0.0)
                    ).item()
                )

                batch_pdr_rmse = float(
                    torch.sqrt(
                        torch.clamp(loss_pdr, min=0.0)
                    ).item()
                )

                sum_loss += total.item() * current_batch_size
                sum_lat += loss_lat.item() * current_batch_size
                sum_pdr += loss_pdr.item() * current_batch_size
                sum_lat_rmse += batch_lat_rmse * current_batch_size
                sum_pdr_rmse += batch_pdr_rmse * current_batch_size
                total_samples += current_batch_size

        safe_total = max(total_samples, 1)

        return [
            sum_loss / safe_total,
            sum_lat / safe_total,
            sum_pdr / safe_total,
            sum_lat_rmse / safe_total,
            sum_pdr_rmse / safe_total,
        ]

    def evaluate(
        self,
        x,
        y,
        verbose=0,
    ):

        y_dict = {
            key: np.asarray(value)
            for key, value in y.items()
        }

        return self._evaluate_arrays(
            np.asarray(x),
            y_dict,
        )

    # ========================================================================
    # PREDICT
    # ========================================================================

    def predict(
        self,
        x,
        batch_size=256,
        verbose=0,
    ):

        self.net.eval()

        X_arr = np.asarray(x)

        n = len(X_arr)

        if n == 0:

            return [
                np.empty(
                    (0, 1),
                    dtype=np.float32,
                ),
                np.empty(
                    (0, 1),
                    dtype=np.float32,
                ),
            ]

        lat_preds = []
        pdr_preds = []

        with torch.no_grad():

            for start in range(
                0,
                n,
                batch_size,
            ):

                end = min(
                    start + batch_size,
                    n,
                )

                xb = self._to_tensor(
                    X_arr[start:end]
                )

                pred_lat, pred_pdr = (
                    self.net(xb)
                )

                lat_preds.append(
                    pred_lat.cpu().numpy()
                )

                pdr_preds.append(
                    pred_pdr.cpu().numpy()
                )

        return [
            np.concatenate(
                lat_preds,
                axis=0,
            ),
            np.concatenate(
                pdr_preds,
                axis=0,
            ),
        ]

    # ========================================================================
    # FIT
    # ========================================================================

    def fit(
        self,
        x,
        y=None,
        epochs=1,
        batch_size=32,
        callbacks=None,
        validation_split=0.0,
        validation_data=None,
        verbose=1,
    ):

        callbacks = callbacks or []

        # ------------------------------------------------------------
        # Register callbacks
        # ------------------------------------------------------------

        for callback in callbacks:

            callback.set_model(
                self
            )

        # ------------------------------------------------------------
        # Data source
        # ------------------------------------------------------------

        if (
            y is None
            and hasattr(x, "X_data")
            and hasattr(x, "y_data_dict")
        ):

            # ----------------------------------------------------
            # Keras parity note:
            #
            # The original TF DataStreamGenerator subclasses
            # keras.utils.Sequence WITHOUT overriding
            # on_epoch_end(). Per the Keras docs, the `shuffle`
            # argument to fit() is also ignored entirely when x
            # is a generator/Sequence. Net effect: TF NEVER
            # shuffles batches for this code path -- batches are
            # always requested in fixed index order (0, 1, 2, ...).
            #
            # We must NOT shuffle here either, or PyTorch would
            # diverge from TF for automatic_train/incremental_train.
            # ----------------------------------------------------

            is_generator_input = True

            X_arr = np.asarray(
                x.X_data
            )

            y_dict = {
                key: np.asarray(value)
                for key, value in (
                    x.y_data_dict.items()
                )
            }

            step_batch_size = (
                x.batch_size
            )

        else:

            is_generator_input = False

            X_arr = np.asarray(x)

            y_dict = {
                key: np.asarray(value)
                for key, value in (
                    y.items()
                )
            }

            step_batch_size = (
                batch_size
            )

        # ------------------------------------------------------------
        # Validation
        # ------------------------------------------------------------

        if validation_data is not None:

            X_val, y_val_dict = (
                validation_data
            )

            X_val = np.asarray(
                X_val
            )

            y_val_dict = {
                key: np.asarray(value)
                for key, value in (
                    y_val_dict.items()
                )
            }

            X_tr = X_arr

            y_tr_dict = y_dict

        elif (
            validation_split
            and validation_split > 0
        ):

            n = len(X_arr)

            # ----------------------------------------------------
            # EXACT Keras split formula (data_adapter.py):
            #
            #   split_at = int(math.floor(n * (1 - validation_split)))
            #   train = arrays[:split_at]
            #   val   = arrays[split_at:]
            #
            # NOTE: this is floor(n * (1 - split)), NOT
            # round(n * split). The two can differ by one
            # sample depending on n and validation_split.
            # ----------------------------------------------------

            split_at = int(
                np.floor(
                    n * (1.0 - validation_split)
                )
            )

            split_at = min(
                max(split_at, 0),
                n,
            )

            X_tr = X_arr[
                :split_at
            ]

            X_val = X_arr[
                split_at:
            ]

            y_tr_dict = {
                key: value[
                    :split_at
                ]
                for key, value in (
                    y_dict.items()
                )
            }

            y_val_dict = {
                key: value[
                    split_at:
                ]
                for key, value in (
                    y_dict.items()
                )
            }

        else:

            X_tr = X_arr

            y_tr_dict = y_dict

            X_val = None

            y_val_dict = None

        # ------------------------------------------------------------
        # History
        # ------------------------------------------------------------

        history = History()

        # ------------------------------------------------------------
        # Callback begin
        # ------------------------------------------------------------

        for callback in callbacks:

            callback.on_train_begin()

        # ------------------------------------------------------------
        # Batch configuration
        # ------------------------------------------------------------

        n_tr = len(X_tr)

        step_batch_size = max(
            int(step_batch_size),
            1,
        )

        total_batches = int(
            np.ceil(
                n_tr
                / step_batch_size
            )
        )

        # ------------------------------------------------------------
        # Epoch loop
        # ------------------------------------------------------------

        for epoch in range(
            epochs
        ):

            for callback in callbacks:

                callback.on_epoch_begin(
                    epoch
                )

            self.net.train()

            # ----------------------------------------------------
            # Shuffle training data
            #
            # Keras model.fit() on raw arrays shuffles the
            # training indices at the start of every epoch by
            # default (shuffle=True). The validation split was
            # already taken from the tail BEFORE shuffling, so
            # only X_tr / y_tr_dict are reshuffled here.
            #
            # BUT: when the input is a DataStreamGenerator
            # (Keras Sequence equivalent), Keras NEVER shuffles
            # -- the `shuffle` kwarg is ignored for generators,
            # and our Sequence doesn't override on_epoch_end().
            # We must match that: no shuffle for generator input.
            # ----------------------------------------------------

            if not is_generator_input:

                perm = np.random.permutation(n_tr)

                X_tr_epoch = X_tr[perm]

                y_tr_dict_epoch = {
                    key: value[perm]
                    for key, value in y_tr_dict.items()
                }

            else:

                X_tr_epoch = X_tr

                y_tr_dict_epoch = y_tr_dict

            sum_loss_samples = 0.0

            sum_lat_samples = 0.0

            sum_pdr_samples = 0.0

            # Weighted sum of PER-BATCH RMSE (Keras metric parity
            # -- see _evaluate_arrays docstring for why this must
            # be tracked separately from sum_lat_samples/sum_pdr_samples).
            sum_lat_rmse_samples = 0.0

            sum_pdr_rmse_samples = 0.0

            total_samples = 0

            start_time = time.time()

            # --------------------------------------------------------
            # Progress bar
            # --------------------------------------------------------

            if verbose:

                print(
                    f"Epoch "
                    f"{epoch + 1}/{epochs}"
                )

                pbar = tqdm(
                    range(
                        0,
                        n_tr,
                        step_batch_size,
                    ),
                    total=total_batches,
                    bar_format=(
                        "{l_bar}{bar:20}{r_bar}"
                    ),
                    ascii="=> ",
                    unit="batch",
                    leave=True,
                )

            else:

                pbar = range(
                    0,
                    n_tr,
                    step_batch_size,
                )

            n_batches = 0

            # --------------------------------------------------------
            # Batch loop
            # --------------------------------------------------------

            for start in pbar:

                end = min(
                    start
                    + step_batch_size,
                    n_tr,
                )

                current_batch_size = (
                    end - start
                )

                xb = self._to_tensor(
                    X_tr_epoch[start:end]
                )

                yb_lat = self._to_tensor(
                    y_tr_dict_epoch[
                        "latency_ms"
                    ][start:end]
                )

                yb_pdr = self._to_tensor(
                    y_tr_dict_epoch[
                        "pdr"
                    ][start:end]
                )

                # ----------------------------------------------------
                # Reset gradients
                # ----------------------------------------------------

                self.optimizer.torch_optimizer.zero_grad(
                    set_to_none=True
                )

                # ----------------------------------------------------
                # Forward + loss
                # ----------------------------------------------------

                (
                    total,
                    loss_lat,
                    loss_pdr,
                ) = self._forward_loss(
                    xb,
                    yb_lat,
                    yb_pdr,
                )

                # ----------------------------------------------------
                # Backpropagation
                # ----------------------------------------------------

                total.backward()

                # ----------------------------------------------------
                # Optional gradient clipping
                # ----------------------------------------------------

                if (
                    self.optimizer.clipnorm
                    is not None
                ):

                    torch.nn.utils.clip_grad_norm_(
                        self.net.parameters(),
                        self.optimizer.clipnorm,
                    )

                # ----------------------------------------------------
                # Optimizer step
                # ----------------------------------------------------

                self.optimizer.torch_optimizer.step()

                # ----------------------------------------------------
                # Accumulate metrics
                # ----------------------------------------------------

                sum_loss_samples += (
                    total.item()
                    * current_batch_size
                )

                sum_lat_samples += (
                    loss_lat.item()
                    * current_batch_size
                )

                sum_pdr_samples += (
                    loss_pdr.item()
                    * current_batch_size
                )

                sum_lat_rmse_samples += (
                    float(np.sqrt(max(loss_lat.item(), 0.0)))
                    * current_batch_size
                )

                sum_pdr_rmse_samples += (
                    float(np.sqrt(max(loss_pdr.item(), 0.0)))
                    * current_batch_size
                )

                total_samples += (
                    current_batch_size
                )

                n_batches += 1

                # ----------------------------------------------------
                # Progress
                # ----------------------------------------------------

                if verbose:

                    curr_loss = (
                        sum_loss_samples
                        / max(
                            total_samples,
                            1,
                        )
                    )

                    curr_lat = (
                        sum_lat_samples
                        / max(
                            total_samples,
                            1,
                        )
                    )

                    curr_pdr = (
                        sum_pdr_samples
                        / max(
                            total_samples,
                            1,
                        )
                    )

                    # ------------------------------------------------
                    # RMSE shown live must use the SAME running
                    # batch-weighted-average-of-per-batch-RMSE
                    # logic as the final epoch metric (see
                    # sum_lat_rmse_samples / sum_pdr_rmse_samples
                    # below) -- not sqrt() of the cumulative MSE.
                    # Otherwise the live bar and the logged/history
                    # value disagree with each other.
                    # ------------------------------------------------

                    curr_lat_rmse = (
                        sum_lat_rmse_samples
                        / max(
                            total_samples,
                            1,
                        )
                    )

                    curr_pdr_rmse = (
                        sum_pdr_rmse_samples
                        / max(
                            total_samples,
                            1,
                        )
                    )

                    pbar.set_postfix(
                        {
                            "loss":
                                f"{curr_loss:.4f}",

                            "lat_loss":
                                f"{curr_lat:.4f}",

                            "pdr_loss":
                                f"{curr_pdr:.4f}",

                            "lat_rmse":
                                f"{curr_lat_rmse:.4f}",

                            "pdr_rmse":
                                f"{curr_pdr_rmse:.4f}",
                        }
                    )

            # --------------------------------------------------------
            # Epoch metrics
            # --------------------------------------------------------

            safe_total = max(
                total_samples,
                1,
            )

            train_loss = (
                sum_loss_samples
                / safe_total
            )

            train_lat_loss = (
                sum_lat_samples
                / safe_total
            )

            train_pdr_loss = (
                sum_pdr_samples
                / safe_total
            )

            logs = {

                "loss":
                    train_loss,

                "latency_ms_loss":
                    train_lat_loss,

                "pdr_loss":
                    train_pdr_loss,

                "latency_ms_rmse":
                    sum_lat_rmse_samples / safe_total,

                "pdr_rmse":
                    sum_pdr_rmse_samples / safe_total,
            }

            # --------------------------------------------------------
            # Validation
            # --------------------------------------------------------

            if (
                X_val is not None
                and len(X_val) > 0
            ):

                (
                    val_total,
                    val_lat,
                    val_pdr,
                    val_lat_rmse,
                    val_pdr_rmse,
                ) = self._evaluate_arrays(
                    X_val,
                    y_val_dict,
                    batch_size=step_batch_size,
                )

                logs.update(
                    {

                        "val_loss":
                            val_total,

                        "val_latency_ms_loss":
                            val_lat,

                        "val_pdr_loss":
                            val_pdr,

                        "val_latency_ms_rmse":
                            val_lat_rmse,

                        "val_pdr_rmse":
                            val_pdr_rmse,
                    }
                )

            # --------------------------------------------------------
            # Save history
            # --------------------------------------------------------

            history._append(
                logs
            )

            # --------------------------------------------------------
            # Epoch display
            # --------------------------------------------------------

            if verbose:

                elapsed = (
                    time.time()
                    - start_time
                )

                ms_per_step = (
                    elapsed
                    / max(
                        n_batches,
                        1,
                    )
                    * 1000
                )

                summary = (
                    f"{n_batches}/{n_batches} "
                    f"- {elapsed:.0f}s "
                    f"{ms_per_step:.0f}ms/step "
                    f"- loss: "
                    f"{train_loss:.4f} "
                    f"- latency_ms_loss: "
                    f"{train_lat_loss:.4f} "
                    f"- pdr_loss: "
                    f"{train_pdr_loss:.4f} "
                    f"- latency_ms_rmse: "
                    f"{logs['latency_ms_rmse']:.4f} "
                    f"- pdr_rmse: "
                    f"{logs['pdr_rmse']:.4f}"
                )

                if "val_loss" in logs:

                    summary += (
                        f" - val_loss: "
                        f"{logs['val_loss']:.4f}"

                        f" - val_latency_ms_loss: "
                        f"{logs['val_latency_ms_loss']:.4f}"

                        f" - val_pdr_loss: "
                        f"{logs['val_pdr_loss']:.4f}"

                        f" - val_latency_ms_rmse: "
                        f"{logs['val_latency_ms_rmse']:.4f}"

                        f" - val_pdr_rmse: "
                        f"{logs['val_pdr_rmse']:.4f}"
                    )

                print(
                    summary
                )

            # --------------------------------------------------------
            # Callbacks
            # --------------------------------------------------------

            for callback in callbacks:

                callback.on_epoch_end(
                    epoch,
                    logs,
                )

            # --------------------------------------------------------
            # Early stopping
            # --------------------------------------------------------

            if any(
                getattr(
                    callback,
                    "stopped",
                    False,
                )
                for callback in callbacks
            ):

                break

        # ------------------------------------------------------------
        # Training end
        # ------------------------------------------------------------

        for callback in callbacks:

            callback.on_train_end()

        return history

    # ========================================================================
    # SAVE
    # ========================================================================

    def save(
        self,
        path,
    ):

        parent = os.path.dirname(
            os.path.abspath(path)
        )

        os.makedirs(
            parent,
            exist_ok=True,
        )

        torch.save(
            {
                "state_dict":
                    self.net.state_dict(),

                "model_type":
                    self.model_type,

                "timesteps":
                    self.timesteps,

                "features":
                    self.features,
            },
            path,
        )


# ============================================================================
# LOAD MODEL
# ============================================================================

def load_model(
    path,
    custom_objects=None,
):
    """
    Load a PyTorch model saved with model.save().
    """

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False,
    )

    model = KerasCompatModel(
        checkpoint["model_type"],
        checkpoint["timesteps"],
        checkpoint["features"],
    )

    model.net.load_state_dict(
        checkpoint["state_dict"]
    )

    model.net.to(
        DEVICE
    )

    return model


# ============================================================================
# BUILD MODEL
# ============================================================================

def build_model(
    model_type,
    timesteps,
    features,
):
    """
    Build a new model.

    Same signature as the original TensorFlow implementation.
    """

    model = KerasCompatModel(
        model_type,
        timesteps,
        features,
    )

    # Equivalent to the original:

    # model.compile(
    #     Adam(learning_rate=0.001),
    #     loss={'latency_ms': 'mse', 'pdr': 'mse'},
    #     loss_weights={'latency_ms': 1.0, 'pdr': 1.5},
    #     metrics={'latency_ms': [rmse], 'pdr': [rmse]}
    # )

    model.compile(
        Adam(
            learning_rate=0.001
        ),
        loss={
            "latency_ms": "mse",
            "pdr": "mse",
        },
        loss_weights={
            "latency_ms": 1.0,
            "pdr": 1.5,
        },
        metrics={
            "latency_ms": [rmse],
            "pdr": [rmse],
        },
    )

    return model


# ============================================================================
# DATA STREAM GENERATOR
# ============================================================================

class DataStreamGenerator:

    def __init__(
        self,
        X_data,
        y_data_dict,
        batch_size=1,
    ):

        self.X_data = X_data

        self.y_data_dict = (
            y_data_dict
        )

        self.batch_size = (
            batch_size
        )

    def __len__(self):

        return int(
            np.ceil(
                len(self.X_data)
                / self.batch_size
            )
        )

    def __getitem__(
        self,
        idx,
    ):

        start = (
            idx
            * self.batch_size
        )

        end = (
            (idx + 1)
            * self.batch_size
        )

        batch_x = (
            self.X_data[
                start:end
            ]
        )

        batch_y_latency = (
            self.y_data_dict[
                "latency_ms"
            ][start:end]
        )

        batch_y_pdr = (
            self.y_data_dict[
                "pdr"
            ][start:end]
        )

        return (
            np.asarray(
                batch_x
            ),
            {
                "latency_ms":
                    np.asarray(
                        batch_y_latency
                    ),

                "pdr":
                    np.asarray(
                        batch_y_pdr
                    ),
            },
        )


# ============================================================================
# INCREMENTAL TRAINING
# ============================================================================

def incremental_train(
    model,
    new_X,
    new_y,
    epochs=1,
    batch_size=1,
):

    print(
        "Retraining with new data..."
    )

    generator = (
        DataStreamGenerator(
            new_X,
            new_y,
            batch_size=batch_size,
        )
    )

    model.fit(
        generator,
        epochs=epochs,
        verbose=1,
        callbacks=[
            EarlyStopping(
                patience=2,
                restore_best_weights=False,
            )
        ],
    )


# ============================================================================
# GENERATE NEW MEASUREMENT
# ============================================================================

def generate_new_measurement(
    x_new_data,
    y_new_data,
    index,
):

    if index >= len(
        x_new_data
    ):

        raise IndexError(
            "No more new measurements "
            "available in dataset."
        )

    x_new = (
        x_new_data[index]
    )

    y_new = (
        y_new_data[index]
    )

    return (
        x_new.reshape(
            1,
            *x_new.shape,
        ),
        y_new.reshape(
            1,
            *y_new.shape,
        ),
    )


# ============================================================================
# PREDICT AND RETRAIN
# ============================================================================

def predict_and_retrain(
    model,
    x_data,
    y_data,
    steps,
    start=0,
):

    for step in range(
        start,
        steps,
    ):

        new_x, new_y = (
            generate_new_measurement(
                x_data,
                y_data,
                step,
            )
        )

        prediction = (
            model.predict(
                new_x
            )
        )

        pred_latency = (
            prediction[0][0, 0]
        )

        pred_pdr = (
            prediction[1][0, 0]
        )

        actual_latency = (
            new_y[0, 0]
        )

        actual_pdr = (
            new_y[0, 1]
        )

        print(
            f"Step {step + 1}: "
            f"Predicted: "
            f"{pred_latency:.4f},"
            f"{pred_pdr:.4f}, "
            f"Actual: "
            f"{actual_latency:.4f},"
            f"{actual_pdr:.4f}"
        )

        print(
            f"Retraining model with "
            f"new data at step "
            f"{step + 1}..."
        )

        incremental_train(
            model,
            new_x,
            {
                "latency_ms":
                    new_y[:, 0],

                "pdr":
                    new_y[:, 1],
            },
        )

    print(
        "Updated model ready for "
        "future predictions."
    )


# ============================================================================
# PROCESS BATCH
# ============================================================================

def _process_batch(
    model,
    x_new,
    y_new,
    gps_scaler,
    latency_scaler,
):

    x_batch = np.asarray(
        x_new
    )

    preds = model.predict(
        x_batch,
        verbose=0,
    )

    pred_latencies_norm = (
        preds[0].flatten()
    )

    pred_pdrs_norm = (
        preds[1].flatten()
    )

    # ------------------------------------------------------------
    # GPS inverse transform
    # ------------------------------------------------------------

    lat_lons = (
        gps_scaler.inverse_transform(
            x_batch[:, -1, :2]
        )
    )

    # ------------------------------------------------------------
    # Latency
    # ------------------------------------------------------------

    pred_latencies_norm = (
        np.clip(
            pred_latencies_norm,
            0.0,
            1.0,
        )
    )

    pred_latencies = (
        latency_scaler.inverse_transform(
            pred_latencies_norm.reshape(
                -1,
                1,
            )
        ).flatten()
    )

    # ------------------------------------------------------------
    # PDR
    # ------------------------------------------------------------

    pred_pdrs = (
        np.clip(
            pred_pdrs_norm,
            0.0,
            1.0,
        )
    )

    # ------------------------------------------------------------
    # Actual values
    # ------------------------------------------------------------

    y_arr = np.asarray(
        y_new
    )

    actual_latencies = (
        latency_scaler.inverse_transform(
            y_arr[:, 0].reshape(
                -1,
                1,
            )
        ).flatten()
    )

    actual_pdrs = (
        np.clip(
            y_arr[:, 1],
            0.0,
            1.0,
        )
    )

    # ------------------------------------------------------------
    # Errors
    # ------------------------------------------------------------

    mae_lats = np.abs(
        pred_latencies
        - actual_latencies
    )

    rmse_lat = np.sqrt(
        np.mean(
            (
                pred_latencies
                - actual_latencies
            ) ** 2
        )
    )

    mae_pdrs_arr = np.abs(
        pred_pdrs
        - actual_pdrs
    )

    rmse_pdr = np.sqrt(
        np.mean(
            (
                pred_pdrs
                - actual_pdrs
            ) ** 2
        )
    )

    # ------------------------------------------------------------
    # CSV
    # ------------------------------------------------------------

    entries = []

    for j in range(
        len(x_new)
    ):

        entries.append(
            f"{lat_lons[j, 0]},"
            f"{lat_lons[j, 1]},"
            f"{pred_latencies[j]},"
            f"{actual_latencies[j]},"
            f"{mae_lats[j]},"
            f"{rmse_lat},"
            f"{pred_pdrs[j]},"
            f"{actual_pdrs[j]},"
            f"{mae_pdrs_arr[j]},"
            f"{rmse_pdr}"
        )

    return entries


# ============================================================================
# AUTOMATIC INCREMENTAL TRAINING
# ============================================================================

def automatic_train(
    model,
    X_new_data,
    y_new_data,
    batch_size=32,
    N=500,
    validation=0.15,
    log_file="prediction_log.csv",
    rat="dsrc",
    model_type="lstm",
):

    # ------------------------------------------------------------
    # Scalers
    # ------------------------------------------------------------

    gps_scaler = (
        create_gps_scaler()
    )

    latency_scaler = (
        create_latency_scaler(
            rat
        )
    )

    # ------------------------------------------------------------
    # Log file
    # ------------------------------------------------------------

    with open(
        log_file,
        "w",
    ) as f:

        f.write(
            "latitude,longitude,"
            "pred_latency,actual_latency,"
            "mae_latency,rmse_latency,"
            "pred_pdr,actual_pdr,"
            "mae_pdr,rmse_pdr\n"
        )

    # ------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------

    x_new = []

    y_new = []

    log_entries = []

    # ------------------------------------------------------------
    # Validation split
    # ------------------------------------------------------------

    validation_split = int(
        validation
        * len(X_new_data)
    )

    X_val = (
        X_new_data[
            :validation_split
        ]
    )

    y_val = (
        y_new_data[
            :validation_split
        ]
    )

    X_new_data = (
        X_new_data[
            validation_split:
        ]
    )

    y_new_data = (
        y_new_data[
            validation_split:
        ]
    )

    # ------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------

    for i in tqdm(
        range(
            len(X_new_data)
        ),
        desc="Processing new data",
        unit="seq",
    ):

        x_new.append(
            X_new_data[i]
        )

        y_new.append(
            y_new_data[i]
        )

        # --------------------------------------------------------
        # Retrain every N samples
        # --------------------------------------------------------

        if len(x_new) >= N:

            # ----------------------------------------------------
            # Prediction before retraining
            # ----------------------------------------------------

            log_entries.extend(
                _process_batch(
                    model,
                    x_new,
                    y_new,
                    gps_scaler,
                    latency_scaler,
                )
            )

            # ----------------------------------------------------
            # Training targets
            # ----------------------------------------------------

            y_new_dict = {
                "latency_ms":
                    np.asarray(
                        y_new
                    )[:, 0],

                "pdr":
                    np.asarray(
                        y_new
                    )[:, 1],
            }

            y_val_dict = {
                "latency_ms":
                    np.asarray(
                        y_val
                    )[:, 0],

                "pdr":
                    np.asarray(
                        y_val
                    )[:, 1],
            }

            # ----------------------------------------------------
            # Generator
            # ----------------------------------------------------

            generator = (
                DataStreamGenerator(
                    x_new,
                    y_new_dict,
                    batch_size,
                )
            )

            # ----------------------------------------------------
            # Incremental training
            #
            # Same as TensorFlow:
            #
            # epochs=1
            # EarlyStopping(patience=2)
            # ----------------------------------------------------

            model.fit(
                generator,
                epochs=1,
                verbose=1,
                callbacks=[
                    EarlyStopping(
                        patience=2,
                        restore_best_weights=False,
                    )
                ],
                validation_data=(
                    np.asarray(X_val),
                    y_val_dict,
                ),
            )

            # ----------------------------------------------------
            # Clear buffer
            # ----------------------------------------------------

            x_new = []

            y_new = []

            # ----------------------------------------------------
            # Write log
            # ----------------------------------------------------

            with open(
                log_file,
                "a",
            ) as f:

                for entry in (
                    log_entries
                ):

                    f.write(
                        entry
                        + "\n"
                    )

            log_entries = []

    # ------------------------------------------------------------
    # Remaining samples
    # ------------------------------------------------------------

    if len(x_new) > 0:

        log_entries.extend(
            _process_batch(
                model,
                x_new,
                y_new,
                gps_scaler,
                latency_scaler,
            )
        )

        with open(
            log_file,
            "a",
        ) as f:

            for entry in (
                log_entries
            ):

                f.write(
                    entry
                    + "\n"
                )

        log_entries = []

    # ------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------

    save_path = os.path.join(
        MODEL_DIR,
        (
            f"retrained_"
            f"{model_type}_"
            f"{rat}_"
            f"{int(time.time())}.pth"
        ),
    )

    model.save(
        save_path
    )

    print(
        f"Retrained model saved to "
        f"{save_path}"
    )