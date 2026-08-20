"""
Six models for multi-horizon (1/5/21-day) forecasting of log-returns
of price and market capitalization.
  1. RW      - Random Walk (naive, closed-form)
  2. ARIMA   - classical statistical baseline, native multi-step forecast
  3. TFT     - Temporal Fusion Transformer (compact, faithful implementation:
               variable-selection networks, gated residual networks, LSTM
               encoder, interpretable multi-head attention, multi-horizon head)
  4. XGBoost - gradient-boosted trees, direct strategy (one model per horizon)
  5. LSTM    - sequence model, multi-horizon output head, 2-unit bottleneck
               (Latent_Z1, Latent_Z2) for downstream hybrid & SHAP-style analysis
  6. Hybrid  - LSTM latents concatenated with the 28 raw features -> XGBoost
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

torch.manual_seed(42)
np.random.seed(42)

HORIZON_LIST = [1, 5, 21]  # daily, weekly, monthly (trading days)
LOOKBACK = 30


# ----------------------------- utilities -----------------------------------

def make_sequences(X, y_dict, lookback=LOOKBACK, horizons=HORIZON_LIST):
    """X: (n, k) feature matrix (already scaled). y_dict: {h: array of length n}
    (h-step-ahead log return, already NaN for last h rows).
    Returns seq_X (m, lookback, k), seq_y (m, n_horizons), end_idx (position in
    original array of the *last* lookback day, i.e. prediction is made from here)."""
    n = X.shape[0]
    max_h = max(horizons)
    seqs, ys, idxs = [], [], []
    for t in range(lookback - 1, n - max_h):
        seqs.append(X[t - lookback + 1: t + 1])
        ys.append([y_dict[h][t] for h in horizons])
        idxs.append(t)
    return np.array(seqs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(idxs)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def mape(actual_level, pred_level):
    mask = actual_level != 0
    return float(np.mean(np.abs((actual_level[mask] - pred_level[mask]) / actual_level[mask])) * 100)


def r2(a, b):
    ss_res = np.sum((a - b) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')


# ----------------------------- 1. Random Walk -------------------------------

def fit_predict_rw(level_series, idxs, horizons=HORIZON_LIST):
    """h-step forecast = last observed level (no drift). Returns dict h -> pred levels."""
    preds = {h: level_series[idxs] for h in horizons}
    return preds


# ----------------------------- 2. ARIMA -------------------------------------

def fit_predict_arima(level_train, level_series, train_end_idx, idxs, horizons=HORIZON_LIST,
                       refit_every=20):
    """Fit ARIMA on log-level train data (grid search small (p,d,q) by AIC), then
    produce native multi-step forecasts anchored at each idx. Refits periodically
    (every `refit_every` steps) on all data observed so far and forecasts far
    enough ahead to cover the whole block -- simple, robust, and tractable."""
    log_level = np.log(level_series)
    best_aic, best_order = np.inf, None
    for p in [0, 1, 2]:
        for q in [0, 1, 2]:
            try:
                r = ARIMA(log_level[:train_end_idx], order=(p, 1, q)).fit()
                if r.aic < best_aic:
                    best_aic, best_order = r.aic, (p, 1, q)
            except Exception:
                continue
    if best_order is None:
        best_order = (1, 1, 1)

    max_h = max(horizons)
    preds = {h: [] for h in horizons}
    idxs = np.asarray(idxs)
    i = 0
    while i < len(idxs):
        block = idxs[i:i + refit_every]
        fit_upto = int(block[0])  # fit on everything strictly before this block starts
        res = ARIMA(log_level[:fit_upto], order=best_order).fit()
        steps_needed = int(block[-1] - block[0]) + max_h + 1
        fc = res.forecast(steps=steps_needed)
        for t in block:
            off = int(t - fit_upto)
            for h in horizons:
                preds[h].append(np.exp(fc[off + h - 1]))
        i += refit_every
    for h in horizons:
        preds[h] = np.array(preds[h])
    return preds, best_order


# ----------------------------- 3. XGBoost -----------------------------------

def fit_predict_xgboost(Xtr, ytr, Xval, yval, Xall, params_override=None):
    """Direct strategy: one model per horizon. Small Bayesian-style random search
    (bounded) over depth/lr/n_estimators, val-MAPE-driven, matching the spirit of
    the original Optuna-based tuning but dependency-light."""
    rng = np.random.RandomState(42)
    best_params, best_model, best_val_mse = None, None, np.inf
    n_trials = 15
    for _ in range(n_trials):
        params = {
            'max_depth': rng.choice([3, 4, 5, 6, 7]),
            'learning_rate': 10 ** rng.uniform(-2, -1.3),
            'n_estimators': int(rng.choice([100, 150, 200, 300, 400, 500])),
            'subsample': rng.uniform(0.7, 1.0),
            'colsample_bytree': rng.uniform(0.7, 1.0),
            'random_state': 42,
            'n_jobs': 1,
            'verbosity': 0,
        }
        if params_override:
            params.update(params_override)
        model = xgb.XGBRegressor(**params)
        model.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
        pred_val = model.predict(Xval)
        mse = np.mean((pred_val - yval) ** 2)
        if mse < best_val_mse:
            best_val_mse, best_params, best_model = mse, params, model
    pred_all = best_model.predict(Xall)
    return pred_all, best_params, best_model


# ----------------------------- 4. LSTM (multi-horizon + bottleneck) --------

class LSTMMultiHorizon(nn.Module):
    def __init__(self, n_features, hidden=32, n_horizons=3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.bottleneck = nn.Linear(hidden, 2)
        self.act = nn.Tanh()
        self.out = nn.Linear(2, n_horizons)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h_last = h_n[-1]
        z = self.act(self.bottleneck(h_last))
        y = self.out(z)
        return y, z


def train_torch_model(model, Xtr, ytr, Xval, yval, max_epochs=50, patience=8, lr=1e-3, batch_size=64,
                       weight_decay=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)
    yval_t = torch.tensor(yval, dtype=torch.float32)

    best_val, best_state, wait = np.inf, None, 0
    n = Xtr_t.shape[0]
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            out = model(Xtr_t[idx])
            pred = out[0] if isinstance(out, tuple) else out
            loss = loss_fn(pred, ytr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            out = model(Xval_t)
            pred = out[0] if isinstance(out, tuple) else out
            vloss = loss_fn(pred, yval_t).item()
        if vloss < best_val - 1e-6:
            best_val, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, epoch + 1, best_val


def train_torch_model_with_search(model_fn, Xtr, ytr, Xval, yval, lr_grid=(1e-3, 4e-4, 1.5e-4),
                                   weight_decay=1e-4, max_epochs=60, patience=10, batch_size=64):
    """Small learning-rate search (val-loss selected), matching the tuning rigor
    given to the tree-based models. model_fn() must return a fresh, unfit model."""
    best = None
    for lr in lr_grid:
        m = model_fn()
        m, n_ep, vloss = train_torch_model(m, Xtr, ytr, Xval, yval, max_epochs=max_epochs,
                                            patience=patience, lr=lr, batch_size=batch_size,
                                            weight_decay=weight_decay)
        if best is None or vloss < best[2]:
            best = (m, n_ep, vloss, lr)
    return best[0], best[1], best[3]


# ----------------------------- 5. TFT (compact, faithful) -------------------

class GatedResidualNetwork(nn.Module):
    """GRN: the core TFT building block (Lim et al., 2021)."""
    def __init__(self, d_in, d_hidden, d_out, dropout=0.1):
        super().__init__()
        self.lin1 = nn.Linear(d_in, d_hidden)
        self.elu = nn.ELU()
        self.lin2 = nn.Linear(d_hidden, d_out)
        self.gate = nn.Linear(d_out, d_out * 2)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.ln = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.elu(self.lin1(x))
        h = self.drop(self.lin2(h))
        gate_in = self.gate(h)
        a, b = gate_in.chunk(2, dim=-1)
        gated = torch.sigmoid(a) * b
        return self.ln(self.skip(x) + gated)


class VariableSelectionNetwork(nn.Module):
    """Per-timestep soft feature gating: learns which of the k inputs matter."""
    def __init__(self, n_vars, d_model, dropout=0.1):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.var_grns = nn.ModuleList([GatedResidualNetwork(1, d_model, d_model, dropout) for _ in range(n_vars)])
        self.weight_grn = GatedResidualNetwork(n_vars, d_model, n_vars, dropout)

    def forward(self, x):
        # x: (batch, time, n_vars)
        b, t, k = x.shape
        processed = torch.stack([self.var_grns[i](x[..., i:i + 1]) for i in range(k)], dim=-2)  # (b,t,k,d)
        flat = x.reshape(b * t, k)
        weights = self.weight_grn(flat).reshape(b, t, k)
        weights = torch.softmax(weights, dim=-1).unsqueeze(-1)  # (b,t,k,1)
        combined = (processed * weights).sum(dim=-2)  # (b,t,d)
        return combined, weights.squeeze(-1)  # also return for interpretability


class TemporalFusionTransformerCompact(nn.Module):
    """A compact, faithful TFT: variable selection -> LSTM encoder -> gated
    skip -> interpretable multi-head attention -> position-wise GRN -> multi
    -horizon output head. Designed to be trainable on CPU in seconds-minutes."""
    def __init__(self, n_features, d_model=16, n_heads=2, n_horizons=3, dropout=0.1):
        super().__init__()
        self.vsn = VariableSelectionNetwork(n_features, d_model, dropout)
        self.lstm_enc = nn.LSTM(d_model, d_model, batch_first=True)
        self.gate_after_lstm = GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_attn = nn.LayerNorm(d_model)
        self.pos_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout)
        self.head = nn.Linear(d_model, n_horizons)
        self.bottleneck = nn.Linear(d_model, 2)  # for TFT-native interpretability vector
        self._init_output_layers()

    def _init_output_layers(self):
        # Small-gain init on the regression head: return series are ~zero-mean
        # with small variance, so the network should start near that prior
        # rather than at an arbitrary random offset that gated/attention paths
        # can then struggle to correct (observed empirically: without this,
        # training occasionally collapses to a large constant bias per horizon).
        nn.init.uniform_(self.head.weight, -0.01, 0.01)
        nn.init.zeros_(self.head.bias)
        nn.init.uniform_(self.bottleneck.weight, -0.01, 0.01)
        nn.init.zeros_(self.bottleneck.bias)

    def forward(self, x, return_attn=False):
        combined, var_weights = self.vsn(x)              # (b,t,d)
        enc, _ = self.lstm_enc(combined)                  # (b,t,d)
        enc = self.gate_after_lstm(enc + combined)         # gated residual skip
        attn_out, attn_w = self.attn(enc, enc, enc, need_weights=True, average_attn_weights=True)
        x2 = self.ln_attn(enc + attn_out)
        x2 = self.pos_grn(x2)
        last = x2[:, -1, :]
        y = self.head(last)
        z = torch.tanh(self.bottleneck(last))
        if return_attn:
            return y, z, attn_w, var_weights
        return y, z


# ----------------------------- 6. Hybrid (LSTM-latent + XGBoost) -----------

def build_hybrid_features(raw_28_features, latents_z1z2):
    """Concatenate the 28 raw features with (Latent_Z1, Latent_Z2) -> 30 columns."""
    return np.concatenate([raw_28_features, latents_z1z2], axis=1)
