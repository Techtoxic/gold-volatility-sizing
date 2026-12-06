"""LSTM model (brief 6.3), PyTorch on CPU.

Input for decision hour h:
- a sequence of the last 48 valid hours up to and including h, each with 7 values:
  ln RV, ln range (ln of high/low), absolute return, New York hour sin/cos, New York day-of-week sin/cos;
- the hour h+1 calendar and news features (known in advance), joined after the LSTM layer.

Network: one LSTM layer (hidden size 32 or 64) -> dropout -> concatenated with the h+1 features -> dense layer
(32, ReLU) -> one output, the forecast of y = ln RV_{h+1} (standardised). Adam, batch 256, MSE loss, at most 50
epochs, early stopping with patience 5 on the last 20% of the training window (time order); the weights of the best
epoch are kept. Three seeds are trained and their forecasts averaged.

Fitted steps use training rows only (brief 5.3): the means and standard deviations used to standardise inputs and
the target come from the first 80% of the training window, the part the weights are fitted on. Duan's smearing
factor comes from the residuals of the seed-averaged forecast on the last 20% (lead decision 4).

"Valid hours" for the sequence: hours with at least 45 returns and a finite ln RV, ln range and absolute return
(the hour needs a close for its return). Decision hour h always qualifies, because feature rows need h valid and a
return for h.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from volsize.data.clock import NEW_YORK
from volsize.models.common import smearing_factor, variance_from_log
from volsize.models.lgbm import split_for_early_stopping

SEQ_SCALED = ["ln_rv", "ln_range", "abs_ret"]          # standardised with training statistics
SEQ_CYCLIC = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
HEAD_SCALED = ["hours_since_open_next", "hours_to_next_event"]
HEAD_BINARY = ["nfp_next", "cpi_next", "fomc_next", "event_in_h"]
HEAD_CYCLIC = ["ny_hour_sin", "ny_hour_cos", "utc_hour_sin", "utc_hour_cos", "dow_next_sin", "dow_next_cos"]


def cyclic(values, period):
    angle = 2 * np.pi * np.asarray(values, dtype=float) / period
    return np.sin(angle), np.cos(angle)


def sequence_table(hourly):
    """One row per valid hour with the 7 sequence inputs (unscaled), in time order."""
    close = hourly["close"]
    t = pd.DataFrame(index=hourly.index)
    t["ln_rv"] = np.log(hourly["rv"].where(hourly["rv"] > 0))
    t["ln_range"] = np.log(hourly["high"] / hourly["low"])
    t["abs_ret"] = np.log(close / close.shift(1)).abs()
    ny = hourly.index.tz_convert(NEW_YORK)
    t["hour_sin"], t["hour_cos"] = cyclic(ny.hour, 24)
    t["dow_sin"], t["dow_cos"] = cyclic(ny.day_of_week, 7)
    keep = hourly["valid"].to_numpy() & np.isfinite(t[SEQ_SCALED]).all(axis=1).to_numpy()
    return t[keep]


def head_table(rows):
    """The hour h+1 features joined after the LSTM layer (unscaled)."""
    h = pd.DataFrame(index=rows.index)
    for col in HEAD_SCALED + HEAD_BINARY:
        h[col] = rows[col].astype(float)
    h["ny_hour_sin"], h["ny_hour_cos"] = cyclic(rows["ny_hour_next"], 24)
    h["utc_hour_sin"], h["utc_hour_cos"] = cyclic(rows["utc_hour_next"], 24)
    h["dow_next_sin"], h["dow_next_cos"] = cyclic(rows["ny_weekday_next"], 7)
    return h


def fit_scaler(frame, columns):
    """Mean and standard deviation of `columns`, from the rows given (the training rows only)."""
    mean = frame[columns].mean()
    std = frame[columns].std().replace(0, 1.0)
    return {"mean": mean, "std": std}


def apply_scaler(frame, scaler):
    out = frame.copy()
    cols = list(scaler["mean"].index)
    out[cols] = (out[cols] - scaler["mean"]) / scaler["std"]
    return out


class Net(nn.Module):
    def __init__(self, n_seq, n_head, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.dense = nn.Sequential(nn.Linear(hidden + n_head, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, head):
        _, (h_last, _) = self.lstm(seq)
        z = torch.cat([self.drop(h_last[-1]), head], dim=1)
        return self.dense(z).squeeze(1)


class LSTMModel:
    name = "lstm"

    def __init__(self, hourly, cfg, hidden, dropout=0.2, learning_rate=1e-3, n_seeds=None):
        c = cfg["models"]["lstm"]
        self.seq = sequence_table(hourly)
        self.seq_len = c["sequence_hours"]
        self.batch = c["batch_size"]
        self.max_epochs = c["max_epochs"]
        self.patience = c["patience"]
        self.share = c["early_stopping_share"]
        self.n_seeds = n_seeds or c["n_seeds"]
        self.hidden, self.dropout, self.lr = hidden, dropout, learning_rate
        self.seed = cfg["seed"]
        self.curves = []          # learning curves: one record per (month, seed, epoch)

    @classmethod
    def from_final(cls, hourly, final):
        """Build the model from configs/final.yaml alone (Phase 5 and the smoke check)."""
        f = final["lstm"]
        if (list(f["sequence_inputs"]) != SEQ_SCALED + SEQ_CYCLIC
                or list(f["head_inputs"]) != HEAD_SCALED + HEAD_BINARY + HEAD_CYCLIC):
            raise ValueError("final.yaml LSTM inputs differ from the code's inputs")
        if f["dense_units"] != 32:
            raise ValueError("the network's dense layer is fixed at 32 units in this code")
        cfg = {"seed": final["seed"], "models": {"lstm": {k: f[k] for k in (
            "sequence_hours", "batch_size", "max_epochs", "patience", "early_stopping_share", "n_seeds")}}}
        return cls(hourly, cfg, hidden=f["hidden_size"], dropout=f["dropout"], learning_rate=f["learning_rate"])

    # --- inputs ---------------------------------------------------------------------------------------------
    def positions(self, rows):
        """Position of each decision hour in the sequence table; -1 if it is missing or has < 48 hours before."""
        pos = self.seq.index.get_indexer(rows.index)
        pos[pos < self.seq_len - 1] = -1
        return pos

    def arrays(self, rows, seq_scaler, head_scaler):
        """(sequence array [n, 48, 7], head array [n, 10], mask of rows that have a full sequence)."""
        pos = self.positions(rows)
        ok = pos >= 0
        seq = apply_scaler(self.seq, seq_scaler)[SEQ_SCALED + SEQ_CYCLIC].to_numpy(dtype=np.float32)
        window = pos[ok][:, None] + np.arange(-self.seq_len + 1, 1)[None, :]
        head = apply_scaler(head_table(rows[ok]), head_scaler)[HEAD_SCALED + HEAD_BINARY + HEAD_CYCLIC]
        return seq[window], head.to_numpy(dtype=np.float32), ok

    def scalers(self, fit_rows):
        """Standardisation fitted on the fitting rows only: sequence hours up to the last fitting decision hour,
        and the fitting rows' own h+1 features and targets."""
        seq_train = self.seq[self.seq.index <= fit_rows.index.max()]
        return (fit_scaler(seq_train, SEQ_SCALED), fit_scaler(head_table(fit_rows), HEAD_SCALED),
                {"mean": fit_rows["y"].mean(), "std": fit_rows["y"].std()})

    # --- training -------------------------------------------------------------------------------------------
    def train_one(self, seed, xs_fit, xh_fit, y_fit, xs_hold, xh_hold, y_hold, month):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net(xs_fit.shape[2], xh_fit.shape[1], self.hidden, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        xs_fit, xh_fit, y_fit = map(torch.from_numpy, (xs_fit, xh_fit, y_fit))
        xs_hold, xh_hold, y_hold = map(torch.from_numpy, (xs_hold, xh_hold, y_hold))
        best_loss, best_state, bad_epochs = np.inf, None, 0
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            order = rng.permutation(len(y_fit))
            total = 0.0
            for start in range(0, len(order), self.batch):
                idx = torch.from_numpy(order[start:start + self.batch])
                opt.zero_grad()
                loss = loss_fn(net(xs_fit[idx], xh_fit[idx]), y_fit[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            net.eval()
            with torch.no_grad():
                hold_loss = loss_fn(net(xs_hold, xh_hold), y_hold).item()
            self.curves.append({"month_start": month, "seed": seed, "epoch": epoch,
                                "train_loss": total / len(order), "holdout_loss": hold_loss})
            if hold_loss < best_loss:
                best_loss, bad_epochs = hold_loss, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        return net

    def fit(self, train):
        fit_rows, hold_rows = split_for_early_stopping(train, self.share)
        seq_scaler, head_scaler, y_scaler = self.scalers(fit_rows)
        xs_f, xh_f, ok_f = self.arrays(fit_rows, seq_scaler, head_scaler)
        xs_h, xh_h, ok_h = self.arrays(hold_rows, seq_scaler, head_scaler)
        y_f = ((fit_rows["y"][ok_f] - y_scaler["mean"]) / y_scaler["std"]).to_numpy(dtype=np.float32)
        y_h = ((hold_rows["y"][ok_h] - y_scaler["mean"]) / y_scaler["std"]).to_numpy(dtype=np.float32)
        month = train.attrs.get("month_start")
        nets = [self.train_one(self.seed + k, xs_f, xh_f, y_f, xs_h, xh_h, y_h, month)
                for k in range(self.n_seeds)]
        fitted = {"nets": nets, "scalers": (seq_scaler, head_scaler), "y_scaler": y_scaler}
        mu_hold = self.mean_forecast(fitted, xs_h, xh_h)
        fitted["smear"] = smearing_factor(hold_rows["y"][ok_h].to_numpy() - mu_hold)
        return fitted

    def mean_forecast(self, fitted, xs, xh):
        """Seed-averaged forecast of y (back on the ln RV scale)."""
        with torch.no_grad():
            z = np.mean([net(torch.from_numpy(xs), torch.from_numpy(xh)).numpy() for net in fitted["nets"]],
                        axis=0)
        return fitted["y_scaler"]["mean"] + fitted["y_scaler"]["std"] * z

    def predict(self, fitted, rows):
        xs, xh, ok = self.arrays(rows, *fitted["scalers"])
        mu = np.full(len(rows), np.nan)
        if ok.any():
            mu[ok] = self.mean_forecast(fitted, xs, xh)
        return pd.DataFrame({"h": variance_from_log(mu, fitted["smear"]), "log": mu}, index=rows.index)
