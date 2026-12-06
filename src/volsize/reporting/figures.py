"""Report figures. Each function takes a small table that a pipeline step wrote, and saves one PNG (150 dpi).

Colours follow one fixed categorical order (blue, orange, aqua, yellow); text stays grey/black.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRID = "#e5e5e5"


def _tidy(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_rv_by_ny_hour(by_hour, path):
    """Mean realised volatility of the target hour by New York hour (the daily pattern), in % per hour."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(by_hour.index, by_hour["mean_rv"] * 100, color=BLUE, width=0.75, zorder=3)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("New York hour of the target hour (17:00 = daily break; 18:00 = never a target, see Phase 2 notes)")
    ax.set_ylabel("Mean hourly RV (%)")
    ax.set_title("Gold volatility by hour of the New York day, 2019-2023", loc="left", fontsize=12)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rv_news_vs_ordinary(by_kind, path):
    """Mean realised volatility of the target hour: ordinary hours vs hours with a scheduled release."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    bars = ax.bar(by_kind.index, by_kind["mean_rv"] * 100, color=colors, width=0.6, zorder=3)
    for bar, (_, row) in zip(bars, by_kind.iterrows()):
        ax.annotate(f"{row['mean_rv_vs_ordinary']:.1f}x\n(n={int(row['rows'])})",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color="#333333")
    ax.set_ylabel("Mean hourly RV (%)")
    ax.set_ylim(0, by_kind["mean_rv"].max() * 100 * 1.3)
    ax.set_title("Volatility in release hours vs ordinary hours, 2019-2023", loc="left", fontsize=12)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reopen_rv(table, path):
    """Mean RV of the Mon-Thu 18:00 NY reopen hour and the Sunday 18:00 NY open vs ordinary hours."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = ax.bar(table.index, table["mean_rv"] * 100, color=[BLUE, ORANGE, AQUA], width=0.6, zorder=3)
    for bar, (_, row) in zip(bars, table.iterrows()):
        ax.annotate(f"{row['mean_rv_vs_ordinary']:.1f}x\n(n={int(row['hours'])})",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color="#333333")
    ax.set_ylabel("Mean hourly RV (%)")
    ax.set_ylim(0, table["mean_rv"].max() * 100 * 1.3)
    ax.set_title("Reopen hours vs ordinary hours (not forecast), 2019-2023", loc="left", fontsize=12)
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lgbm_importance(importance, path):
    """Share of total gain per feature for the chosen LightGBM configuration (mean over its monthly models)."""
    imp = importance.sort_values("gain_share")
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(imp["feature"], imp["gain_share"] * 100, color=BLUE, height=0.7, zorder=3)
    ax.set_xlabel("Share of total gain (%)")
    ax.set_title("LightGBM feature importance (gain), 2022-2023", loc="left", fontsize=12)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lstm_learning_curves(curves, hidden, path, months=4):
    """Training and early-stopping-holdout loss (MSE on standardised y) by epoch, for a few walk-forward months
    spread over 2022-2023; one thin line per seed."""
    all_months = sorted(curves["month_start"].unique())
    pick = [all_months[i] for i in sorted({round(k * (len(all_months) - 1) / (months - 1)) for k in range(months)})]
    fig, axes = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3.4), sharey=True)
    for ax, month in zip(axes, pick):
        sub = curves[curves["month_start"] == month]
        for k, (_, s) in enumerate(sub.groupby("seed")):
            ax.plot(s["epoch"], s["train_loss"], color=BLUE, linewidth=1.5, label="training" if k == 0 else None)
            ax.plot(s["epoch"], s["holdout_loss"], color=ORANGE, linewidth=1.5,
                    label="holdout (last 20%)" if k == 0 else None)
        ax.set_title(f"refit {str(month)[:7]}", fontsize=10)
        ax.set_xlabel("epoch")
        _tidy(ax)
    axes[0].set_ylabel("MSE (standardised ln RV)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"LSTM learning curves (hidden size {hidden}, 3 seeds per panel)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
