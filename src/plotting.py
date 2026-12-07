"""Shared matplotlib style for report figures."""
import matplotlib.pyplot as plt

PALETTE = {
    "seasonal_naive": "#9e9e9e",
    "ets": "#8d6e63",
    "arima": "#6d4c41",
    "lightgbm": "#2e7d32",
    "chronos_bolt_tiny_zs": "#90caf9",
    "chronos_bolt_small_zs": "#42a5f5",
    "chronos_bolt_base_zs": "#1565c0",
    "chronos2_small_zs": "#ce93d8",
    "chronos2_zs": "#8e24aa",
    "chronos2_zs_cov": "#6a1b9a",
    "chronos_bolt_small_ft": "#00897b",
    "chronos2_ft": "#d84315",
    "chronos2_ft_cov": "#bf360c",
    "chronos2_ft_lora": "#ff8a65",
}


def style() -> None:
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })
