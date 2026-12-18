"""README figures. Each method keeps the same colour in every chart."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .benchmark import METHOD_ORDER  # noqa: E402
from .detect import DETECTORS, METHOD_LABELS, choose_best  # noqa: E402
from .metrics import SUCCESS_PX, corner_errors  # noqa: E402
from .rectify import rectify, to_scan  # noqa: E402
from .synth import make_scene  # noqa: E402

COLORS = {"ensemble": "#257de0", "contour": "#f47230", "segment": "#00b894", "hough": "#f2a600"}
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": REF, "axes.labelcolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": TEXT, "axes.titlelocation": "left", "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_success_rates(summary: dict, path: Path) -> None:
    methods = sorted(METHOD_ORDER, key=lambda m: summary["methods"][m]["success_rate"])
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for y, m in enumerate(methods):
        s = summary["methods"][m]
        rate, (lo, hi) = 100 * s["success_rate"], [100 * v for v in s["ci95"]]
        ax.plot([lo, hi], [y, y], color=COLORS[m], linewidth=2.5, solid_capstyle="round")
        ax.plot(rate, y, "o", color=COLORS[m], markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{rate:.1f}%", (rate, y), xytext=(0, 9), textcoords="offset points", ha="center",
                    va="bottom", color=TEXT, fontsize=9)
    oracle = 100 * summary["oracle_any_detector"]["success_rate"]
    ax.axvline(oracle, color=REF, linestyle="--", linewidth=1)
    ax.annotate(f"oracle: any detector right ({oracle:.1f}%)", (oracle, -0.62),
                xytext=(-6, 0), textcoords="offset points", ha="right", va="center", color=TEXT_2, fontsize=8.5)
    ax.set_yticks(range(len(methods)), [METHOD_LABELS[m] for m in methods], color=TEXT)
    ax.grid(axis="y", visible=False)
    lo_all = min(100 * summary["methods"][m]["ci95"][0] for m in methods)
    ax.set_xlim(max(0, lo_all - 8), 104)
    ax.set_ylim(-0.9, len(methods) - 0.35)
    ax.set_xlabel(f"Success rate, % (all 4 corners within {SUCCESS_PX:.0f} px; 95% Wilson CI)")
    ax.set_title(f"Corner detection on {summary['n_base_scenes']} synthetic photos")
    _save(fig, path)


def plot_robustness(summary: dict, sweep_n: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    panels = (("tilt_sweep", "Camera tilt (degrees)"), ("noise_sweep", "Sensor noise σ (grey levels)"))
    for ax, (key, xlabel) in zip(axes, panels):
        for m in METHOD_ORDER:
            levels = summary[key][m]
            xs = [int(k) for k in levels]
            ys = [100 * levels[k]["success_rate"] for k in levels]
            lw = 2.5 if m == "ensemble" else 1.8
            ax.plot(xs, ys, "-o", color=COLORS[m], linewidth=lw, markersize=5.5,
                    markeredgecolor="white", markeredgewidth=1, label=METHOD_LABELS[m])
        ax.set_xlabel(xlabel)
        ax.set_xticks(xs)
        ax.set_ylim(0, 103)
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_title("Robustness to viewing angle")
    axes[1].set_title("Robustness to sensor noise")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=9.5,
               labelcolor=TEXT)
    fig.text(0.99, 0.01, f"{sweep_n} scenes per level; other nuisances drawn at random",
             ha="right", va="bottom", color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_error_ecdf(df: pd.DataFrame, path: Path) -> None:
    base = df[df.subset == "base"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in METHOD_ORDER:
        err = np.sort(base.loc[base.method == m, "max_err_px"].to_numpy())
        n = len(err)
        finite = err[np.isfinite(err)]
        y = 100 * np.arange(1, len(finite) + 1) / n  # misses never enter, so the curve tops out below 100
        lw = 2.5 if m == "ensemble" else 1.8
        ax.step(np.clip(finite, 0.3, None), y, where="post", color=COLORS[m], linewidth=lw, label=METHOD_LABELS[m])
    ax.axvline(SUCCESS_PX, color=REF, linestyle="--", linewidth=1)
    ax.annotate(f"success threshold ({SUCCESS_PX:.0f} px)", (SUCCESS_PX, 4), xytext=(6, 0),
                textcoords="offset points", color=TEXT_2, fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 1000)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Worst-corner error (px, log scale)")
    ax.set_ylabel("Photos with error ≤ x (%)")
    ax.set_title("Cumulative distribution of corner error")
    ax.legend(loc="upper left", fontsize=9, labelcolor=TEXT)
    _save(fig, path)


def _draw_quad(img: np.ndarray, quad: np.ndarray, color: tuple, thickness: int) -> None:
    cv2.polylines(img, [np.rint(quad).astype(np.int32)], True, color, thickness, cv2.LINE_AA)


def plot_examples(df: pd.DataFrame, path: Path) -> None:
    """Three successes of increasing difficulty and the worst ensemble failure."""
    e = df[(df.subset == "base") & (df.method == "ensemble")]
    picks = []
    easy = e[e.success & ~e.shadow & ~e.occluder & (e.tilt_deg.abs() < 15)]
    hard = e[e.success & e.shadow & e.occluder]
    steep = e[e.success & (e.tilt_deg.abs() > 32)]
    for subset, title in ((easy, "Easy: mild tilt, no shadow"), (hard, "Shadow + pen across the edge"),
                          (steep, "Steep camera tilt")):
        if len(subset):
            picks.append((int(subset.iloc[0].seed), title))
    if (~e.success).any():
        worst = e[~e.success].sort_values("max_err_px").iloc[-1]
        picks.append((int(worst.seed), "Failure case"))

    fig, axes = plt.subplots(len(picks), 3, figsize=(10.5, 2.9 * len(picks)),
                             gridspec_kw={"width_ratios": [1.6, 0.85, 0.85]})
    axes = np.atleast_2d(axes)
    for row, (seed, title) in enumerate(picks):
        scene = make_scene(seed)
        cands = {k: fn(scene.image) for k, fn in DETECTORS.items()}
        quad, choice = choose_best(scene.image, cands)
        overlay = scene.image.copy()
        _draw_quad(overlay, scene.corners, (255, 255, 255), 5)
        _draw_quad(overlay, scene.corners, (25, 25, 25), 2)
        if quad is not None:
            _draw_quad(overlay, quad, (48, 114, 244), 3)  # BGR of #f47230
        err = corner_errors(quad, scene.corners).max()
        axes[row, 0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        err_txt = "no detection" if not np.isfinite(err) else f"worst-corner error {err:.1f} px"
        axes[row, 0].set_title(f"{title}\npicked: {METHOD_LABELS.get(choice, '-')} · {err_txt}",
                               fontsize=9.5, loc="left", fontweight="normal", color=TEXT)
        if quad is not None:
            warped = rectify(scene.image, quad)
            axes[row, 1].imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
            axes[row, 2].imshow(to_scan(warped), cmap="gray", vmin=0, vmax=255)
        axes[row, 1].set_title("Rectified", fontsize=9.5, loc="left", fontweight="normal", color=TEXT)
        axes[row, 2].set_title("Scan output", fontsize=9.5, loc="left", fontweight="normal", color=TEXT)
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle("Ground truth: black/white outline  ·  detection: orange outline", x=0.01, ha="left",
                 fontsize=10, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
