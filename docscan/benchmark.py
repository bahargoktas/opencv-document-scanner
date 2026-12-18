"""Benchmark: base set + tilt sweep + noise sweep, every detector scored against ground truth."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .detect import DETECTORS, METHOD_LABELS, choose_best
from .metrics import (
    SUCCESS_PX,
    bootstrap_median_ci,
    corner_errors,
    page_fidelity,
    wilson_interval,
)
from .synth import make_scene

TILT_LEVELS = [0, 10, 20, 30, 40, 50, 60]
NOISE_LEVELS = [0, 10, 20, 30, 40, 50]
METHOD_ORDER = ["ensemble", "contour", "segment", "hough"]


def evaluate_scene(job: tuple) -> list[dict]:
    """Run every detector on one scene. Picklable, so it can run in a worker process."""
    subset, level, seed, fixed, with_fidelity = job
    scene = make_scene(seed, **fixed)
    quads, times = {}, {}
    for name, fn in DETECTORS.items():
        t0 = time.perf_counter()
        quads[name] = fn(scene.image)
        times[name] = 1000 * (time.perf_counter() - t0)
    t0 = time.perf_counter()
    quads["ensemble"], choice = choose_best(scene.image, {k: quads[k] for k in DETECTORS})
    times["ensemble"] = sum(times[k] for k in DETECTORS) + 1000 * (time.perf_counter() - t0)

    base = {"subset": subset, "level": level, "seed": seed,
            **{k: v for k, v in scene.params.items()}}
    gt_fid = page_fidelity(scene.image, scene.corners, scene.corners, scene.page) if with_fidelity else np.nan
    rows = []
    for name in METHOD_ORDER:
        err = corner_errors(quads[name], scene.corners)
        fid = np.nan
        if with_fidelity and quads[name] is not None:
            fid = page_fidelity(scene.image, quads[name], scene.corners, scene.page)
        rows.append({**base, "method": name, "detected": quads[name] is not None,
                     "max_err_px": float(err.max()), "mean_err_px": float(err.mean()),
                     "success": bool(err.max() <= SUCCESS_PX), "time_ms": times[name],
                     "ssim": fid, "ssim_gt_corners": gt_fid,
                     "ensemble_choice": choice if name == "ensemble" else None})
    return rows


def build_jobs(n_base: int, sweep_n: int, seed: int) -> list[tuple]:
    jobs = [("base", None, seed + i, {}, True) for i in range(n_base)]
    s = seed + 100_000
    for tilt in TILT_LEVELS:
        jobs += [("tilt", tilt, s + i, {"tilt_deg": float(tilt)}, False) for i in range(sweep_n)]
        s += sweep_n
    for sigma in NOISE_LEVELS:
        jobs += [("noise", sigma, s + i, {"noise_sigma": float(sigma)}, False) for i in range(sweep_n)]
        s += sweep_n
    return jobs


def run_benchmark(n_base: int = 300, sweep_n: int = 40, seed: int = 42, jobs: int | None = None) -> pd.DataFrame:
    work = build_jobs(n_base, sweep_n, seed)
    workers = jobs or os.cpu_count() or 1
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            chunks = list(pool.map(evaluate_scene, work, chunksize=8))
    else:
        chunks = [evaluate_scene(j) for j in work]
    return pd.DataFrame([row for chunk in chunks for row in chunk])


def _rate(df: pd.DataFrame) -> dict:
    k, n = int(df["success"].sum()), len(df)
    lo, hi = wilson_interval(k, n)
    return {"n": n, "success_rate": k / n if n else float("nan"), "ci95": [lo, hi]}


def summarize(df: pd.DataFrame) -> dict:
    base = df[df.subset == "base"]
    summary: dict = {"success_threshold_px": SUCCESS_PX, "n_base_scenes": int(base.seed.nunique()),
                     "methods": {}, "conditions": {}, "tilt_sweep": {}, "noise_sweep": {}}
    for m in METHOD_ORDER:
        d = base[base.method == m]
        finite = d.loc[np.isfinite(d.max_err_px), "max_err_px"].to_numpy()
        ok = d[d.success]
        summary["methods"][m] = {
            "label": METHOD_LABELS[m],
            **_rate(d),
            "miss_rate": float((~d.detected).mean()),
            "median_max_err_px": float(np.median(finite)) if len(finite) else None,
            "median_max_err_ci95": list(bootstrap_median_ci(finite)) if len(finite) > 1 else None,
            "median_ssim_on_success": float(ok.ssim.median()) if len(ok) else None,
            # same photos rectified with the TRUE corners: the ceiling set by blur, noise and JPEG
            "median_ssim_true_corners_same_photos": float(ok.ssim_gt_corners.median()) if len(ok) else None,
            "mean_time_ms": float(d.time_ms.mean()),
        }
    # upper bound for the selector: at least one of the three detectors was right
    single = base[base.method.isin(list(DETECTORS))].groupby("seed").success.any()
    lo, hi = wilson_interval(int(single.sum()), len(single))
    summary["oracle_any_detector"] = {"success_rate": float(single.mean()), "ci95": [lo, hi]}
    choices = base[base.method == "ensemble"].ensemble_choice.value_counts(normalize=True)
    summary["ensemble_choice_share"] = {k: float(v) for k, v in choices.items()}
    for cond in ("shadow", "occluder", "distractor"):
        summary["conditions"][cond] = {
            m: {str(flag): _rate(base[(base.method == m) & (base[cond] == flag)]) for flag in (False, True)}
            for m in METHOD_ORDER}
    for subset, key in (("tilt", "tilt_sweep"), ("noise", "noise_sweep")):
        d = df[df.subset == subset]
        summary[key] = {m: {str(int(lv)): _rate(d[(d.method == m) & (d.level == lv)])
                            for lv in sorted(d.level.unique())} for m in METHOD_ORDER}
    return summary


def save(df: pd.DataFrame, summary: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out / "records.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
