"""Command-line entry point.

    python -m docscan benchmark --n 300 --sweep-n 40 --out results
    python -m docscan scan photo.jpg --out scan.png --debug detected.png
    python -m docscan demo --seed 7 --out demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from .detect import METHODS, detect_ensemble


def cmd_benchmark(args) -> int:
    from . import plots
    from .benchmark import run_benchmark, save, summarize

    df = run_benchmark(n_base=args.n, sweep_n=args.sweep_n, seed=args.seed, jobs=args.jobs)
    summary = summarize(df)
    summary.update({"seed": args.seed, "sweep_scenes_per_level": args.sweep_n})
    save(df, summary, args.out)
    if not args.no_figures:
        fig_dir = args.out / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plots.plot_success_rates(summary, fig_dir / "success_rates.png")
        plots.plot_robustness(summary, args.sweep_n, fig_dir / "robustness.png")
        plots.plot_error_ecdf(df, fig_dir / "corner_error_ecdf.png")
        plots.plot_examples(df, fig_dir / "examples.png")
    print(f"{'method':<16}{'success':>9}{'95% CI':>17}{'median err':>12}{'ms/img':>8}")
    for m, s in summary["methods"].items():
        lo, hi = s["ci95"]
        med = f"{s['median_max_err_px']:.1f} px" if s["median_max_err_px"] is not None else "-"
        print(f"{s['label']:<16}{100 * s['success_rate']:>8.1f}%{f'[{100 * lo:.1f}, {100 * hi:.1f}]':>17}"
              f"{med:>12}{s['mean_time_ms']:>8.0f}")
    print(f"Saved metrics and figures to {args.out}/")
    return 0


def cmd_scan(args) -> int:
    from .rectify import rectify, to_scan

    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Could not read {args.image}", file=sys.stderr)
        return 1
    if args.method == "ensemble":
        quad, choice = detect_ensemble(image, return_choice=True)
    else:
        quad, choice = METHODS[args.method](image), args.method
    if quad is None:
        print("No page outline found.", file=sys.stderr)
        return 2
    warped = rectify(image, quad)
    cv2.imwrite(str(args.out), warped if args.color else to_scan(warped))
    if args.debug:
        overlay = image.copy()
        cv2.polylines(overlay, [quad.astype("int32")], True, (48, 114, 244), 3, cv2.LINE_AA)
        cv2.imwrite(str(args.debug), overlay)
    print(f"Page found with '{choice}' detector -> {args.out}")
    return 0


def cmd_demo(args) -> int:
    from .synth import make_scene

    args.out.mkdir(parents=True, exist_ok=True)
    scene = make_scene(args.seed)
    photo = args.out / "photo.jpg"
    cv2.imwrite(str(photo), scene.image)
    print(f"Synthetic photo written to {photo}")
    return cmd_scan(argparse.Namespace(image=photo, out=args.out / "scan.png", debug=args.out / "detected.png",
                                       method="ensemble", color=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docscan", description="Document corner detection, rectification and scanning")
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("benchmark", help="score all detectors on synthetic photos with known corners")
    b.add_argument("--n", type=int, default=300, help="random base scenes")
    b.add_argument("--sweep-n", type=int, default=40, help="scenes per tilt / noise level")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    b.add_argument("--out", type=Path, default=Path("results"))
    b.add_argument("--no-figures", action="store_true")
    b.set_defaults(func=cmd_benchmark)

    s = sub.add_parser("scan", help="scan a real photo of a page")
    s.add_argument("image", type=Path)
    s.add_argument("--out", type=Path, default=Path("scan.png"))
    s.add_argument("--debug", type=Path, help="also save the photo with the detected outline")
    s.add_argument("--method", choices=list(METHODS), default="ensemble")
    s.add_argument("--color", action="store_true", help="keep colour, skip binarisation")
    s.set_defaults(func=cmd_scan)

    d = sub.add_parser("demo", help="generate one synthetic photo and scan it")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--out", type=Path, default=Path("demo"))
    d.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
