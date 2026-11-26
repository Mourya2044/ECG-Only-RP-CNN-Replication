"""CLI entry point for the ECG-only RP-CNN OSA prediction replication."""
from __future__ import annotations

import argparse
from typing import List

from src.config import BATCH_SIZE, DEFAULT_EPOCHS, HORIZONS, LR
from src.preprocessing import ensure_slpdb_downloaded, prepare_horizon_dataset
from src.trainer import run_experiment
from src.visualize import plot_results_summary, plot_sample_ecg_and_rp


def _print_comparison_table(summaries: List[dict]) -> None:
    if not summaries:
        return
    print("\n" + "=" * 88)
    print("FINAL COMPARISON: REPLICATED ECG RP-CNN vs. PAPER (MIT-BIH POLYSOMNOGRAPHIC DB)")
    print("=" * 88)
    header = (
        f"{'Model':10s} {'H(s)':>4s} {'Proto':>6s} | "
        f"{'Acc':>7s} {'Sens':>7s} {'Spec':>7s} {'Prec':>7s} {'P-AUC':>7s} {'ROC-AUC':>7s} | "
        f"{'Paper Acc':>9s}"
    )
    print(header)
    print("-" * 88)
    for s in summaries:
        m = s["mean"]
        ref = s.get("paper_benchmark", {})
        ref_acc = f"{ref['accuracy']*100:6.2f}%" if "accuracy" in ref else "   N/A "
        print(
            f"{s['model']:10s} {s['horizon_sec']:4d} {s['protocol']:>6s} | "
            f"{m['accuracy']*100:6.2f}% {m['sensitivity']*100:6.2f}% {m['specificity']*100:6.2f}% "
            f"{m['precision']*100:6.2f}% {m['paper_auc']:7.4f} {m['roc_auc']:7.4f} | "
            f"{ref_acc:>9s}"
        )
    print("=" * 88)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ECG-only RP-CNN replication of Taghizadegan et al. (2021) on MIT-BIH slpdb."
    )
    parser.add_argument("--download", action="store_true", help="Download MIT-BIH slpdb from PhysioNet if missing.")
    parser.add_argument("--prepare", action="store_true", help="Preprocess ECG and generate RP images.")
    parser.add_argument("--train", action="store_true", help="Train and evaluate CNN models.")
    parser.add_argument("--visualize", action="store_true", help="Generate sample and result figures.")

    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=30, help="Prediction lead time (s).")
    parser.add_argument("--all-horizons", action="store_true", help="Run across 30, 60, 90, and 120s.")
    parser.add_argument("--windows-per-epoch", type=int, default=1, help="8s windows extracted per event.")

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["shufflenet", "resnet18"],
        default=["shufflenet", "resnet18"],
        help="Pretrained CNN backbones to fine-tune.",
    )
    parser.add_argument(
        "--protocol",
        choices=["tt", "10fold", "loso", "all"],
        default="tt",
        help="Validation protocol: tt (80:20), 10fold, loso, or all.",
    )
    parser.add_argument("--folds", type=int, default=10, help="Number of folds for 10-fold CV.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs per split.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=LR, help="Adam learning rate.")

    args = parser.parse_args()
    if not (args.download or args.prepare or args.train or args.visualize):
        parser.print_help()
        return

    horizons = HORIZONS if args.all_horizons else [args.horizon]

    if args.download:
        ensure_slpdb_downloaded()

    if args.prepare:
        for h in horizons:
            prepare_horizon_dataset(h, windows_per_epoch=args.windows_per_epoch)

    summaries = []
    if args.train:
        protocols = ["tt", "10fold", "loso"] if args.protocol == "all" else [args.protocol]
        for h in horizons:
            for model_name in args.models:
                for proto in protocols:
                    s = run_experiment(
                        horizon=h,
                        model_name=model_name,
                        protocol=proto,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        folds=args.folds,
                    )
                    summaries.append(s)
        _print_comparison_table(summaries)

    if args.visualize:
        for h in horizons:
            plot_sample_ecg_and_rp(horizon=h)
        plot_results_summary()


if __name__ == "__main__":
    main()
