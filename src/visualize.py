"""Visualization utilities: sample ECG/RP pairs, paper comparison charts, and confusion matrices."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import (
    FIGURES_DIR,
    METRICS_DIR,
    PAPER_ECG_BENCHMARKS,
    RECORDS,
    ROOT_DIR,
    TARGET_FS,
    WINDOW_SEC,
    ensure_output_dirs,
)
from .preprocessing import (
    _load_ecg_and_resp,
    _overlaps_any_epoch,
    ensure_slpdb_downloaded,
    localize_apnea_offset,
    parse_st_annotations,
    preprocess_ecg,
)
from .recurrence_plot import compute_recurrence_matrix


def plot_sample_ecg_and_rp(horizon: int = 30, record_name: Optional[str] = None) -> Path:
    """Plot a paired before-OSA and during-OSA 8s ECG segment with their Recurrence Plots."""
    ensure_output_dirs()
    ensure_slpdb_downloaded()
    candidates = [record_name] if record_name else ["slp04", "slp02a", "slp16"] + RECORDS

    chosen = None
    for rec in candidates:
        try:
            ecg_raw, resp_filt, fs = _load_ecg_and_resp(rec)
            ecg = preprocess_ecg(ecg_raw, fs)
            osa_onsets, any_apnea = parse_st_annotations(rec, fs)
            duration = len(ecg) / TARGET_FS
            for onset in osa_onsets:
                best_off, pos_resp_std = localize_apnea_offset(resp_filt, fs, onset)
                pos_start = onset + best_off
                neg_start = pos_start - horizon
                if neg_start >= 0 and pos_start + WINDOW_SEC <= duration:
                    if not _overlaps_any_epoch(neg_start, neg_start + WINDOW_SEC, any_apnea):
                        if resp_filt is not None:
                            r0 = int(round(neg_start * fs))
                            r1 = r0 + int(round(WINDOW_SEC * fs))
                            if float(np.std(resp_filt[r0:r1])) <= pos_resp_std:
                                continue
                        chosen = (rec, ecg, neg_start, pos_start)
                        break
            if chosen is not None:
                break
        except FileNotFoundError:
            continue

    if chosen is None:
        raise RuntimeError(f"Could not find a clean paired OSA event for horizon={horizon}s.")

    rec, ecg, neg_start, pos_start = chosen
    win_n = WINDOW_SEC * TARGET_FS
    i_neg = int(round(neg_start * TARGET_FS))
    i_pos = int(round(pos_start * TARGET_FS))
    seg_before = ecg[i_neg : i_neg + win_n]
    seg_during = ecg[i_pos : i_pos + win_n]
    t = np.arange(win_n) / TARGET_FS

    rp_before = compute_recurrence_matrix(seg_before)
    rp_during = compute_recurrence_matrix(seg_during)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), dpi=150)

    axes[0, 0].plot(t, seg_before, color="#1f77b4", linewidth=0.9)
    axes[0, 0].set_title(f"{rec}: ECG {horizon}s Before OSA (t={neg_start:.0f}s)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude (mV)")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(t, seg_during, color="#d62728", linewidth=0.9)
    axes[0, 1].set_title(f"{rec}: ECG During OSA (t={pos_start:.0f}s)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude (mV)")
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].imshow(1 - rp_before, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes[1, 0].set_title(f"Recurrence Plot: Before OSA (m=4, tau=5, eps=10%)")
    axes[1, 0].set_xlabel("State i")
    axes[1, 0].set_ylabel("State j")

    axes[1, 1].imshow(1 - rp_during, cmap="gray", origin="lower", vmin=0, vmax=1)
    axes[1, 1].set_title(f"Recurrence Plot: During OSA (m=4, tau=5, eps=10%)")
    axes[1, 1].set_xlabel("State i")
    axes[1, 1].set_ylabel("State j")

    fig.suptitle(
        f"MIT-BIH Polysomnographic ECG & Recurrence Plot Example (Horizon = {horizon}s)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = FIGURES_DIR / f"sample_ecg_and_rp_h{horizon}.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Visualize] Saved {out_path.relative_to(ROOT_DIR)}")
    return out_path


def _load_summaries() -> List[Dict[str, object]]:
    summaries = []
    for path in sorted(METRICS_DIR.glob("summary_*.json")):
        summaries.append(json.loads(path.read_text(encoding="utf-8")))
    return summaries


def plot_results_summary() -> List[Path]:
    """Generate benchmark comparison and confusion matrix plots from saved summary JSONs."""
    ensure_output_dirs()
    summaries = _load_summaries()
    if not summaries:
        print("[Visualize] No summary_*.json files in output/metrics/; skipping result plots.")
        return []

    saved_paths: List[Path] = []
    metric_keys = ["accuracy", "sensitivity", "specificity", "precision", "paper_auc"]
    metric_labels = ["Accuracy", "Sensitivity", "Specificity", "Precision", "AUC (Paper)"]

    # 1. Model vs. Paper Benchmark Bar Chart
    n_runs = len(summaries)
    fig, axes = plt.subplots(1, n_runs, figsize=(6.2 * n_runs, 5.0), dpi=150, squeeze=False)
    for idx, s in enumerate(summaries):
        ax = axes[0, idx]
        model = s["model"]
        horizon = s["horizon_sec"]
        protocol = s["protocol"]
        ours = [s["mean"][k] * 100.0 for k in metric_keys]
        paper_ref = PAPER_ECG_BENCHMARKS.get(model, {}).get(protocol, {}).get(horizon, {})
        paper_vals = [paper_ref.get(k, float("nan")) * 100.0 for k in metric_keys]

        x = np.arange(len(metric_keys))
        w = 0.36
        b1 = ax.bar(x - w / 2, ours, w, label="Our Replication", color="#2a9d8f")
        b2 = ax.bar(x + w / 2, paper_vals, w, label="Paper (Taghizadegan et al.)", color="#264653")

        for bar in list(b1) + list(b2):
            val = bar.get_height()
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 1.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

        ax.set_ylim(0, 105)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, rotation=20, ha="right")
        ax.set_ylabel("Score (%)")
        ax.set_title(f"{model.upper()} | h={horizon}s | {protocol.upper()}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "ECG-Only RP-CNN Replication vs. Paper MIT-BIH Benchmarks",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    comp_path = FIGURES_DIR / "model_vs_paper_comparison.png"
    fig.savefig(comp_path)
    plt.close(fig)
    saved_paths.append(comp_path)
    print(f"[Visualize] Saved {comp_path.relative_to(ROOT_DIR)}")

    # 2. Confusion Matrices
    fig, axes = plt.subplots(1, n_runs, figsize=(4.8 * n_runs, 4.4), dpi=150, squeeze=False)
    for idx, s in enumerate(summaries):
        ax = axes[0, idx]
        cm = s["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)
        im = ax.imshow(mat, cmap="Blues")
        for r in range(2):
            for c in range(2):
                color = "white" if mat[r, c] > mat.max() * 0.5 else "black"
                ax.text(c, r, str(mat[r, c]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Before OSA (0)", "During OSA (1)"])
        ax.set_yticklabels(["Before OSA (0)", "During OSA (1)"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{s['model'].upper()} (h={s['horizon_sec']}s, {s['protocol']})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Test Confusion Matrices (ECG-Only RP-CNN)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    cm_path = FIGURES_DIR / "confusion_matrices.png"
    fig.savefig(cm_path)
    plt.close(fig)
    saved_paths.append(cm_path)
    print(f"[Visualize] Saved {cm_path.relative_to(ROOT_DIR)}")

    return saved_paths
