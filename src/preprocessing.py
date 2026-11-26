"""ECG loading, filtering, resampling, and event/pre-event segmentation."""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt
import wfdb

from .config import (
    EPOCH_SEC,
    INPUT_DIR,
    METADATA_DIR,
    RECORDS,
    ROOT_DIR,
    RP_IMAGES_DIR,
    TARGET_FS,
    WINDOW_SEC,
    ensure_output_dirs,
    subject_group,
)
from .recurrence_plot import save_rp_image

OSA_TAGS = {"OA", "X"}
ANY_APNEA_TAGS = {"OA", "X", "CA", "CAA", "H", "HA"}


def _normalize_aux(note: object) -> set[str]:
    if note is None:
        return set()
    cleaned = str(note).replace("\x00", " ").strip().upper()
    return {tok for tok in cleaned.split() if tok}


def load_ecg(record_name: str) -> Tuple[np.ndarray, float]:
    """Load raw single-channel ECG (channel 0) and its sampling rate."""
    base = INPUT_DIR / record_name
    rec = wfdb.rdrecord(str(base), channels=[0], physical=True)
    return np.asarray(rec.p_signal[:, 0], dtype=np.float64), float(rec.fs)


def _load_ecg_and_resp(record_name: str) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """Load raw ECG (channel 0) and bandpass-filtered respiration (for GT apnea localization)."""
    base = INPUT_DIR / record_name
    hdr = wfdb.rdheader(str(base))
    resp_indices = [i for i, name in enumerate(hdr.sig_name) if "resp" in name.lower()]
    if not resp_indices:
        ecg_raw, fs = load_ecg(record_name)
        return ecg_raw, None, fs

    rec = wfdb.rdrecord(str(base), channels=[0, resp_indices[0]], physical=True)
    fs = float(rec.fs)
    ecg_raw = np.asarray(rec.p_signal[:, 0], dtype=np.float64)
    resp_raw = np.nan_to_num(np.asarray(rec.p_signal[:, 1], dtype=np.float64))
    resp_sos = butter(2, [0.05, 1.0], btype="bandpass", fs=fs, output="sos")
    resp_filt = sosfiltfilt(resp_sos, resp_raw)
    return ecg_raw, resp_filt, fs


def preprocess_ecg(raw: np.ndarray, fs: float) -> np.ndarray:
    """Remove baseline wander and 50 Hz power-line noise, then resample to 128 Hz."""
    x = np.nan_to_num(np.asarray(raw, dtype=np.float64))

    # 4th-order Butterworth high-pass at 0.5 Hz to suppress baseline drift.
    hp_sos = butter(4, 0.5, btype="highpass", fs=fs, output="sos")
    x = sosfiltfilt(hp_sos, x)

    # Power-line noise suppression: 50 Hz notch + 49-51 Hz Butterworth band-stop.
    if fs / 2.0 > 51.0:
        b_notch, a_notch = iirnotch(w0=50.0, Q=25.0, fs=fs)
        x = filtfilt(b_notch, a_notch, x)
        bs_sos = butter(4, [49.0, 51.0], btype="bandstop", fs=fs, output="sos")
        x = sosfiltfilt(bs_sos, x)

    # Resample to 128 Hz so each 8 s window contains 1024 samples.
    if not math.isclose(fs, TARGET_FS):
        ratio = Fraction(TARGET_FS / fs).limit_denominator(1000)
        x = resample_poly(x, ratio.numerator, ratio.denominator)
    return x


def parse_st_annotations(record_name: str, fs: float) -> Tuple[List[float], List[float]]:
    """Return sorted onset times (sec) for OSA (OA/X) and any apnea/hypopnea epochs."""
    ann = wfdb.rdann(str(INPUT_DIR / record_name), "st")
    osa_onsets: List[float] = []
    any_apnea_onsets: List[float] = []
    for sample, aux in zip(ann.sample, ann.aux_note):
        tags = _normalize_aux(aux)
        t_sec = float(sample) / fs
        if tags & OSA_TAGS:
            osa_onsets.append(t_sec)
        if tags & ANY_APNEA_TAGS:
            any_apnea_onsets.append(t_sec)
    return sorted(osa_onsets), sorted(any_apnea_onsets)


def _overlaps_any_epoch(start_sec: float, end_sec: float, epoch_starts: List[float]) -> bool:
    return any(start_sec < ep + EPOCH_SEC and end_sec > ep for ep in epoch_starts)


def localize_apnea_offset(
    resp_filt: Optional[np.ndarray],
    fs: float,
    epoch_onset: float,
) -> Tuple[float, float]:
    """Find the 8s sub-window inside [epoch_onset, epoch_onset + 30] with minimal resp std."""
    if resp_filt is None:
        return 0.0, 0.0
    max_off = int(EPOCH_SEC - WINDOW_SEC)
    best_off = 0.0
    best_std = float("inf")
    win_n = int(round(WINDOW_SEC * fs))
    for off in range(0, max_off + 1):
        i0 = int(round((epoch_onset + off) * fs))
        i1 = i0 + win_n
        if i1 > len(resp_filt):
            break
        seg_std = float(np.std(resp_filt[i0:i1]))
        if seg_std < best_std:
            best_std = seg_std
            best_off = float(off)
    return best_off, best_std


def extract_paired_windows(
    record_name: str,
    horizon: int,
    windows_per_epoch: int = 1,
) -> List[Dict[str, object]]:
    """Generate paired before-OSA (0) and during-OSA (1) 8s ECG RP images for one record."""
    ecg_raw, resp_filt, fs = _load_ecg_and_resp(record_name)
    ecg = preprocess_ecg(ecg_raw, fs)
    duration = len(ecg) / TARGET_FS
    window_n = WINDOW_SEC * TARGET_FS

    osa_onsets, any_apnea_onsets = parse_st_annotations(record_name, fs)
    if not osa_onsets:
        print(f"  {record_name}: 0 OA/X epochs, skipped")
        return []

    rows: List[Dict[str, object]] = []
    created_events = 0
    sub_offsets = [i * WINDOW_SEC for i in range(windows_per_epoch)]

    for event_idx, onset in enumerate(osa_onsets):
        best_off, pos_resp_std = localize_apnea_offset(resp_filt, fs, onset)
        t_pos_base = onset + best_off
        t_neg_base = t_pos_base - horizon

        if t_neg_base < 0 or t_pos_base + WINDOW_SEC > duration:
            continue
        # Ensure the pre-event window does not overlap any annotated apnea/hypopnea epoch.
        if _overlaps_any_epoch(t_neg_base, t_neg_base + WINDOW_SEC, any_apnea_onsets):
            continue

        # Confirm active breathing during the pre-event window compared to the apnea window.
        if resp_filt is not None:
            r0 = int(round(t_neg_base * fs))
            r1 = r0 + int(round(WINDOW_SEC * fs))
            if r1 > len(resp_filt):
                continue
            neg_resp_std = float(np.std(resp_filt[r0:r1]))
            if neg_resp_std <= pos_resp_std:
                continue

        created_events += 1
        for sub_idx, extra_off in enumerate(sub_offsets):
            pos_start = t_pos_base + extra_off
            neg_start = t_neg_base + extra_off
            if pos_start + WINDOW_SEC > duration or neg_start < 0 or neg_start + WINDOW_SEC > duration:
                continue

            for label, start_sec in ((1, pos_start), (0, neg_start)):
                i0 = int(round(start_sec * TARGET_FS))
                i1 = i0 + window_n
                if i1 > len(ecg):
                    continue
                img_dir = RP_IMAGES_DIR / f"h{horizon}" / str(label)
                img_dir.mkdir(parents=True, exist_ok=True)
                img_path = img_dir / f"{record_name}_ev{event_idx:04d}_w{sub_idx}_y{label}.png"
                save_rp_image(ecg[i0:i1], img_path)

                rows.append({
                    "image": img_path.relative_to(ROOT_DIR).as_posix(),
                    "label": label,
                    "record": record_name,
                    "subject": subject_group(record_name),
                    "horizon_sec": horizon,
                    "event_index": event_idx,
                    "subwindow_index": sub_idx,
                    "window_start_sec": start_sec,
                })

    print(
        f"  {record_name:7s}: {len(osa_onsets):3d} OA/X epochs | "
        f"{created_events:3d} clean paired events | {len(rows):4d} RP images"
    )
    return rows


def ensure_slpdb_downloaded(records: List[str] = RECORDS) -> None:
    """Download any missing MIT-BIH slpdb records from PhysioNet into input/slpdb/."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [
        rec
        for rec in records
        if not all((INPUT_DIR / f"{rec}{ext}").exists() for ext in (".hea", ".dat", ".st"))
    ]
    if not missing:
        print(f"[Download] All {len(records)} slpdb records are present in {INPUT_DIR.relative_to(ROOT_DIR)}.")
        return
    print(f"[Download] Downloading {len(missing)} slpdb record(s) from PhysioNet to {INPUT_DIR} ...")
    wfdb.dl_database("slpdb", dl_dir=str(INPUT_DIR), records=missing)
    print("[Download] MIT-BIH slpdb download complete.")


def is_horizon_prepared(horizon: int) -> bool:
    """Return True if metadata CSV and every referenced RP image exist for this horizon."""
    meta_path = METADATA_DIR / f"metadata_h{horizon}.csv"
    if not meta_path.exists():
        return False
    df = pd.read_csv(meta_path)
    if df.empty or "image" not in df.columns:
        return False
    return all((ROOT_DIR / rel_path).exists() for rel_path in df["image"])


def prepare_horizon_dataset(horizon: int, windows_per_epoch: int = 1) -> Path:
    """Download raw slpdb if needed, then prepare ECG RP images and metadata CSV."""
    ensure_output_dirs()
    ensure_slpdb_downloaded()
    print(f"\n[Prepare] Horizon = {horizon}s before OSA | windows_per_epoch = {windows_per_epoch}")
    all_rows: List[Dict[str, object]] = []
    for rec in RECORDS:
        hea_path = INPUT_DIR / f"{rec}.hea"
        if not hea_path.exists():
            print(f"  {rec:7s}: missing in {INPUT_DIR}, skipped")
            continue
        all_rows.extend(extract_paired_windows(rec, horizon, windows_per_epoch=windows_per_epoch))

    if not all_rows:
        raise RuntimeError(f"No RP samples generated for horizon={horizon}s.")

    df = pd.DataFrame(all_rows)
    csv_path = METADATA_DIR / f"metadata_h{horizon}.csv"
    df.to_csv(csv_path, index=False)

    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    print(
        f"[Prepare] Saved {csv_path.relative_to(ROOT_DIR)} | "
        f"total={len(df)} (during_OSA=1: {n_pos}, before_OSA=0: {n_neg}) | "
        f"subjects={df['subject'].nunique()}"
    )
    return csv_path
