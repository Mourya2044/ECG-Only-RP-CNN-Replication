"""Recurrence Plot (RP) construction from 1D ECG segments."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

from .config import EMBEDDING_DIM, EPSILON_RATIO, RP_IMAGE_SIZE, TIME_DELAY


def time_delay_embed(
    signal: np.ndarray,
    m: int = EMBEDDING_DIM,
    tau: int = TIME_DELAY,
) -> np.ndarray:
    """Reconstruct m-dimensional phase-space trajectory via Takens' time-delay embedding."""
    x = np.asarray(signal, dtype=np.float64)
    n = len(x) - (m - 1) * tau
    if n <= 0:
        raise ValueError(f"Signal length {len(x)} is too short for m={m}, tau={tau}.")
    return np.column_stack([x[k * tau : k * tau + n] for k in range(m)])


def compute_recurrence_matrix(
    signal: np.ndarray,
    m: int = EMBEDDING_DIM,
    tau: int = TIME_DELAY,
    eps_ratio: float = EPSILON_RATIO,
) -> np.ndarray:
    """Z-score normalize window, clip outliers, and compute binary recurrence matrix."""
    x = np.asarray(signal, dtype=np.float64)
    x = (x - x.mean()) / (x.std() + 1e-8)
    x = np.clip(x, -5.0, 5.0)
    trajectory = time_delay_embed(x, m=m, tau=tau)
    dist = cdist(trajectory, trajectory, metric="euclidean")
    max_diam = float(dist.max())
    if max_diam == 0.0:
        return np.ones(dist.shape, dtype=np.uint8)
    eps = eps_ratio * max_diam
    return (dist <= eps).astype(np.uint8)


def rp_to_image(rp: np.ndarray, size: int = RP_IMAGE_SIZE) -> Image.Image:
    """Convert binary RP (1=black, 0=white per paper Section 2.3) to 224x224 RGB image."""
    gray = ((1 - rp) * 255).astype(np.uint8)
    im = Image.fromarray(gray, mode="L")
    im = im.resize((size, size), Image.Resampling.BOX)
    return im.convert("RGB")


def save_rp_image(signal: np.ndarray, out_path: Path) -> None:
    """Generate and save a 224x224 RGB recurrence plot PNG for an ECG window."""
    rp = compute_recurrence_matrix(signal)
    im = rp_to_image(rp)
    im.save(out_path)
