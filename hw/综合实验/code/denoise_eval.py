#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Denoising evaluation for (T,H,W) numpy arrays, e.g. (73,1317,1728).

Case A (with GT): PSNR + SSIM (per-frame, then average)
Case B (no GT):   (1) Background noise suppression + SNR gain
                  (2) Temporal consistency metrics (background vs signal)
"""

from __future__ import annotations
import argparse
import math
from typing import Tuple, Dict, Any, Optional
import os

import numpy as np
import imageio  # 用于加载 .tif 文件


# -----------------------------
# Utilities
# -----------------------------
def load_npy(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[-1].lower()
    if ext == '.npy':
        x = np.load(path, allow_pickle=True)  # 加载 .npy 文件
        if x.ndim != 3:
            raise ValueError(f"Expect a 3D array (T,H,W), got shape={x.shape}")
        return x.astype(np.float32)
    elif ext == '.tif':
        x = imageio.imread(path)  # 加载 .tif 文件
        if x.ndim != 3:
            raise ValueError(f"Expect a 3D array (T,H,W), got shape={x.shape}")
        return x.astype(np.float32)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def _safe_data_range(ref: np.ndarray, data_range: Optional[float]) -> float:
    if data_range is not None:
        if data_range <= 0:
            raise ValueError("data_range must be > 0")
        return float(data_range)
    mn, mx = float(ref.min()), float(ref.max())
    dr = mx - mn
    if dr <= 0:
        # degenerate case
        dr = 1.0
    return dr


# -----------------------------
# Case A: With GT (PSNR + SSIM)
# -----------------------------
def psnr(gt: np.ndarray, pred: np.ndarray, data_range: Optional[float] = None) -> float:
    """PSNR over the whole volume."""
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt={gt.shape}, pred={pred.shape}")
    dr = _safe_data_range(gt, data_range)
    mse = float(np.mean((gt - pred) ** 2))
    if mse <= 0:
        return float("inf")
    return 20.0 * math.log10(dr) - 10.0 * math.log10(mse)


def _ssim_2d(img1: np.ndarray, img2: np.ndarray, data_range: float) -> float:
    """
    SSIM for 2D images.
    Uses skimage if available; otherwise falls back to a simple global SSIM (less accurate than windowed SSIM).
    """
    try:
        from skimage.metrics import structural_similarity as ssim_fn  # type: ignore
        val = ssim_fn(img1, img2, data_range=data_range)
        return float(val)
    except Exception:
        # Fallback: global SSIM (no local window). Not as reliable as skimage's windowed SSIM.
        K1, K2 = 0.01, 0.03
        C1 = (K1 * data_range) ** 2
        C2 = (K2 * data_range) ** 2

        x = img1.astype(np.float64)
        y = img2.astype(np.float64)
        mu_x = x.mean()
        mu_y = y.mean()
        sigma_x2 = x.var()
        sigma_y2 = y.var()
        sigma_xy = ((x - mu_x) * (y - mu_y)).mean()

        num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        den = (mu_x**2 + mu_y**2 + C1) * (sigma_x2 + sigma_y2 + C2)
        return float(num / den)


def ssim_mean(gt: np.ndarray, pred: np.ndarray, data_range: Optional[float] = None) -> float:
    """Mean SSIM over frames (compute SSIM on each 2D frame, then average)."""
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: gt={gt.shape}, pred={pred.shape}")
    dr = _safe_data_range(gt, data_range)
    T = gt.shape[0]
    vals = []
    for t in range(T):
        vals.append(_ssim_2d(gt[t], pred[t], data_range=dr))
    return float(np.mean(vals))


def eval_with_gt(gt: np.ndarray, pred: np.ndarray, data_range: Optional[float] = None) -> Dict[str, Any]:
    """
    Recommended "best" pair with GT: PSNR + SSIM (mean over frames).
    """
    return {
        "PSNR": psnr(gt, pred, data_range=data_range),
        "SSIM_mean": ssim_mean(gt, pred, data_range=data_range),
        "shape": gt.shape,
    }


# -----------------------------
# Case B: No GT (recommended metrics)
# -----------------------------
def _roi_slice(y0: int, y1: int, x0: int, x1: int) -> Tuple[slice, slice]:
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise ValueError(f"Invalid ROI: (y0,y1,x0,x1)=({y0},{y1},{x0},{x1})")
    return slice(y0, y1), slice(x0, x1)


def _temporal_std_mean(vol: np.ndarray) -> float:
    """
    Mean temporal std across pixels:
    vol: (T, h, w)
    """
    # std over time for each pixel -> (h,w), then mean
    return float(np.std(vol, axis=0).mean())


def _frame_diff_energy(vol: np.ndarray) -> float:
    """
    Mean frame difference energy:
    E = mean_t mean_{pixels} (I[t+1]-I[t])^2
    """
    diff = np.diff(vol, axis=0)  # (T-1,h,w)
    return float(np.mean(diff * diff))


def eval_no_gt(
    noisy: np.ndarray,
    denoised: np.ndarray,
    roi_bg: Tuple[int, int, int, int],
    roi_sig: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    """
    Recommended "best" pair without GT:

    (1) Noise suppression + SNR gain (using background ROI noise std, and signal ROI mean)
        - sigma_bg_before/after, suppression_ratio
        - SNR_before/after (mu_signal / sigma_bg)

    (2) Temporal consistency (background vs signal)
        - temporal_std_mean (bg and sig) before/after
        - frame_diff_energy (bg and sig) before/after

    These together tell you:
      - whether noise got reduced
      - whether you over-smoothed true dynamics (signal ROI should NOT collapse too much)
    """
    if noisy.shape != denoised.shape:
        raise ValueError(f"Shape mismatch: noisy={noisy.shape}, denoised={denoised.shape}")
    if noisy.ndim != 3:
        raise ValueError(f"Expect 3D (T,H,W), got {noisy.shape}")

    yb0, yb1, xb0, xb1 = roi_bg
    ys0, ys1, xs0, xs1 = roi_sig
    s_bg = _roi_slice(yb0, yb1, xb0, xb1)
    s_sig = _roi_slice(ys0, ys1, xs0, xs1)

    noisy_bg = noisy[:, s_bg[0], s_bg[1]]
    den_bg = denoised[:, s_bg[0], s_bg[1]]
    noisy_sig = noisy[:, s_sig[0], s_sig[1]]
    den_sig = denoised[:, s_sig[0], s_sig[1]]

    # (1) Noise suppression + SNR gain
    sigma_bg_before = float(noisy_bg.std())
    sigma_bg_after = float(den_bg.std())
    suppression = float(sigma_bg_before / (sigma_bg_after + 1e-12))

    mu_sig_before = float(noisy_sig.mean())
    mu_sig_after = float(den_sig.mean())
    snr_before = float(mu_sig_before / (sigma_bg_before + 1e-12))
    snr_after = float(mu_sig_after / (sigma_bg_after + 1e-12))

    # (2) Temporal consistency
    tstd_bg_before = _temporal_std_mean(noisy_bg)
    tstd_bg_after = _temporal_std_mean(den_bg)
    tstd_sig_before = _temporal_std_mean(noisy_sig)
    tstd_sig_after = _temporal_std_mean(den_sig)

    fde_bg_before = _frame_diff_energy(noisy_bg)
    fde_bg_after = _frame_diff_energy(den_bg)
    fde_sig_before = _frame_diff_energy(noisy_sig)
    fde_sig_after = _frame_diff_energy(den_sig)

    return {
        "shape": noisy.shape,
        "ROI_bg(y0,y1,x0,x1)": roi_bg,
        "ROI_sig(y0,y1,x0,x1)": roi_sig,

        # (1)
        "sigma_bg_before": sigma_bg_before,
        "sigma_bg_after": sigma_bg_after,
        "noise_suppression_ratio": suppression,
        "mu_sig_before": mu_sig_before,
        "mu_sig_after": mu_sig_after,
        "SNR_before(mu_sig/sigma_bg)": snr_before,
        "SNR_after(mu_sig/sigma_bg)": snr_after,
        "SNR_gain": float(snr_after / (snr_before + 1e-12)),

        # (2)
        "temporal_std_mean_bg_before": tstd_bg_before,
        "temporal_std_mean_bg_after": tstd_bg_after,
        "temporal_std_mean_sig_before": tstd_sig_before,
        "temporal_std_mean_sig_after": tstd_sig_after,

        "frame_diff_energy_bg_before": fde_bg_before,
        "frame_diff_energy_bg_after": fde_bg_after,
        "frame_diff_energy_sig_before": fde_sig_before,
        "frame_diff_energy_sig_after": fde_sig_after,
    }


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noisy", type=str, required=True, help="Path to noisy npy (T,H,W)")
    ap.add_argument("--denoised", type=str, required=True, help="Path to denoised npy (T,H,W)")
    ap.add_argument("--gt", type=str, default=None, help="Path to GT npy (T,H,W). If provided -> run GT metrics.")
    ap.add_argument("--data_range", type=float, default=None, help="Optional fixed data_range for PSNR/SSIM")
    ap.add_argument("--roi_bg", type=int, nargs=4, default=None, metavar=("y0","y1","x0","x1"),
                    help="Background ROI for no-GT metrics")
    ap.add_argument("--roi_sig", type=int, nargs=4, default=None, metavar=("y0","y1","x0","x1"),
                    help="Signal ROI for no-GT metrics")
    args = ap.parse_args()

    noisy = load_npy(args.noisy)
    denoised = load_npy(args.denoised)

    print(f"[Info] noisy shape: {noisy.shape}, denoised shape: {denoised.shape}")

    # Case A: With GT
    if args.gt is not None:
        gt = load_npy(args.gt)
        res_gt = eval_with_gt(gt, denoised, data_range=args.data_range)
        print("\n=== With GT (recommended): PSNR + SSIM ===")
        for k, v in res_gt.items():
            print(f"{k}: {v}")

    # Case B: No GT
    if args.roi_bg is not None and args.roi_sig is not None:
        roi_bg = tuple(args.roi_bg)
        roi_sig = tuple(args.roi_sig)
        res_ng = eval_no_gt(noisy, denoised, roi_bg=roi_bg, roi_sig=roi_sig)
        print("\n=== No GT (recommended): Noise suppression/SNR + Temporal consistency ===")
        for k, v in res_ng.items():
            print(f"{k}: {v}")
    else:
        if args.gt is None:
            print("\n[Note] For no-GT metrics, please provide --roi_bg y0 y1 x0 x1 and --roi_sig y0 y1 x0 x1")


if __name__ == "__main__":
    main()
    
    """
     python .\code\eval.py --noisy "D:\大学课程\大三\交叉——智能计算成像\lab5\BrainHighSNR_6_6.npy" --denoised "D:\大学课程\大三\交叉——智能计算成像\lab5\BrainHighSNR_4_4.npy_E_05_Iter_37050.tif" --roi_bg 537 737 817 1017 --roi_sig 180 380 1215 1415
    
    """