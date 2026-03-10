# ============================================================
# dao_compare_full.py
# Multi-method light-field alignment + metrics + visualization
# Methods:
#   0) none
#   1) DAO global
#   2) DAO global + uv smooth
#   3) DAO global + uv linear fit (plane in u,v)
#   4) DAO multiscale + uv smooth + (optional) spatial smoothing on corrected stack
# Metrics:
#   - EPI line residual (centroid-based)
#   - Reprojection MSE (normalized [0,1])
# Outputs:
#   - corrected stacks (tiff)
#   - shiftmaps saved as .npz
#   - heatmaps & curves for shift
# ============================================================

import numpy as np
import cv2
from pathlib import Path
from typing import Tuple
import matplotlib.pyplot as plt

from skimage.registration import phase_cross_correlation
from scipy.ndimage import gaussian_filter


# ============================
# I/O
# ============================

def load_stack_tiff(path: str, U: int, V: int) -> np.ndarray:
    import tifffile as tiff
    arr = tiff.imread(path).astype(np.float32)
    if arr.ndim == 3:
        T, H, W = arr.shape
        if T != U * V:
            raise ValueError(f"Frame count {T} != U*V={U*V}")
        return arr.reshape(U, V, H, W)
    if arr.ndim == 4 and arr.shape[:2] == (U, V):
        return arr
    raise ValueError(f"Unexpected TIFF shape: {arr.shape}")


def save_stack_tiff(stack_uvhw: np.ndarray, path: str) -> None:
    import tifffile as tiff
    U, V, H, W = stack_uvhw.shape
    tiff.imwrite(str(path), stack_uvhw.reshape(U * V, H, W))


def normalize_stack(stack: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize entire stack to [0,1] for stable metrics."""
    s = stack.astype(np.float32)
    s_min, s_max = float(s.min()), float(s.max())
    if s_max - s_min < eps:
        return np.zeros_like(s)
    return (s - s_min) / (s_max - s_min + eps)


# ============================
# DAO: block phase correlation -> global shift per view
# ============================

def estimate_global_shift(
    stack_uvhw: np.ndarray,
    ref_uv: Tuple[int, int] | None = None,
    block_size: int = 64,
    upsample: int = 30,
    robust: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate global (per-view) shift_x(u,v), shift_y(u,v) using block phase correlation.
    Returns: shift_x (U,V), shift_y (U,V)
    """
    U, V, H, W = stack_uvhw.shape
    u0, v0 = ref_uv if ref_uv else (U // 2, V // 2)
    ref = stack_uvhw[u0, v0]

    gh = list(range(0, H, block_size)) + [H]
    gw = list(range(0, W, block_size)) + [W]

    shift_x = np.zeros((U, V), np.float32)
    shift_y = np.zeros((U, V), np.float32)

    def norm(p):
        p = p.astype(np.float32)
        s = p.std()
        return (p - p.mean()) / s if s > 1e-6 else p - p.mean()

    for u in range(U):
        for v in range(V):
            dxs, dys = [], []
            mov = stack_uvhw[u, v]
            for i in range(len(gh) - 1):
                for j in range(len(gw) - 1):
                    r = ref[gh[i]:gh[i+1], gw[j]:gw[j+1]]
                    m = mov[gh[i]:gh[i+1], gw[j]:gw[j+1]]
                    if min(r.shape) < 16:
                        continue
                    (dy, dx), _, _ = phase_cross_correlation(
                        norm(r), norm(m),
                        upsample_factor=upsample,
                        normalization=None
                    )
                    dxs.append(dx)
                    dys.append(dy)

            if len(dxs) == 0:
                shift_x[u, v] = 0.0
                shift_y[u, v] = 0.0
            else:
                if robust:
                    shift_x[u, v] = float(np.median(dxs))  # robust to outlier blocks
                    shift_y[u, v] = float(np.median(dys))
                else:
                    shift_x[u, v] = float(np.mean(dxs))
                    shift_y[u, v] = float(np.mean(dys))

    return shift_x, shift_y


def estimate_global_shift_multiscale(
    stack_uvhw: np.ndarray,
    ref_uv: Tuple[int, int] | None = None,
    block_coarse: int = 96,
    upsample_coarse: int = 10,
    block_fine: int = 48,
    upsample_fine: int = 30
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Coarse-to-fine global shift estimation.
    """
    U, V, H, W = stack_uvhw.shape
    scale = max(2, block_coarse // block_fine)
    new_W = max(16, W // scale)
    new_H = max(16, H // scale)

    flat = stack_uvhw.reshape(U * V, H, W)
    low_flat = np.stack(
        [cv2.resize(flat[i], (new_W, new_H), interpolation=cv2.INTER_AREA) for i in range(U * V)],
        axis=0
    )
    low = low_flat.reshape(U, V, new_H, new_W)

    sx_c, sy_c = estimate_global_shift(low, ref_uv=ref_uv, block_size=block_coarse // scale, upsample=upsample_coarse)
    # Upscale coarse shifts back to original pixel unit
    sx_c = sx_c * scale
    sy_c = sy_c * scale

    # Fine stage on full-res (can be treated as refinement; here we simply re-estimate at fine)
    sx_f, sy_f = estimate_global_shift(stack_uvhw, ref_uv=ref_uv, block_size=block_fine, upsample=upsample_fine)
    return (sx_c + sx_f).astype(np.float32), (sy_c + sy_f).astype(np.float32)


# ============================
# Angular constraints on shift(u,v)
# ============================

def uv_smooth_shift(shift_x_uv: np.ndarray, shift_y_uv: np.ndarray, sigma_uv: float = 1.0):
    """Smooth shift in angular domain (u,v)."""
    sx = gaussian_filter(shift_x_uv, sigma=(sigma_uv, sigma_uv))
    sy = gaussian_filter(shift_y_uv, sigma=(sigma_uv, sigma_uv))
    return sx.astype(np.float32), sy.astype(np.float32)


def uv_plane_fit_shift(shift_x_uv: np.ndarray, shift_y_uv: np.ndarray):
    """
    Fit a plane: s(u,v) = a*u + b*v + c, separately for shift_x and shift_y.
    This enforces a first-order (linear) angular model (related to local wavefront gradient).
    """
    U, V = shift_x_uv.shape
    uu, vv = np.meshgrid(np.arange(U), np.arange(V), indexing="ij")
    A = np.stack([uu.ravel(), vv.ravel(), np.ones(U * V)], axis=1)  # (UV,3)

    def fit_plane(S):
        b = S.ravel()
        x, *_ = np.linalg.lstsq(A, b, rcond=None)  # [a,b,c]
        S_fit = (A @ x).reshape(U, V)
        return S_fit.astype(np.float32)

    return fit_plane(shift_x_uv), fit_plane(shift_y_uv)


# ============================
# Apply global shift map (u,v) to stack
# ============================

def apply_global_shift(stack_uvhw: np.ndarray, shift_x_uv: np.ndarray, shift_y_uv: np.ndarray) -> np.ndarray:
    U, V, H, W = stack_uvhw.shape
    out = np.zeros_like(stack_uvhw)

    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    for u in range(U):
        for v in range(V):
            out[u, v] = cv2.remap(
                stack_uvhw[u, v],
                x - shift_x_uv[u, v],
                y - shift_y_uv[u, v],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0
            )
    return out


# ============================
# Metrics
# ============================

def reprojection_mse(stack_uvhw: np.ndarray, shift_x_uv: np.ndarray, shift_y_uv: np.ndarray, ref_uv=None) -> float:
    """Warp each view to reference and compute MSE (expects normalized stack)."""
    U, V, H, W = stack_uvhw.shape
    u0, v0 = ref_uv if ref_uv else (U // 2, V // 2)
    ref = stack_uvhw[u0, v0]

    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mses = []
    for u in range(U):
        for v in range(V):
            warped = cv2.remap(
                stack_uvhw[u, v],
                x - shift_x_uv[u, v],
                y - shift_y_uv[u, v],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0
            )
            mses.append(np.mean((warped - ref) ** 2))
    return float(np.mean(mses))


def epi_line_residual(stack_uvhw: np.ndarray, axis: str = "x", num_samples: int = 60) -> float:
    """
    EPI line residual using centroid (robust) instead of argmax.
    Returns average squared residual in pixel^2.
    """
    U, V, H, W = stack_uvhw.shape
    rng = np.random.default_rng(0)
    res = []

    for _ in range(num_samples):
        if axis == "x":
            v = int(rng.integers(0, V))
            y = int(rng.integers(0, H))
            epi = stack_uvhw[:, v, y, :]  # (U,W)
            coords = np.arange(W, dtype=np.float32)

            xs, us = [], []
            for u in range(U):
                line = epi[u]
                line = line - float(line.min())
                w = np.clip(line, 0, None)
                s = float(w.sum())
                if s < 1e-6:
                    continue
                x = float((coords * w).sum() / s)
                xs.append(x)
                us.append(u)

        else:
            u = int(rng.integers(0, U))
            x = int(rng.integers(0, W))
            epi = stack_uvhw[u, :, :, x]  # (V,H)
            coords = np.arange(H, dtype=np.float32)

            xs, us = [], []
            for v in range(V):
                line = epi[v]
                line = line - float(line.min())
                w = np.clip(line, 0, None)
                s = float(w.sum())
                if s < 1e-6:
                    continue
                y = float((coords * w).sum() / s)
                xs.append(y)
                us.append(v)

        if len(xs) < 4:
            continue

        us = np.array(us, dtype=np.float32)
        xs = np.array(xs, dtype=np.float32)
        a, b = np.polyfit(us, xs, 1)
        pred = a * us + b
        res.append(float(np.mean((xs - pred) ** 2)))

    return float(np.mean(res)) if len(res) else float("nan")


# ============================
# Visualization
# ============================

def save_shift_visualization(shift_x_uv, shift_y_uv, out_dir: Path, title_prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    def heatmap(mat, name, label):
        plt.figure()
        plt.imshow(mat, cmap="coolwarm")
        plt.colorbar(label=label)
        plt.title(f"{title_prefix} - {name}")
        plt.xlabel("v")
        plt.ylabel("u")
        plt.tight_layout()
        plt.savefig(out_dir / f"{name}.png", dpi=160)
        plt.close()

    heatmap(shift_x_uv, "shift_x_heatmap", "Δx (px)")
    heatmap(shift_y_uv, "shift_y_heatmap", "Δy (px)")

    # curves: Δx vs u at center v, Δy vs v at center u
    U, V = shift_x_uv.shape
    v0 = V // 2
    u0 = U // 2

    plt.figure()
    plt.plot(shift_x_uv[:, v0], "-o")
    plt.grid(True)
    plt.xlabel("u")
    plt.ylabel("Δx (px)")
    plt.title(f"{title_prefix} - Δx vs u (v={v0})")
    plt.tight_layout()
    plt.savefig(out_dir / "shift_x_vs_u.png", dpi=160)
    plt.close()

    plt.figure()
    plt.plot(shift_y_uv[u0, :], "-o")
    plt.grid(True)
    plt.xlabel("v")
    plt.ylabel("Δy (px)")
    plt.title(f"{title_prefix} - Δy vs v (u={u0})")
    plt.tight_layout()
    plt.savefig(out_dir / "shift_y_vs_v.png", dpi=160)
    plt.close()


# ============================
# Pipeline runner
# ============================

def run_method(name: str, stack_raw: np.ndarray, sx_uv: np.ndarray, sy_uv: np.ndarray, out_dir: Path, save_stack=True):
    out_dir.mkdir(parents=True, exist_ok=True)

    # save shiftmap for reuse
    np.savez(out_dir / "shiftmap.npz", shift_x=sx_uv.astype(np.float32), shift_y=sy_uv.astype(np.float32))

    # visualize shift field on subaperture grid
    save_shift_visualization(sx_uv, sy_uv, out_dir / "vis", title_prefix=name)

    # apply to raw stack
    stack_corr = apply_global_shift(stack_raw, sx_uv, sy_uv)
    if save_stack:
        save_stack_tiff(stack_corr, out_dir / "stack_corrected.tif")

    return stack_corr


# ============================
# Main
# ============================

def main():
    # --------- configure ----------
    stack_path = r"D:\大学课程\大三\交叉——智能计算成像\lab5\code\cat_result\cat_001.tif"
    out_root = Path(r"D:\大学课程\大三\交叉——智能计算成像\lab5\code\cat_result\dao_compare")
    U, V = 13, 13
    ref_uv = (U // 2, V // 2)

    # DAO params
    block_size = 64
    upsample = 30

    # constraints params
    sigma_uv = 1.0  # smoothing strength in (u,v)

    # multiscale params
    block_coarse = 96
    block_fine = 48
    upsample_coarse = 10
    upsample_fine = 30

    # ------------------------------
    out_root.mkdir(parents=True, exist_ok=True)

    # load
    stack_raw = load_stack_tiff(stack_path, U, V)
    print("[INFO] raw dtype/min/max:", stack_raw.dtype, float(stack_raw.min()), float(stack_raw.max()))

    # normalized stack for metrics (IMPORTANT)
    stack_norm = normalize_stack(stack_raw)

    # ============ methods ============
    methods = []

    # 0) none
    sx0 = np.zeros((U, V), np.float32)
    sy0 = np.zeros((U, V), np.float32)
    methods.append(("NONE", sx0, sy0))

    # 1) DAO global
    sx1, sy1 = estimate_global_shift(stack_norm, ref_uv=ref_uv, block_size=block_size, upsample=upsample, robust=True)
    methods.append(("DAO_GLOBAL", sx1, sy1))

    # 2) DAO + uv smooth
    sx2, sy2 = uv_smooth_shift(sx1, sy1, sigma_uv=sigma_uv)
    methods.append(("DAO_GLOBAL_UV_SMOOTH", sx2, sy2))

    # 3) DAO + uv linear fit (plane)
    sx3, sy3 = uv_plane_fit_shift(sx1, sy1)
    methods.append(("DAO_GLOBAL_UV_PLANE", sx3, sy3))

    # 4) multiscale + uv smooth
    sx4, sy4 = estimate_global_shift_multiscale(
        stack_norm, ref_uv=ref_uv,
        block_coarse=block_coarse, upsample_coarse=upsample_coarse,
        block_fine=block_fine, upsample_fine=upsample_fine
    )
    sx4, sy4 = uv_smooth_shift(sx4, sy4, sigma_uv=sigma_uv)
    methods.append(("DAO_MULTISCALE_UV_SMOOTH", sx4, sy4))

    # ============ run + evaluate ============
    print("\nMethod                         | EPI(x-u) ↓    | Reproj MSE ↓")
    print("-" * 70)

    summary = []
    for name, sx_uv, sy_uv in methods:
        method_dir = out_root / name
        # apply to RAW for saving corrected stacks (keeps original intensity)
        stack_corr = run_method(name, stack_raw, sx_uv, sy_uv, method_dir, save_stack=True)

        # metrics computed on normalized domain (more meaningful)
        stack_corr_norm = apply_global_shift(stack_norm, sx_uv, sy_uv)
        epi = epi_line_residual(stack_corr_norm, axis="x", num_samples=80)
        mse = reprojection_mse(stack_norm, sx_uv, sy_uv, ref_uv=ref_uv)

        summary.append((name, epi, mse))
        print(f"{name:30s} | {epi:10.4f} | {mse:12.6f}")

    # save summary CSV
    csv_path = out_root / "metrics_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("method,epi_residual,reprojection_mse\n")
        for name, epi, mse in summary:
            f.write(f"{name},{epi},{mse}\n")
    print(f"\n[OK] Saved metrics to {csv_path}")
    print(f"[OK] All outputs saved under: {out_root}")


if __name__ == "__main__":
    main()
