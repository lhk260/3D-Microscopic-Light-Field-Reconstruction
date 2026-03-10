# ============================================================
# dao_dense_compare_full.py
# Dense (blockwise) DAO alignment for light-field views
# - Per view: blockwise shifts -> dense per-pixel shiftmap (H,W)
# - Optional: uv smooth on shiftmap, spatial smooth, multiscale
# - Metrics: EPI residual (centroid), Reprojection MSE (normalized)
# - Outputs: corrected stacks (tiff), shiftmaps (.npz), visualizations
# ============================================================

import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, Optional, Dict, List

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
    s = stack.astype(np.float32)
    mn, mx = float(s.min()), float(s.max())
    if mx - mn < eps:
        return np.zeros_like(s)
    return (s - mn) / (mx - mn + eps)


# ============================
# Utils
# ============================

def _norm_patch(p: np.ndarray) -> np.ndarray:
    p = p.astype(np.float32)
    s = float(p.std())
    return (p - float(p.mean())) / s if s > 1e-6 else (p - float(p.mean()))

def _grid_edges(L: int, block: int) -> List[int]:
    """edges including end"""
    edges = list(range(0, L, block))
    if edges[-1] != L:
        edges.append(L)
    return edges

def _robust_resize_blocks_to_dense(block_map: np.ndarray, H: int, W: int) -> np.ndarray:
    """
    block_map: (Bh, Bw) -> dense (H,W) by bilinear resize
    """
    dense = cv2.resize(block_map.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return dense.astype(np.float32)


# ============================
# Dense DAO: blockwise shifts -> dense shiftmap per view
# ============================

def estimate_shiftmap_dense_blockwise(
    stack_uvhw: np.ndarray,
    ref_uv: Optional[Tuple[int, int]] = None,
    block: int = 48,
    upsample: int = 30,
    min_patch: int = 16,
    reject_low_corr: bool = True,
    corr_thresh: float = 0.15,
    agg: str = "median"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      shift_x: (U,V,H,W)
      shift_y: (U,V,H,W)
      conf:    (U,V,Bh,Bw)  block confidence (1 good, 0 bad)
    Notes:
      - We estimate per-block (dy,dx) by phase_cross_correlation on normalized patches.
      - We optionally reject blocks by normalized cross-correlation after shifting.
      - We upsample (Bh,Bw) to (H,W) with bilinear resize.
    """
    U, V, H, W = stack_uvhw.shape
    u0, v0 = ref_uv if ref_uv else (U // 2, V // 2)
    ref = stack_uvhw[u0, v0]

    gh = _grid_edges(H, block)
    gw = _grid_edges(W, block)
    Bh, Bw = len(gh) - 1, len(gw) - 1

    dx_blk = np.zeros((U, V, Bh, Bw), np.float32)
    dy_blk = np.zeros_like(dx_blk)
    conf   = np.ones((U, V, Bh, Bw), np.float32)

    # helper: correlation quality after applying estimated shift (fast, approximate)
    def corr_quality(r: np.ndarray, m: np.ndarray, dx: float, dy: float) -> float:
        # warp moving patch with subpixel shift to align with ref patch
        h, w = r.shape
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        warped = cv2.remap(
            m.astype(np.float32),
            x - dx, y - dy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        rr = _norm_patch(r).ravel()
        ww = _norm_patch(warped).ravel()
        # normalized correlation in [-1,1]
        denom = float(np.linalg.norm(rr) * np.linalg.norm(ww) + 1e-6)
        return float(np.dot(rr, ww) / denom)

    for u in range(U):
        for v in range(V):
            mov = stack_uvhw[u, v]
            for i in range(Bh):
                y0, y1 = gh[i], gh[i+1]
                for j in range(Bw):
                    x0, x1 = gw[j], gw[j+1]
                    r = ref[y0:y1, x0:x1]
                    m = mov[y0:y1, x0:x1]
                    if min(r.shape) < min_patch or min(m.shape) < min_patch:
                        conf[u, v, i, j] = 0.0
                        continue

                    (dy, dx), _, _ = phase_cross_correlation(
                        _norm_patch(r), _norm_patch(m),
                        upsample_factor=upsample,
                        normalization=None
                    )

                    # optional reject by post-warp correlation
                    if reject_low_corr:
                        q = corr_quality(r, m, float(dx), float(dy))
                        if q < corr_thresh:
                            conf[u, v, i, j] = 0.0
                            dx_blk[u, v, i, j] = 0.0
                            dy_blk[u, v, i, j] = 0.0
                            continue

                    dx_blk[u, v, i, j] = float(dx)
                    dy_blk[u, v, i, j] = float(dy)

            # If too many blocks rejected, keep them but smooth later (no special handling here)

    # Convert blocks to dense shiftmaps by resize
    shift_x = np.zeros((U, V, H, W), np.float32)
    shift_y = np.zeros_like(shift_x)

    for u in range(U):
        for v in range(V):
            sx = dx_blk[u, v]
            sy = dy_blk[u, v]

            # Fill missing blocks (conf==0) by local smoothing on block grid
            if (conf[u, v] == 0).any():
                # simple: smooth whole grid and keep confident where available
                sx_s = gaussian_filter(sx, sigma=1.0)
                sy_s = gaussian_filter(sy, sigma=1.0)
                mask = (conf[u, v] > 0.5).astype(np.float32)
                # avoid all-zero mask
                if mask.sum() > 0:
                    sx = sx * mask + sx_s * (1.0 - mask)
                    sy = sy * mask + sy_s * (1.0 - mask)

            shift_x[u, v] = _robust_resize_blocks_to_dense(sx, H, W)
            shift_y[u, v] = _robust_resize_blocks_to_dense(sy, H, W)

    return shift_x, shift_y, conf


# ============================
# Regularization
# ============================

def smooth_uv(shift_x: np.ndarray, shift_y: np.ndarray, sigma_uv: float = 1.0):
    """
    shift_x/y: (U,V,H,W). Smooth across (u,v) only.
    """
    sx = gaussian_filter(shift_x, sigma=(sigma_uv, sigma_uv, 0, 0))
    sy = gaussian_filter(shift_y, sigma=(sigma_uv, sigma_uv, 0, 0))
    return sx.astype(np.float32), sy.astype(np.float32)

def smooth_xy(shift_x: np.ndarray, shift_y: np.ndarray, sigma_xy: float = 1.0):
    """
    Smooth across (y,x) only.
    """
    sx = gaussian_filter(shift_x, sigma=(0, 0, sigma_xy, sigma_xy))
    sy = gaussian_filter(shift_y, sigma=(0, 0, sigma_xy, sigma_xy))
    return sx.astype(np.float32), sy.astype(np.float32)

def multiscale_dense(
    stack_uvhw: np.ndarray,
    ref_uv: Optional[Tuple[int,int]] = None,
    block_coarse: int = 96,
    upsample_coarse: int = 10,
    block_fine: int = 48,
    upsample_fine: int = 30,
    sigma_xy_after: float = 0.8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Coarse-to-fine dense shiftmap estimation:
      - estimate on downsampled stack (coarse)
      - upscale coarse shiftmap to full-res and use as prior by warping
      - estimate residual at full-res (fine) and add
    """
    U, V, H, W = stack_uvhw.shape

    scale = max(2, block_coarse // block_fine)
    newW = max(64, W // scale)
    newH = max(64, H // scale)

    flat = stack_uvhw.reshape(U*V, H, W)
    low_flat = np.stack([cv2.resize(flat[i], (newW, newH), interpolation=cv2.INTER_AREA) for i in range(U*V)], axis=0)
    low = low_flat.reshape(U, V, newH, newW)

    sx_c, sy_c, _ = estimate_shiftmap_dense_blockwise(
        low, ref_uv=ref_uv, block=max(16, block_coarse//scale),
        upsample=upsample_coarse, min_patch=16,
        reject_low_corr=True, corr_thresh=0.10
    )

    # upscale coarse to full-res pixel units
    sx_c_up = np.zeros((U,V,H,W), np.float32)
    sy_c_up = np.zeros_like(sx_c_up)
    for u in range(U):
        for v in range(V):
            sx_c_up[u,v] = cv2.resize(sx_c[u,v], (W,H), interpolation=cv2.INTER_LINEAR) * scale
            sy_c_up[u,v] = cv2.resize(sy_c[u,v], (W,H), interpolation=cv2.INTER_LINEAR) * scale

    # warp stack by coarse to get closer, then estimate residual fine
    stack_warp = apply_shiftmap_dense(stack_uvhw, sx_c_up, sy_c_up)

    sx_r, sy_r, _ = estimate_shiftmap_dense_blockwise(
        stack_warp, ref_uv=ref_uv, block=block_fine, upsample=upsample_fine,
        min_patch=16, reject_low_corr=True, corr_thresh=0.15
    )

    sx = sx_c_up + sx_r
    sy = sy_c_up + sy_r

    if sigma_xy_after > 0:
        sx, sy = smooth_xy(sx, sy, sigma_xy=sigma_xy_after)

    return sx, sy


# ============================
# Apply dense shiftmap
# ============================

def apply_shiftmap_dense(stack_uvhw: np.ndarray, shift_x: np.ndarray, shift_y: np.ndarray) -> np.ndarray:
    """
    stack_uvhw: (U,V,H,W)
    shift_x/y: (U,V,H,W)  (dx,dy) to align to reference
    """
    U, V, H, W = stack_uvhw.shape
    out = np.zeros_like(stack_uvhw)

    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    for u in range(U):
        for v in range(V):
            out[u,v] = cv2.remap(
                stack_uvhw[u,v].astype(np.float32),
                x - shift_x[u,v].astype(np.float32),
                y - shift_y[u,v].astype(np.float32),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0
            )
    return out


# ============================
# Metrics
# ============================

def reprojection_mse_dense(stack_uvhw_norm: np.ndarray, shift_x: np.ndarray, shift_y: np.ndarray, ref_uv=None) -> float:
    U, V, H, W = stack_uvhw_norm.shape
    u0, v0 = ref_uv if ref_uv else (U//2, V//2)
    ref = stack_uvhw_norm[u0, v0]
    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mses = []
    for u in range(U):
        for v in range(V):
            warped = cv2.remap(
                stack_uvhw_norm[u,v],
                x - shift_x[u,v],
                y - shift_y[u,v],
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            mses.append(float(np.mean((warped - ref) ** 2)))
    return float(np.mean(mses))

def epi_line_residual(stack_uvhw: np.ndarray, axis: str = "x", num_samples: int = 80) -> float:
    """
    centroid-based EPI residual, returns pixel^2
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
                xs.append(x); us.append(u)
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
                xs.append(y); us.append(v)

        if len(xs) < 4:
            continue
        us = np.array(us, dtype=np.float32)
        xs = np.array(xs, dtype=np.float32)
        a, b = np.polyfit(us, xs, 1)
        pred = a*us + b
        res.append(float(np.mean((xs - pred) ** 2)))

    return float(np.mean(res)) if len(res) else float("nan")


# ============================
# Visualizations
# ============================

def save_shiftmap_visuals_dense(shift_x: np.ndarray, shift_y: np.ndarray, out_dir: Path, name: str):
    """
    Save:
      - center view shift_x/shift_y heatmap in xy
      - magnitude map
      - gradient magnitude (shows bending / nonrigid components)
      - uv heatmaps of mean shift (average over xy)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    U, V, H, W = shift_x.shape
    u0, v0 = U//2, V//2

    sx = shift_x[u0, v0]
    sy = shift_y[u0, v0]
    mag = np.sqrt(sx*sx + sy*sy)

    # gradients show spatial variation (what global model cannot capture)
    gx = cv2.Sobel(sx, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sx, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx*gx + gy*gy)

    def save_img(arr, fname, title, cmap="coolwarm"):
        plt.figure()
        plt.imshow(arr, cmap=cmap)
        plt.colorbar()
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=160)
        plt.close()

    save_img(sx, "center_shift_x.png", f"{name} center (u0,v0) shift_x (px)")
    save_img(sy, "center_shift_y.png", f"{name} center (u0,v0) shift_y (px)")
    save_img(mag, "center_shift_mag.png", f"{name} center shift magnitude (px)", cmap="viridis")
    save_img(grad, "center_shiftx_gradmag.png", f"{name} center |∇shift_x| (px/pixel)", cmap="magma")

    # uv heatmaps of mean shifts (average over xy)
    sx_uv = shift_x.mean(axis=(2,3))
    sy_uv = shift_y.mean(axis=(2,3))

    save_img(sx_uv, "uv_mean_shift_x.png", f"{name} mean shift_x over xy", cmap="coolwarm")
    save_img(sy_uv, "uv_mean_shift_y.png", f"{name} mean shift_y over xy", cmap="coolwarm")


# ============================
# Runner
# ============================

def run_method_dense(
    name: str,
    stack_raw: np.ndarray,
    shift_x: np.ndarray,
    shift_y: np.ndarray,
    out_dir: Path,
    save_stack: bool = True
) -> np.ndarray:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "shiftmap_dense.npz", shift_x=shift_x.astype(np.float32), shift_y=shift_y.astype(np.float32))
    save_shiftmap_visuals_dense(shift_x, shift_y, out_dir / "vis", name=name)

    stack_corr = apply_shiftmap_dense(stack_raw, shift_x, shift_y)
    if save_stack:
        save_stack_tiff(stack_corr, out_dir / "stack_corrected.tif")
    return stack_corr


# ============================
# Main
# ============================

def main():
    # ------------ config ------------
    stack_path = r"D:\大学课程\大三\交叉——智能计算成像\lab5\code\cat_result_pixel\cat_001.tif"
    out_root = Path(r"D:\大学课程\大三\交叉——智能计算成像\lab5\code\cat_result_pixel\dao_dense_compare")
    U, V = 13, 13
    ref_uv = (U//2, V//2)

    # Dense DAO parameters
    block = 48          # try 32/48/64
    upsample = 30       # subpixel factor
    corr_thresh = 0.15  # reject weak blocks

    # Regularization
    sigma_xy = 0.8      # smooth in x,y on shiftmap
    sigma_uv = 1.0      # smooth in u,v on shiftmap

    # Multiscale
    block_coarse = 96
    block_fine = 48
    up_c = 10
    up_f = 30

    # -------------------------------
    out_root.mkdir(parents=True, exist_ok=True)
    stack_raw = load_stack_tiff(stack_path, U, V)
    stack_norm = normalize_stack(stack_raw)

    print("[INFO] raw dtype/min/max:", stack_raw.dtype, float(stack_raw.min()), float(stack_raw.max()))
    print("[INFO] norm min/max:", float(stack_norm.min()), float(stack_norm.max()))

    methods: List[Tuple[str, np.ndarray, np.ndarray]] = []

    # 0) none (dense shiftmap = zeros)
    shift_x0 = np.zeros((U,V,stack_raw.shape[2], stack_raw.shape[3]), np.float32)
    shift_y0 = np.zeros_like(shift_x0)
    methods.append(("NONE", shift_x0, shift_y0))

    # 1) Dense DAO blockwise
    sx1, sy1, conf1 = estimate_shiftmap_dense_blockwise(
        stack_norm, ref_uv=ref_uv, block=block, upsample=upsample,
        min_patch=16, reject_low_corr=True, corr_thresh=corr_thresh
    )
    sx1, sy1 = smooth_xy(sx1, sy1, sigma_xy=sigma_xy)
    methods.append(("DAO_DENSE", sx1, sy1))

    # 2) Dense + uv smooth
    sx2, sy2 = smooth_uv(sx1, sy1, sigma_uv=sigma_uv)
    methods.append(("DAO_DENSE_UV_SMOOTH", sx2, sy2))

    # 3) Multiscale dense + uv smooth
    sx3, sy3 = multiscale_dense(
        stack_norm, ref_uv=ref_uv,
        block_coarse=block_coarse, upsample_coarse=up_c,
        block_fine=block_fine, upsample_fine=up_f,
        sigma_xy_after=sigma_xy
    )
    sx3, sy3 = smooth_uv(sx3, sy3, sigma_uv=sigma_uv)
    methods.append(("DAO_DENSE_MULTISCALE_UV_SMOOTH", sx3, sy3))

    # -------- run + evaluate --------
    print("\nMethod                              | EPI(x-u) ↓   | Reproj MSE ↓")
    print("-"*78)

    summary = []
    for name, sx, sy in methods:
        mdir = out_root / name
        stack_corr_raw = run_method_dense(name, stack_raw, sx, sy, mdir, save_stack=True)

        # metrics on normalized domain
        stack_corr_norm = apply_shiftmap_dense(stack_norm, sx, sy)
        epi = epi_line_residual(stack_corr_norm, axis="x", num_samples=120)
        mse = reprojection_mse_dense(stack_norm, sx, sy, ref_uv=ref_uv)

        summary.append((name, epi, mse))
        print(f"{name:35s} | {epi:10.4f} | {mse:12.6f}")

    csv_path = out_root / "metrics_summary.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("method,epi_residual,reprojection_mse\n")
        for name, epi, mse in summary:
            f.write(f"{name},{epi},{mse}\n")

    print(f"\n[OK] Saved metrics to {csv_path}")
    print(f"[OK] Outputs under: {out_root}")


if __name__ == "__main__":
    main()
