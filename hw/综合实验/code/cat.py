import re
import numpy as np
from pathlib import Path
from typing import Tuple, List
import tifffile as tiff


# 你的扫描顺序：物理扫描位置 (x,y) 的时间顺序
SCAN_ORDER_XY: List[Tuple[int, int]] = [
    (2, 0), (1, 0), (0, 0),
    (0, 1), (0, 2), (1, 2),
    (2, 2), (2, 1), (1, 1)
]

def invert_xy_center_symmetric(x: int, y: int, size: int = 3) -> Tuple[int, int]:
    return (size - 1 - x, size - 1 - y)

def read_one_frame_folder(frame_dir: Path, U: int, V: int, H: int, W: int) -> np.ndarray:
    frame = np.zeros((U, V, H, W), dtype=np.float32)
    for u in range(U):
        for v in range(V):
            fname = frame_dir / f"view_r{u:02d}_c{v:02d}.tif"
            if not fname.exists():
                continue
            img = tiff.imread(str(fname)).squeeze()
            if img.ndim == 3:
                img = img[..., :3].mean(axis=2)
            if img.shape != (H, W):
                raise ValueError(f"Size mismatch: {fname} expect {(H,W)} got {img.shape}")
            frame[u, v] = img.astype(np.float32)
    return frame

# ---------- 核心：像素级 interlace 拼接 ----------
def build_inverse_scan_map(scan_order_xy: List[Tuple[int,int]], invert: bool) -> np.ndarray:
    """
    返回 inv_idx[y,x] = scan_idx
    y,x in [0,2]
    """
    inv_idx = -np.ones((3, 3), dtype=np.int32)
    for scan_idx, (x, y) in enumerate(scan_order_xy):
        if invert:
            x, y = invert_xy_center_symmetric(x, y, size=3)
        inv_idx[y, x] = scan_idx
    if (inv_idx < 0).any():
        raise ValueError("inv_idx has unfilled entries. Check scan_order.")
    return inv_idx

def stitch_window_3x3_pixel_interlace(
    window_9: np.ndarray,  # (9,U,V,H,W)
    inv_idx_yx: np.ndarray,
    phase: int
) -> np.ndarray:
    """
    输出 (U,V,3H,3W)，其中每个子像素来自 window_9 的某一帧同一输入像素
    """
    assert window_9.shape[0] == 9
    _, U, V, H, W = window_9.shape
    out = np.zeros((U, V, 3*H, 3*W), dtype=window_9.dtype)

    # 对每个子像素位置 (r,c)，把对应帧的整张 (U,V,H,W) 填到 out 的稀疏格点
    # out[..., r::3, c::3] = window_9[i, ...]  其中 i 由 (r,c,phase) 决定
    for r in range(3):       # r: y子像素(行)
        for c in range(3):   # c: x子像素(列)
            scan_idx = int(inv_idx_yx[r, c])
            i = (scan_idx - phase) % 9
            out[:, :, r::3, c::3] = window_9[i]
    return out

# ---------- 用高频能量估计 phase0（可选但推荐） ----------
def highfreq_energy(img: np.ndarray) -> float:
    import cv2
    img32 = img.astype(np.float32)
    lap = cv2.Laplacian(img32, ddepth=cv2.CV_32F, ksize=3)
    return float(np.mean(lap * lap))

def estimate_initial_phase_pixel_interlace(first9: np.ndarray, inv_idx_yx: np.ndarray) -> int:
    """
    选使拼接后高频能量最小的 phase0（中心视角评估）
    """
    _, U, V, H, W = first9.shape
    u0, v0 = U//2, V//2
    best_phase, best_score = 0, float("inf")
    for phase in range(9):
        stitched = stitch_window_3x3_pixel_interlace(first9, inv_idx_yx, phase=phase)
        score = highfreq_energy(stitched[u0, v0])
        if score < best_score:
            best_score = score
            best_phase = phase
    return best_phase

import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

def _robust_01(img: np.ndarray, p1=1.0, p99=99.0) -> np.ndarray:
    """Percentile normalize to [0,1] for visualization."""
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [p1, p99])
    if hi - lo < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    y = (x - lo) / (hi - lo)
    return np.clip(y, 0, 1)

def _laplace_map(img: np.ndarray) -> np.ndarray:
    """Laplacian magnitude map (high-frequency visualization)."""
    img32 = img.astype(np.float32)
    lap = cv2.Laplacian(img32, ddepth=cv2.CV_32F, ksize=3)
    return np.abs(lap)

def _highfreq_energy(img: np.ndarray) -> float:
    """Scalar score: mean of squared Laplacian."""
    img32 = img.astype(np.float32)
    lap = cv2.Laplacian(img32, ddepth=cv2.CV_32F, ksize=3)
    return float(np.mean(lap * lap))

def visualize_phase_search_pixel_interlace(
    first9: np.ndarray,                 # (9,U,V,H,W)
    inv_idx_yx: np.ndarray,             # (3,3) each entry is scan_idx for that subpixel
    stitch_fn,                          # stitch_window_3x3_pixel_interlace(window9, inv_idx_yx, phase)
    out_dir: Path,
    use_center_view: bool = True,
    view_uv: tuple | None = None
):
    """
    可视化 phase 0..8 的拼接结果与高频能量：
      - phase_energy_curve.png
      - phase_stitched_montage.png (3x3)
      - phase_laplace_montage.png (3x3)
      - phase_scores.csv

    stitch_fn: 你的像素级拼接函数，例如 stitch_window_3x3_pixel_interlace
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, U, V, H, W = first9.shape
    if view_uv is None:
        u0, v0 = U // 2, V // 2
    else:
        u0, v0 = view_uv

    stitched_imgs = []
    lap_imgs = []
    scores = []

    for phase in range(9):
        stitched = stitch_fn(first9, inv_idx_yx, phase=phase)  # (U,V,3H,3W)
        img = stitched[u0, v0] if use_center_view else stitched.mean(axis=(0,1))
        lap = _laplace_map(img)
        score = _highfreq_energy(img)

        stitched_imgs.append(img)
        lap_imgs.append(lap)
        scores.append(score)

    scores = np.array(scores, dtype=np.float64)

    # ---- 1) 曲线图：phase vs score ----
    best_phase = int(np.argmin(scores))
    plt.figure()
    plt.plot(np.arange(9), scores, marker="o")
    plt.scatter([best_phase], [scores[best_phase]], marker="*", s=250)
    plt.title(f"Phase search (best={best_phase}) - Laplacian energy (lower is better)")
    plt.xlabel("phase")
    plt.ylabel("mean(laplacian^2)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "phase_energy_curve.png", dpi=180)
    plt.close()

    # ---- 保存每个 phase 的完整拼接图和 Laplacian 地图（原图，便于比对） ----
    for phase in range(9):
        stitched_full = stitched_imgs[phase]  # (3H,3W)
        lap_full = lap_imgs[phase]
        # 保存为 TIFF，保留浮点数以便后续分析
        out_stitched = out_dir / f"phase_{phase:02d}_stitched.tif"
        out_lap = out_dir / f"phase_{phase:02d}_lap.tif"
        try:
            tiff.imwrite(str(out_stitched), stitched_full.astype(np.float32))
            tiff.imwrite(str(out_lap), lap_full.astype(np.float32))
        except Exception:
            # 回退为 png 可视化（若 tiff 写入失败）
            import imageio
            import numpy as _np
            m = _np.nan_to_num(stitched_full)
            mn, mx = float(m.min()), float(m.max())
            if mx > mn:
                vis = ((m - mn) / (mx - mn) * 255).astype(_np.uint8)
            else:
                vis = (m * 0).astype(_np.uint8)
            imageio.imwrite(str(out_dir / f"phase_{phase:02d}_stitched.png"), vis)
            lapm = _np.nan_to_num(lap_full)
            mn, mx = float(lapm.min()), float(lapm.max())
            if mx > mn:
                visl = ((lapm - mn) / (mx - mn) * 255).astype(_np.uint8)
            else:
                visl = (lapm * 0).astype(_np.uint8)
            imageio.imwrite(str(out_dir / f"phase_{phase:02d}_lap.png"), visl)

    # ---- 保存分数表 ----
    csv_path = out_dir / "phase_scores.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("phase,laplacian_energy\n")
        for p in range(9):
            f.write(f"{p},{scores[p]:.10g}\n")

    print(f"[VIS] Saved phase search results to: {out_dir}")
    print(f"[VIS] best_phase = {best_phase}, score={scores[best_phase]:.6g}")
    return best_phase, scores

def slfm_3x3_pixel_interlace_from_folders(
    parent_dir: Path,
    output_dir: Path,
    U: int = 13,
    V: int = 13,
    invert: bool = True
):
    output_dir.mkdir(parents=True, exist_ok=True)

    # 找文件夹
    pattern = re.compile(r"^Plate_20X_S1_C2_(\d+)$")
    frame_dirs = []
    for d in parent_dir.iterdir():
        if d.is_dir():
            m = pattern.match(d.name)
            if m:
                frame_dirs.append((int(m.group(1)), d))
    frame_dirs = [d for _, d in sorted(frame_dirs)]
    T = len(frame_dirs)
    if T < 9:
        raise ValueError(f"Need >=9 frames, got {T}")

    # 读样本定 H,W
    sample = tiff.imread(str(frame_dirs[0] / "view_r00_c00.tif")).squeeze()
    if sample.ndim == 3:
        sample = sample[..., :3].mean(axis=2)
    H, W = sample.shape[:2]
    print(f"[INFO] T={T}, UxV={U}x{V}, HxW={H}x{W}")

    inv_idx_yx = build_inverse_scan_map(SCAN_ORDER_XY, invert=invert)

    # # 估 phase0
    first9 = np.stack([read_one_frame_folder(frame_dirs[i], U, V, H, W) for i in range(9)], axis=0)
    # phase0 = estimate_initial_phase_pixel_interlace(first9, inv_idx_yx)
    
    best_phase, scores = visualize_phase_search_pixel_interlace(
    first9=first9,
    inv_idx_yx=inv_idx_yx,
    stitch_fn=stitch_window_3x3_pixel_interlace,
    out_dir=output_dir / "phase_debug",
    view_uv=None  # 默认中心视角；也可填 (6,6)
    )

    phase0 = best_phase
    print(f"[INFO] Estimated phase0={phase0}")

    # 滑窗输出：相邻 9 帧拼一次 -> T_valid = T-8
    T_valid = T - 8

    for t in range(T_valid):
        window9 = np.stack([read_one_frame_folder(frame_dirs[t+k], U, V, H, W) for k in range(9)], axis=0)
        phase = (phase0 + t) % 9  # 你说的“起点往后顺一个”
        stitched = stitch_window_3x3_pixel_interlace(window9, inv_idx_yx, phase=phase)

        out_file = output_dir / f"cat_{t+1:03d}.tif"
        tiff.imwrite(str(out_file), stitched.astype(np.float32))

        if (t+1) % 5 == 0 or (t+1) == T_valid:
            print(f"  - saved {t+1}/{T_valid}: {out_file.name}")

    print(f"[OK] All frames saved to: {output_dir}")

if __name__ == "__main__":
    parent_dir = Path(r"D:\大学课程\大三\交叉——智能计算成像\lab5\Plate_lightfield_views")
    output_dir = Path(r".\cat_old_pixel")
    slfm_3x3_pixel_interlace_from_folders(
        parent_dir=parent_dir,
        output_dir=output_dir,
        U=13, V=13,
        invert=True
    )
