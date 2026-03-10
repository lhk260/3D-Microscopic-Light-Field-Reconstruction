import os
import numpy as np
import cv2
from pathlib import Path
import tifffile as tiff

# -----------------------------
SHIFT_NPZ = r"D:\大学课程\大三\交叉——智能计算成像\lab5\code\dao_compare\DAO_MULTISCALE_UV_SMOOTH\shiftmap.npz"
INPUT_DIR = r"D:\大学课程\大三\交叉——智能计算成像\lab5\cat_result_pixel"
OUTPUT_DIR = r"D:\大学课程\大三\交叉——智能计算成像\lab5\cat_result_pixel_shift_corrected"

# 你的系统：每个微透镜像素数=13，通常子视角是 13x13
U = 13
V = 13

# remap 插值方式：建议线性；如果你想更锐可试 INTER_CUBIC
INTERP = cv2.INTER_LINEAR


def load_shiftmap(npz_path: str):
    d = np.load(npz_path)
    if "shift_x" not in d or "shift_y" not in d:
        raise KeyError("shiftmap.npz 必须包含 shift_x 和 shift_y 两个数组键。")
    sx = d["shift_x"].astype(np.float32)
    sy = d["shift_y"].astype(np.float32)

    if sx.shape != (U, V) or sy.shape != (U, V):
        raise ValueError(f"shift_x/shift_y 形状应为 {(U,V)}，但得到 {sx.shape}, {sy.shape}")

    return sx, sy


def reshape_views(arr: np.ndarray) -> np.ndarray:
    """
    支持两种输入：
    1) (U*V, H, W) -> reshape to (U,V,H,W)
    2) (U, V, H, W) -> keep
    """
    if arr.ndim == 3:
        t, h, w = arr.shape
        if t != U * V:
            raise ValueError(f"输入为3维但第一维不是 U*V={U*V}，而是 {t}")
        return arr.reshape(U, V, h, w)
    elif arr.ndim == 4:
        if arr.shape[0] != U or arr.shape[1] != V:
            raise ValueError(f"输入为4维但前两维不是 (U,V)=({U},{V})，而是 {arr.shape[:2]}")
        return arr
    else:
        raise ValueError(f"不支持的tiff维度：{arr.shape}")


def apply_global_shift(views_uvhw: np.ndarray, shift_x_uv: np.ndarray, shift_y_uv: np.ndarray) -> np.ndarray:
    """
    对每个视角 (u,v) 做一个全局平移矫正：
    out[u,v](x,y) = in[u,v](x - dx, y - dy)
    这里用 cv2.remap 实现亚像素平移
    """
    U_, V_, H, W = views_uvhw.shape
    out = np.empty_like(views_uvhw, dtype=np.float32)

    # remap 的 map_x/map_y 需要 float32
    x, y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    for u in range(U_):
        for v in range(V_):
            dx = float(shift_x_uv[u, v])
            dy = float(shift_y_uv[u, v])

            # 注意：这里是把输出像素坐标映射到输入坐标
            map_x = x - dx
            map_y = y - dy

            out[u, v] = cv2.remap(
                views_uvhw[u, v].astype(np.float32),
                map_x,
                map_y,
                interpolation=INTERP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0
            )

    return out


def process_one_file(file_path: Path, sx: np.ndarray, sy: np.ndarray, out_dir: Path):
    if file_path.suffix.lower() in [".tif", ".tiff"]:
        arr = tiff.imread(str(file_path))
        views_uvhw = reshape_views(arr).astype(np.float32)

        corrected = apply_global_shift(views_uvhw, sx, sy)

        # 保存为 tiff 格式
        corrected_out = corrected.reshape(U * V, corrected.shape[2], corrected.shape[3]).astype(np.float32)
        out_path = out_dir / file_path.name
        tiff.imwrite(str(out_path), corrected_out)
        print(f"[OK] {file_path.name} -> {out_path}")

    elif file_path.suffix.lower() == ".npy":
        arr = np.load(str(file_path))
        views_uvhw = reshape_views(arr).astype(np.float32)

        corrected = apply_global_shift(views_uvhw, sx, sy)

        # 保存为 npy 格式
        corrected_out = corrected.reshape(U * V, corrected.shape[2], corrected.shape[3]).astype(np.float32)
        out_path = out_dir / file_path.name
        np.save(str(out_path), corrected_out)
        print(f"[OK] {file_path.name} -> {out_path}")

    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


def main():
    in_dir = Path(INPUT_DIR)
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    sx, sy = load_shiftmap(SHIFT_NPZ)

    # 找所有 tif/tiff 和 npy 文件
    files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in [".tif", ".tiff", ".npy"]])
    if not files:
        raise FileNotFoundError(f"在 {in_dir} 没找到 .tif/.tiff 或 .npy 文件")

    print(f"Found {len(files)} files in {in_dir}")
    print(f"Output dir: {out_dir}")

    for p in files:
        try:
            process_one_file(p, sx, sy, out_dir)
        except Exception as e:
            print(f"[FAIL] {p.name}: {e}")


if __name__ == "__main__":
    main()
