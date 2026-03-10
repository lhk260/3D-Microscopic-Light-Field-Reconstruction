# -*- coding: utf-8 -*-
"""
lightfield_batch_realign.py

将光场 tiff 堆栈（例如每组 180 帧）批量重排为各个子视角的时间序列，并输出为 per-view 的 tif 文件。
输出目录结构：
  /out-root/<basename>/view_rXX_cYY.tif
每个 view_rXX_cYY.tif 为该子视角的 (T, H, W) 时间序列，可直接用于 DeepCAD 的训练/推理。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tifffile as tiff
from skimage.transform import resize as sk_resize


def resize_frame(arr: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return arr
    h, w = arr.shape[:2]
    h1 = max(1, int(round(h * scale)))
    w1 = max(1, int(round(w * scale)))
    # 使用三次插值，保持数值范围
    out = sk_resize(arr, (h1, w1), order=3, preserve_range=True, anti_aliasing=True)
    # 保持原 dtype
    return out.astype(arr.dtype, copy=False)


def rearrange_lightfield_array(arr: np.ndarray, microsize: int, offset_x: int = 0, offset_y: int = 0) -> np.ndarray:
    """将单帧（2D）光场图像重排为 (microsize, microsize, H_sub, W_sub)。

    - 支持 2D 灰度（H,W）或 3D 彩色（H,W,C）数组；DeepCAD 仅用灰度，建议用灰度。
    - 先按 offset 裁剪，再对齐到 microsize 的整数倍，再做子视角重排。
    """
    arr2 = arr
    if arr2.ndim == 3 and arr2.shape[2] == 4:
        arr2 = arr2[:, :, :3]

    H_full, W_full = arr2.shape[0], arr2.shape[1]
    if offset_y < 0 or offset_x < 0:
        raise ValueError("offset_x/offset_y must be >= 0")
    if offset_y >= H_full or offset_x >= W_full:
        raise ValueError("offset_x/offset_y must be smaller than image dimensions")

    arr2 = arr2[offset_y:, offset_x:]

    if arr2.ndim == 3:
        H, W, C = arr2.shape
    else:
        H, W = arr2.shape
        C = None

    H_crop = (H // microsize) * microsize
    W_crop = (W // microsize) * microsize
    if H_crop != H or W_crop != W:
        arr2 = arr2[:H_crop, :W_crop] if C is None else arr2[:H_crop, :W_crop, :]
        H, W = H_crop, W_crop

    H_sub = H // microsize
    W_sub = W // microsize

    if C is None:
        stack = np.zeros((microsize, microsize, H_sub, W_sub), dtype=arr2.dtype)
        for v in range(microsize):
            for u in range(microsize):
                stack[v, u] = arr2[v::microsize, u::microsize]
    else:
        stack = np.zeros((microsize, microsize, H_sub, W_sub, C), dtype=arr2.dtype)
        for v in range(microsize):
            for u in range(microsize):
                stack[v, u] = arr2[v::microsize, u::microsize]

    return stack


def process_tiff(input_path: Path, out_root: Path, microsize: int, offset_x: int, offset_y: int, scale: float) -> None:
    print(f"[INFO] Processing: {input_path}")
    data = tiff.imread(str(input_path))  # 期望形状 (T,H,W) 或 (H,W)

    # 统一为时间帧列表
    if data.ndim == 2:
        frames = [data]
    elif data.ndim == 3:
        # 若是 (T,H,W) 或 (H,W,C) 需要判断；这里假定光场堆栈为 (T,H,W)
        frames = [data[i] for i in range(data.shape[0])]
    else:
        raise ValueError(f"Unsupported tiff ndim: {data.ndim}")

    # 初始化容器：首次帧计算子视角尺寸
    first = True
    view_buffers: List[List[List[np.ndarray]]] = []  # [v][u] -> List[frame]
    H_sub = W_sub = 0
    dtype = data.dtype

    for idx, frame in enumerate(frames):
        fr = frame
        # 缩放（如需）
        if scale != 1.0:
            fr = resize_frame(fr, scale)
        # 重排单帧
        lf = rearrange_lightfield_array(fr, microsize=microsize, offset_x=offset_x, offset_y=offset_y)
        if lf.ndim == 5:
            # 彩色不适用于 DeepCAD；此处转灰度
            lf = lf[..., 0]

        if first:
            H_sub, W_sub = lf.shape[2], lf.shape[3]
            view_buffers = [[[] for _ in range(microsize)] for _ in range(microsize)]
            first = False

        for v in range(microsize):
            for u in range(microsize):
                view_buffers[v][u].append(lf[v, u])

        if (idx + 1) % 20 == 0 or (idx + 1) == len(frames):
            print(f"  - frames processed: {idx + 1}/{len(frames)}")

    # 输出 per-view 堆栈
    out_dir = out_root / input_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # 保存所有视角的堆栈
    for v in range(microsize):
        for u in range(microsize):
            stack = np.stack(view_buffers[v][u], axis=0)
            # 保持原 dtype（resize 可能变为浮点，此处强转可选）
            if stack.dtype != dtype and np.issubdtype(dtype, np.integer):
                stack = np.clip(stack, np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
            out_file = out_dir / f"view_r{v:02d}_c{u:02d}.tif"
            tiff.imwrite(str(out_file), stack, photometric='minisblack')

    # 生成并保存 mosaic 图像（取第0帧，按视角拼接）
    try:
        import imageio
        # 取第0帧，shape: (microsize, microsize, H_sub, W_sub)
        mosaic_grid = np.zeros((microsize * H_sub, microsize * W_sub), dtype=view_buffers[0][0][0].dtype)
        for v in range(microsize):
            for u in range(microsize):
                patch = view_buffers[v][u][0]  # 第0帧
                mosaic_grid[v*H_sub:(v+1)*H_sub, u*W_sub:(u+1)*W_sub] = patch
        # 自动归一化到0-255（便于可视化）
        mmin, mmax = mosaic_grid.min(), mosaic_grid.max()
        if mmax > mmin:
            mosaic_img = ((mosaic_grid - mmin) / (mmax - mmin) * 255).astype(np.uint8)
        else:
            mosaic_img = np.zeros_like(mosaic_grid, dtype=np.uint8)
        mosaic_path = out_dir / "mosaic.png"
        imageio.imwrite(str(mosaic_path), mosaic_img)
        print(f"[OK] Mosaic saved: {mosaic_path}")
    except Exception as e:
        print(f"[WARN] Mosaic generation failed: {e}")

    print(f"[OK] Saved views to: {out_dir}")


def main():
    # 指定输入和输出文件夹，自动批量处理所有 tiff 文件
    input_dir = Path(r"D:\大学课程\大三\交叉——智能计算成像\lab5\BrainHighSNR_20X_C2")  # 输入文件夹
    out_root = Path(r"D:\大学课程\大三\交叉——智能计算成像\lab5\BrainHighSNR_20X_C2_lightfield_views")  # 输出根目录
    microsize = 13  # 微透镜阵列大小
    offset_x = 0    # 从图像左侧起始偏移像素数
    offset_y = 0   # 从图像顶部起始偏移像素数
    scale = 1   # 缩放因子

    out_root.mkdir(parents=True, exist_ok=True)

    # 查找所有 tiff 文件
    tiff_files = sorted(input_dir.glob("*.tif*"))
    if not tiff_files:
        print(f"[WARN] 输入文件夹 {input_dir} 下未找到 tiff 文件！")
        return
    print(f"[INFO] 共找到 {len(tiff_files)} 个 tiff 文件，开始批量处理...")
    for p in tiff_files:
        process_tiff(p, out_root, microsize, offset_x, offset_y, scale)


if __name__ == "__main__":
    main()
