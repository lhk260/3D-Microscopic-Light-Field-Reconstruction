#!/usr/bin/env python3
"""tif2npy.py

将 .tif 文件转换为 .npy（支持单文件或目录批量）。

配置在文件顶部设置：`INPUT`, `OUTDIR`, `PATTERN`, `RECURSIVE`, `OUT_DTYPE`, `FORCE_OVERWRITE`, `UV_SHAPE`。
如果 `UV_SHAPE=(U,V)` 且读取到的数组为 (U*V,H,W)，脚本会重塑为 (U,V,H,W) 后保存。
"""

from pathlib import Path
import numpy as np
import tifffile as tiff


def process_file(tifpath: Path, outdir: Path, dtype: str | None = None, force: bool = False, uv_shape=None):
    if not tifpath.exists():
        print(f"[WARN] not found: {tifpath}")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    try:
        arr = tiff.imread(str(tifpath))
    except Exception as e:
        print(f"[ERR] Failed to read {tifpath}: {e}")
        return

    # Optionally reshape (U*V, H, W) -> (U, V, H, W)
    if uv_shape is not None and arr.ndim == 3:
        U, V = uv_shape
        if arr.shape[0] == U * V:
            H, W = arr.shape[1], arr.shape[2]
            arr = arr.reshape(U, V, H, W)

    if dtype is not None:
        arr = arr.astype(dtype)

    outpath = outdir / (tifpath.stem + ".npy")
    if outpath.exists() and not force:
        print(f"[SKIP] exists: {outpath}")
        return

    try:
        np.save(str(outpath), arr)
        print(f"[OK] Saved: {outpath}  shape={arr.shape} dtype={arr.dtype}")
    except Exception as e:
        print(f"[ERR] Failed to save {outpath}: {e}")


# -----------------------------
# Configuration (edit here)
# -----------------------------
# INPUT: a single .tif file or a directory containing .tif files
INPUT = r"D:\大学课程\大三\交叉——智能计算成像\lab5\tifs\BrainHighSNR_6_6.npy_E_05_Iter_2470.tif"  # file or directory (edit this)
# Output directory for generated .npy files
OUTDIR = r"./npys"
# When INPUT is a directory, this glob pattern is used
PATTERN = "*.tif"
# Whether to search recursively inside INPUT when it's a directory
RECURSIVE = False
# Output dtype (or None to keep original)
OUT_DTYPE = None  # e.g., 'float32'
# Overwrite existing .npy files when True
FORCE_OVERWRITE = False
# Optional reshape: set to (U,V) to reshape (U*V,H,W) -> (U,V,H,W)
UV_SHAPE = None  # e.g., (13,13)


def main():
    inp = Path(INPUT)
    outdir = Path(OUTDIR)

    if inp.is_file():
        process_file(inp, outdir, dtype=OUT_DTYPE, force=FORCE_OVERWRITE, uv_shape=UV_SHAPE)
        return

    if inp.is_dir():
        import glob
        if RECURSIVE:
            pattern = str(inp / "**" / PATTERN)
        else:
            pattern = str(inp / PATTERN)
        files = sorted(glob.glob(pattern, recursive=RECURSIVE))
        if not files:
            print(f"No files found for pattern: {pattern}")
            return
        for f in files:
            process_file(Path(f), outdir, dtype=OUT_DTYPE, force=FORCE_OVERWRITE, uv_shape=UV_SHAPE)
        return

    print(f"Input not found: {inp}")


if __name__ == "__main__":
    main()
