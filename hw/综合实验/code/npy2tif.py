#!/usr/bin/env python3
"""npy2tif.py

将 .npy 文件转换为 .tif（支持单文件或目录批量）。

用法示例：
  python npy2tif.py input.npy
  python npy2tif.py /path/to/npy_folder --outdir ./tifs --pattern "*.npy" --recursive

行为：
 - 如果输入是文件，输出同名 .tif 到输出目录（默认当前目录）。
 - 如果输入是目录，会匹配指定模式并批量转换。
 - 支持将 4D 数组 (U,V,H,W) 展平为 (U*V,H,W) 的 tiff 堆栈。
"""

from pathlib import Path
import numpy as np
import tifffile as tiff


def process_file(npypath: Path, outdir: Path, dtype: str | None = None, force: bool = False):
	if not npypath.exists():
		print(f"[WARN] not found: {npypath}")
		return
	outdir.mkdir(parents=True, exist_ok=True)
	arr = np.load(str(npypath))

	# If 4D (U,V,H,W) -> reshape to (U*V, H, W)
	if arr.ndim == 4:
		U, V, H, W = arr.shape
		arr = arr.reshape(U * V, H, W)

	# cast dtype if requested
	if dtype is not None:
		arr = arr.astype(dtype)

	outpath = outdir / (npypath.stem + ".tif")
	if outpath.exists() and not force:
		print(f"[SKIP] exists: {outpath}")
		return

	# Write: tifffile will write 2D or 3D stacks correctly
	try:
		tiff.imwrite(str(outpath), arr.astype(np.float32))
		print(f"[OK] Saved: {outpath}  shape={arr.shape} dtype={arr.dtype}")
	except Exception as e:
		print(f"[ERR] Failed to write {outpath}: {e}")


# -----------------------------
# Configuration (edit here)
# -----------------------------
# INPUT: a single .npy file or a directory containing .npy files
INPUT = r"D:\大学课程\大三\交叉——智能计算成像\lab5\BrainLowSNR_20X_S1_C2_6_6.npy"  # file or directory
# Output directory for generated .tif files
OUTDIR = r"./tifs"
# When INPUT is a directory, this glob pattern is used
PATTERN = "*.npy"
# Whether to search recursively inside INPUT when it's a directory
RECURSIVE = False
# Output dtype (or None to keep as float32)
OUT_DTYPE = "float32"  # options: "float32","float64","uint16","uint8"
# Overwrite existing .tif files when True
FORCE_OVERWRITE = False


def main():
	inp = Path(INPUT)
	outdir = Path(OUTDIR)

	if inp.is_file():
		process_file(inp, outdir, dtype=OUT_DTYPE, force=FORCE_OVERWRITE)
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
			process_file(Path(f), outdir, dtype=OUT_DTYPE, force=FORCE_OVERWRITE)
		return

	print(f"Input not found: {inp}")


if __name__ == "__main__":
	main()
