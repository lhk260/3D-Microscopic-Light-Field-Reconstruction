import numpy as np
import tifffile as tiff
import h5py
import os

# =========================
# 路径配置（按需改）
# =========================
LF_NPY_PATH = "BrainHighSNR_20X_S1_C2_1.npy"          # (13,13,1317,1728)
PSF_MAT_PATH = "IdealLF_3Dpsf_M7.85_NA0.5_zmin-0.00029999_zmax0.00030001_zspacing1e-05.mat"   # psf: (61,13,13,221,221)

OUT_LF_DIR = "LF_25"
OUT_PSF_DIR = "PSF_25"

os.makedirs(OUT_LF_DIR, exist_ok=True)
os.makedirs(OUT_PSF_DIR, exist_ok=True)

# =========================
# Step 1: 处理 LF
# =========================
lf = np.load(LF_NPY_PATH)   # (13,13,H,W)
print("Original LF shape:", lf.shape)

U, V, H, W = lf.shape
assert U == 13 and V == 13, "LF must be 13x13 views"

# ---- 中心 5x5 视角索引 ----
center = 6
idx_uv = [(u, v) for u in range(center-2, center+3)
                  for v in range(center-2, center+3)]

# 按 row-major 展平
lf_25 = np.stack([lf[u, v] for (u, v) in idx_uv], axis=0)
print("LF after 5x5 select:", lf_25.shape)  # (25,H,W)

# ---- 裁剪到 16 的倍数 ----
H2 = (H // 16) * 16   # 1312
W2 = (W // 16) * 16   # 1728

lf_25 = lf_25[:, :H2, :W2]
print("LF after crop:", lf_25.shape)

# ---- 保存 ----
tiff.imwrite(
    os.path.join(OUT_LF_DIR, "LF_25views.tif"),
    lf_25.astype(np.float32)
)

print("Saved LF ->", os.path.join(OUT_LF_DIR, "LF_25views.tif"))

# =========================
# Step 2: 处理 PSF
# =========================
with h5py.File(PSF_MAT_PATH, "r") as f:
    psf = f["psf"][:]   # (61,13,13,221,221)

print("Original PSF shape:", psf.shape)

Z, U, V, Hp, Wp = psf.shape
assert U == 13 and V == 13, "PSF must be 13x13 views"

# ---- 同样裁中心 5x5 ----
psf_25 = np.stack(
    [psf[:, u, v] for (u, v) in idx_uv],
    axis=0
)   # (25, Z, Hp, Wp)

print("PSF after 5x5 select:", psf_25.shape)

# ---- PSF 归一化（非常重要）----
psf_sum = psf_25.sum(axis=(1,2,3), keepdims=True)
psf_25 = psf_25 / (psf_sum + 1e-12)

# ---- 保存每个视角一个 tif ----
for i in range(25):
    tiff.imwrite(
        os.path.join(OUT_PSF_DIR, f"psf_{i+1:03d}.tif"),
        psf_25[i].astype(np.float32)
    )

print("Saved PSF ->", OUT_PSF_DIR)

print("=== DONE: center 5x5 LF & PSF prepared ===")
