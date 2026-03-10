import h5py
import numpy as np
import tifffile as tiff
import os

# ---------- 1. 读取 PSF ----------
with h5py.File("IdealLF_3Dpsf_M7.85_NA0.5_zmin-0.00029999_zmax0.00030001_zspacing1e-05.mat", "r") as f:
    psf = f["psf"][:]   # shape (61,13,13,221,221)

print("Original PSF shape:", psf.shape)

Z, U, V, Hp, Wp = psf.shape
assert U == 13 and V == 13

# ---------- 2. reshape 成 (169,Z,Hp,Wp) ----------
psf_169 = psf.reshape(Z, U*V, Hp, Wp).transpose(1,0,2,3)
print("Reshaped PSF:", psf_169.shape)

# ---------- 3. 归一化（非常重要） ----------
psf_sum = psf_169.sum(axis=(1,2,3), keepdims=True)
psf_169 = psf_169 / (psf_sum + 1e-12)

# ---------- 4. 保存为每视角一个 tif ----------
os.makedirs("PSF_169", exist_ok=True)

for i in range(169):
    tiff.imwrite(
        f"PSF_169/psf_{i+1:03d}.tif",
        psf_169[i].astype(np.float32)
    )

print("PSF saved to PSF_169/")
