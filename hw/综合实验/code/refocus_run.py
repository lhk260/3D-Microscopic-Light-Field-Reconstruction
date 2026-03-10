import os
import numpy as np
import cv2
from tifffile import imwrite

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def load_lf_npy(path: str):
    lf = np.load(path, mmap_mode="r")
    if lf.ndim == 4:
        U, V, H, W = lf.shape
        assert U * V == 169, f"Expected 13x13 views, got {lf.shape}"
        lf_169 = lf.reshape(U * V, H, W)  # idx = u*V+v (uv order)
        return lf_169, U, V
    elif lf.ndim == 3:
        N, H, W = lf.shape
        if N == 169:
            return lf, 13, 13
        raise ValueError(f"Unexpected shape {lf.shape}")
    else:
        raise ValueError(f"Unexpected ndim {lf.ndim}")

def view_at(lf_169, U, V, u, v, order="uv"):
    if order == "uv":
        return lf_169[u * V + v]
    elif order == "vu":
        return lf_169[v * U + u]
    else:
        raise ValueError(order)

def phase_corr_shift(a, b):
    a32 = a.astype(np.float32)
    b32 = b.astype(np.float32)
    a32 -= a32.mean()
    b32 -= b32.mean()
    (dx, dy), _ = cv2.phaseCorrelate(a32, b32)
    return dx, dy  # b relative to a

def estimate_disp_per_view(lf_169, U, V, order="uv"):
    uc, vc = U // 2, V // 2
    c = view_at(lf_169, U, V, uc, vc, order)
    right = view_at(lf_169, U, V, uc, min(vc + 1, V - 1), order)
    down  = view_at(lf_169, U, V, min(uc + 1, U - 1), vc, order)

    dx_r, dy_r = phase_corr_shift(c, right)
    dx_d, dy_d = phase_corr_shift(c, down)

    # 更稳：用“右邻主要贡献 x、下邻主要贡献 y”的直觉，但若不成立则退化取幅值最大者
    sx = abs(dx_r)
    sy = abs(dy_d)
    if sx < 0.1:
        sx = max(abs(dx_d), abs(dx_r), abs(dy_r), abs(dy_d))
    if sy < 0.1:
        sy = max(abs(dy_d), abs(dy_r), abs(dx_r), abs(dx_d))

    return float(sx), float(sy), (dx_r, dy_r, dx_d, dy_d)

def sharpness_lap(img):
    g = img.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    return float(lap.var())

def normalize_to_u16(img_f32):
    mn, mx = float(img_f32.min()), float(img_f32.max())
    if mx - mn < 1e-6:
        return np.zeros_like(img_f32, dtype=np.uint16)
    vis = (img_f32 - mn) / (mx - mn + 1e-6)
    return np.clip(vis * 65535.0, 0, 65535).astype(np.uint16)

def refocus(
    lf_169, U, V,
    alpha: float,
    sx: float, sy: float,
    order="uv",
    aperture: int = 13,  # 使用多少x多少视角（必须奇数，<=13）
    interp=cv2.INTER_LINEAR,
    borderMode=cv2.BORDER_REFLECT,
    dtype_acc=np.float32,
):
    """
    真正可用版重聚焦：
    du = (u-uc)*(alpha-1)*sx   (sx = px / view)
    dv = (v-vc)*(alpha-1)*sy
    aperture: 只用中心 aperture x aperture 子孔径（减小平均糊）
    输出 float32 (H,W)
    """
    assert aperture % 2 == 1 and 1 <= aperture <= U and 1 <= aperture <= V
    N, H, W = lf_169.shape

    uc = (U - 1) / 2.0
    vc = (V - 1) / 2.0

    half = aperture // 2
    u0 = int(round(uc)) - half
    u1 = int(round(uc)) + half
    v0 = int(round(vc)) - half
    v1 = int(round(vc)) + half

    acc = np.zeros((H, W), dtype=dtype_acc)
    count = 0

    for u in range(u0, u1 + 1):
        for v in range(v0, v1 + 1):
            view = view_at(lf_169, U, V, u, v, order).astype(np.float32, copy=False)

            du = (u - uc) * (alpha - 1.0) * sx
            dv = (v - vc) * (alpha - 1.0) * sy

            M = np.array([[1.0, 0.0, du],
                          [0.0, 1.0, dv]], dtype=np.float32)

            shifted = cv2.warpAffine(
                view, M, dsize=(W, H),
                flags=interp,
                borderMode=borderMode
            )
            acc += shifted
            count += 1

    acc /= float(count)
    return acc

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--lf_npy", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="refocus_out_run")

    # 你的数据最佳在 1.0 附近：默认扫窄范围 + 细步长
    parser.add_argument("--alpha_min", type=float, default=0.97)
    parser.add_argument("--alpha_max", type=float, default=1.03)
    parser.add_argument("--alpha_step", type=float, default=0.005)

    # 子孔径：建议先 7 或 5（更不糊，更容易看差异）
    parser.add_argument("--aperture", type=int, default=7)

    # 若你想手动覆盖（例如放大视差做演示），可用这个
    parser.add_argument("--sx", type=float, default=0.0)
    parser.add_argument("--sy", type=float, default=0.0)

    parser.add_argument("--nearest", action="store_true")
    parser.add_argument("--save_diff", action="store_true", help="save |I(alpha)-I(1.0)|")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    if args.threads > 0:
        cv2.setNumThreads(args.threads)

    ensure_dir(args.out_dir)
    lf_169, U, V = load_lf_npy(args.lf_npy)
    print("Loaded:", lf_169.shape, "U,V=", U, V)

    # 自动判断 order，并估计 sx,sy（px/view）
    sx_uv, sy_uv, dbg_uv = estimate_disp_per_view(lf_169, U, V, "uv")
    sx_vu, sy_vu, dbg_vu = estimate_disp_per_view(lf_169, U, V, "vu")

    score_uv = sx_uv + sy_uv
    score_vu = sx_vu + sy_vu
    if score_vu > score_uv:
        order = "vu"; sx_est, sy_est = sx_vu, sy_vu; dbg = dbg_vu
    else:
        order = "uv"; sx_est, sy_est = sx_uv, sy_uv; dbg = dbg_uv

    print("Order:", order)
    print("Estimated sx,sy(px/view) =", sx_est, sy_est, "dbg(dx_r,dy_r,dx_d,dy_d)=", dbg)

    # 允许手动覆盖
    sx = args.sx if args.sx > 0 else sx_est
    sy = args.sy if args.sy > 0 else sy_est
    print("Using sx,sy =", sx, sy, "aperture =", args.aperture)

    interp = cv2.INTER_NEAREST if args.nearest else cv2.INTER_LINEAR

    # 先算 alpha=1.0 作为基准（差分/对比都用得到）
    base = refocus(lf_169, U, V, 1.0, sx, sy, order=order, aperture=args.aperture, interp=interp)
    base_u16 = normalize_to_u16(base)
    imwrite(os.path.join(args.out_dir, f"refocus_{order}_ap{args.aperture}_a1.000.tif"), base_u16)
    base_sharp = sharpness_lap(base)
    print("alpha=1.000 sharp=", base_sharp)

    # 扫描 alpha
    alphas = []
    a = args.alpha_min
    while a <= args.alpha_max + 1e-12:
        alphas.append(float(a))
        a += args.alpha_step

    results = []
    for a in alphas:
        img = refocus(lf_169, U, V, a, sx, sy, order=order, aperture=args.aperture, interp=interp)
        s = sharpness_lap(img)
        results.append((a, s))

        out_u16 = normalize_to_u16(img)
        imwrite(os.path.join(args.out_dir, f"refocus_{order}_ap{args.aperture}_a{a:.3f}_sharp{s:.2f}.tif"), out_u16)

        if args.save_diff:
            diff = np.abs(img - base)
            diff_u16 = normalize_to_u16(diff)
            imwrite(os.path.join(args.out_dir, f"diff_{order}_ap{args.aperture}_a{a:.3f}.tif"), diff_u16)

        print(f"alpha={a:.3f} sharp={s:.2f}")

    results.sort(key=lambda x: -x[1])
    print("Top sharp alphas:", results[:10])
