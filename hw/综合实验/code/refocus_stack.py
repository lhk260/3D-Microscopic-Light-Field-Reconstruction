import os
import numpy as np
import cv2
from tifffile import imwrite

def ensure_dir(d): os.makedirs(d, exist_ok=True)

def load_lf_npy(path: str):
    lf = np.load(path, mmap_mode="r")
    if lf.ndim == 4:
        U, V, H, W = lf.shape
        lf_169 = lf.reshape(U * V, H, W)  # uv order
        return lf_169, U, V
    elif lf.ndim == 3:
        if lf.shape[0] == 169:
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
    a32 = a.astype(np.float32); b32 = b.astype(np.float32)
    a32 -= a32.mean(); b32 -= b32.mean()
    (dx, dy), _ = cv2.phaseCorrelate(a32, b32)
    return dx, dy

def estimate_disp_per_view(lf_169, U, V, order="uv"):
    uc, vc = U // 2, V // 2
    c = view_at(lf_169, U, V, uc, vc, order)
    right = view_at(lf_169, U, V, uc, min(vc + 1, V - 1), order)
    down  = view_at(lf_169, U, V, min(uc + 1, U - 1), vc, order)

    dx_r, dy_r = phase_corr_shift(c, right)
    dx_d, dy_d = phase_corr_shift(c, down)

    sx = abs(dx_r); sy = abs(dy_d)
    if sx < 0.1: sx = max(abs(dx_d), abs(dy_r), abs(dy_d), abs(dx_r))
    if sy < 0.1: sy = max(abs(dy_d), abs(dy_r), abs(dx_r), abs(dx_d))
    return float(sx), float(sy), (dx_r, dy_r, dx_d, dy_d)

def refocus(lf_169, U, V, alpha, sx, sy, order="uv", aperture=13,
            interp=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT):
    assert aperture % 2 == 1 and 1 <= aperture <= U and 1 <= aperture <= V
    N, H, W = lf_169.shape
    uc = (U - 1) / 2.0
    vc = (V - 1) / 2.0
    half = aperture // 2
    u0 = int(round(uc)) - half; u1 = int(round(uc)) + half
    v0 = int(round(vc)) - half; v1 = int(round(vc)) + half

    acc = np.zeros((H, W), np.float32)
    count = 0
    for u in range(u0, u1 + 1):
        for v in range(v0, v1 + 1):
            view = view_at(lf_169, U, V, u, v, order).astype(np.float32, copy=False)
            du = (u - uc) * (alpha - 1.0) * sx
            dv = (v - vc) * (alpha - 1.0) * sy
            M = np.array([[1.0, 0.0, du],
                          [0.0, 1.0, dv]], np.float32)
            shifted = cv2.warpAffine(view, M, (W, H), flags=interp, borderMode=borderMode)
            acc += shifted
            count += 1

    acc /= float(count)
    return acc

def robust_window(stack, lo=1.0, hi=99.0):
    # 用百分位作为统一显示窗口，避免极端值影响
    vals = stack.reshape(-1)
    vmin = float(np.percentile(vals, lo))
    vmax = float(np.percentile(vals, hi))
    if vmax - vmin < 1e-6:
        vmax = vmin + 1.0
    return vmin, vmax

def to_u16(img, vmin, vmax):
    x = (img - vmin) / (vmax - vmin)
    x = np.clip(x, 0, 1)
    return (x * 65535.0).astype(np.uint16)

def highpass(img, k=31, sigma=7.0):
    # 高通增强：img - blur + offset（用于看“对焦差异”，不是用于定量）
    blur = cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)
    hp = img - blur
    return hp

def focus_map_laplacian(img):
    lap = cv2.Laplacian(img, cv2.CV_32F, ksize=3)
    fm = np.abs(lap)
    fm = cv2.GaussianBlur(fm, (0,0), 1.0)  # 稍微平滑，便于观看
    return fm

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--lf_npy", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="refocus_stack_out")

    # 想看“不同层”就要更宽一些（你数据视差小，所以别太离谱）
    p.add_argument("--alpha_min", type=float, default=0.90)
    p.add_argument("--alpha_max", type=float, default=1.10)
    p.add_argument("--alpha_step", type=float, default=0.01)

    # 关键：用满孔径 13 最容易看出层次
    p.add_argument("--aperture", type=int, default=13)

    # 可选：把 sx,sy 放大一点点（只用于“看效果”）
    # 例如 scale=1.0 用真实几何；scale=2.0 会让层次更明显但偏“夸张演示”
    p.add_argument("--disp_scale", type=float, default=1.0)

    p.add_argument("--nearest", action="store_true")
    p.add_argument("--save_hp", action="store_true", help="save high-pass enhanced images")
    p.add_argument("--save_focusmap", action="store_true", help="save focus maps")
    args = p.parse_args()

    ensure_dir(args.out_dir)
    lf_169, U, V = load_lf_npy(args.lf_npy)
    print("Loaded:", lf_169.shape, "U,V=", U, V)

    sx_uv, sy_uv, dbg_uv = estimate_disp_per_view(lf_169, U, V, "uv")
    sx_vu, sy_vu, dbg_vu = estimate_disp_per_view(lf_169, U, V, "vu")
    if (sx_vu + sy_vu) > (sx_uv + sy_uv):
        order = "vu"; sx, sy = sx_vu, sy_vu; dbg = dbg_vu
    else:
        order = "uv"; sx, sy = sx_uv, sy_uv; dbg = dbg_uv

    sx *= args.disp_scale
    sy *= args.disp_scale

    print("Order:", order)
    print("Estimated sx,sy(px/view) =", sx, sy, "dbg=", dbg)
    print("aperture =", args.aperture, "alpha:", args.alpha_min, "to", args.alpha_max, "step", args.alpha_step)

    interp = cv2.INTER_NEAREST if args.nearest else cv2.INTER_LINEAR

    # 1) 先生成全部 float stack
    alphas = np.arange(args.alpha_min, args.alpha_max + 1e-12, args.alpha_step, dtype=np.float32)
    imgs = []
    for a in alphas:
        img = refocus(lf_169, U, V, float(a), sx, sy, order=order, aperture=args.aperture, interp=interp)
        imgs.append(img)
        print(f"computed alpha={a:.3f}")
    stack = np.stack(imgs, axis=0)  # (K,H,W)

    # 2) 统一显示窗口（所有 alpha 共享）
    vmin, vmax = robust_window(stack, lo=1.0, hi=99.0)
    print("Global display window:", vmin, vmax)

    # 3) 保存统一尺度的 refocus（肉眼可比）
    for a, img in zip(alphas, imgs):
        out = to_u16(img, vmin, vmax)
        imwrite(os.path.join(args.out_dir, f"refocus_{order}_ap{args.aperture}_a{a:.3f}.tif"), out)

        if args.save_hp:
            hp = highpass(img)
            # 高通也用统一窗口（对高通用更窄的百分位）
            hp_stack = highpass(stack.reshape(-1, stack.shape[1], stack.shape[2])[0])  # dummy not used
            # 简化：每张高通单独用百分位窗口（更好看）
            hmin = float(np.percentile(hp, 1.0))
            hmax = float(np.percentile(hp, 99.0))
            imwrite(os.path.join(args.out_dir, f"hi_{order}_ap{args.aperture}_a{a:.3f}.tif"), to_u16(hp, hmin, hmax))

        if args.save_focusmap:
            fm = focus_map_laplacian(img)
            fmin = float(np.percentile(fm, 1.0))
            fmax = float(np.percentile(fm, 99.0))
            imwrite(os.path.join(args.out_dir, f"focus_{order}_ap{args.aperture}_a{a:.3f}.tif"), to_u16(fm, fmin, fmax))

    print("Done. Saved to:", args.out_dir)
