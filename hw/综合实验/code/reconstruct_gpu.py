import torch
import cv2, numpy as np
import tqdm
import tifffile as tiff
import sys
import argparse
from pathlib import Path

# 默认参数（可通过CLI覆盖）
DEFAULTS = dict(
    crop_x=300,
    crop_y=350,
    crop_w=300,
    crop_h=300,
    iter=15,
    upsample=13/3,
    center_w=0.1,
    border_w=0.01,
    v_start=4,
    v_end=9,   # 末端不包含
    u_start=4,
    u_end=9,   # 末端不包含
    tv_lambda=0.0005,
    conv_mode='whole',  # 'whole' | 'per_layer'
    save_iters=False,
    out_dir='iter',
    psf_path='PSF.npy',
    input_tiff='cat_001.tif',
    U=13,
    V=13,
    checkpoint=None
)

torch.set_grad_enabled(False)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 新增：TV正则化函数 ---
def apply_tv_regularization(img, lmbda):
    """
    对3D数据应用TV正则化修正项
    公式: img = img * (1 / (1 - lmbda * div(grad/|grad|)))
    """
    if lmbda <= 0:
        return img
    
    # 计算梯度 (Forward difference)
    dz = torch.diff(img, dim=0, append=img[-1:])
    dy = torch.diff(img, dim=1, append=img[:, -1:])
    dx = torch.diff(img, dim=2, append=img[:, :, -1:])
    
    # 计算梯度模长
    norm = torch.sqrt(dz**2 + dy**2 + dx**2 + 1e-12)
    
    # 归一化梯度
    uz = dz / norm
    uy = dy / norm
    ux = dx / norm
    
    # 计算散度 (Backward difference)
    div = (uz - torch.roll(uz, 1, dims=0)) + \
          (uy - torch.roll(uy, 1, dims=1)) + \
          (ux - torch.roll(ux, 1, dims=2))
    
    # 更新并返回
    return img * (1.0 / (1.0 - lmbda * div))

def fftconvolve_gpu(a, b, mode):
    # Expect `a` and `b` to be torch tensors. Compute convolution via FFT
    # and return result with the same shape as `a` (matching
    # scipy.signal.fftconvolve(a, b, 'same')). Works for N-D tensors.
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        raise TypeError('fftconvolve_gpu expects torch tensors for a and b')

    # 设备按输入a的device
    device = a.device

    # Use float32 as default for FFT to save memory unless inputs are double
    dtype = torch.float32 if a.dtype == torch.float32 or a.dtype == torch.float16 else a.dtype

    # Convert integer tensors to float
    if not a.is_floating_point():
        a = a.to(torch.get_default_dtype())
    if not b.is_floating_point():
        b = b.to(torch.get_default_dtype())

    a = a.to(device)
    b = b.to(device)

    # Align dimensions by prepending ones to smaller-rank tensor
    ndim = max(a.dim(), b.dim())
    if a.dim() < ndim:
        a = a.reshape((1,) * (ndim - a.dim()) + a.shape)
    if b.dim() < ndim:
        b = b.reshape((1,) * (ndim - b.dim()) + b.shape)

    a_shape = list(a.shape)
    b_shape = list(b.shape)

    # Full convolution output shape
    out_shape = [a_shape[i] + b_shape[i] - 1 for i in range(ndim)]

    # Prepare padded tensors
    a_pad = torch.zeros(out_shape, device=device, dtype=a.dtype)
    b_pad = torch.zeros(out_shape, device=device, dtype=b.dtype)

    a_slices = tuple(slice(0, s) for s in a_shape)
    b_slices = tuple(slice(0, s) for s in b_shape)
    a_pad[a_slices] = a
    b_pad[b_slices] = b

    # FFT-based convolution: FFT -> multiply -> IFFT
    A = torch.fft.fftn(a_pad)
    B = torch.fft.fftn(b_pad)
    C = A * B
    conv_full = torch.fft.ifftn(C).real

    # 'same' mode: output has same shape as first argument `a` (before any
    # prepended singleton dims). Compute start indices based on b_shape.
    starts = [ (b_shape[i] - 1) // 2 for i in range(ndim) ]
    end_slices = tuple(slice(starts[i], starts[i] + a_shape[i]) for i in range(ndim))
    conv_same = conv_full[end_slices]

    # If original `a` had fewer dims, squeeze leading singleton dimensions
    # so caller sees expected shape. But keep as tensor on same device.
    # Convert back to original dtype if necessary
    return conv_same.to(device, dtype=a.dtype)

def conv3d(img, psf, mode='whole'):
    """3D卷积：支持整卷积或逐层卷积。输入张量已在同一device。"""
    if mode == 'whole':
        return fftconvolve_gpu(img, psf, 'same')
    if mode == 'per_layer':
        conv = torch.zeros_like(img)
        for z in range(img.shape[0]):
            conv[z] = fftconvolve_gpu(img[z], psf[z], 'same')
        return conv
    raise ValueError(f'Unsupported conv mode: {mode}')

def interp_xy(wigner, upsample):
    V, U, Y, X = wigner.shape
    result = np.zeros((
        V, U, 
        int(Y * upsample), 
        int(X * upsample)
    ))
    for v in tqdm.tqdm(range(V), desc='Upsample'):
        for u in range(U):
            result[v, u] = cv2.resize(
                wigner[v, u], None, fx=upsample, fy=upsample, interpolation=cv2.INTER_CUBIC)
    return result

def robust_normalize(img, contrast, gamma):
    maxVal = img.max() * contrast
    img[img > maxVal] = maxVal
    img = img / (maxVal + 1e-8)
    img = img ** gamma
    return img.float()

def load_psf(psf_path, device):
    psf = np.load(psf_path)  # [Z, V, U, Y, X]
    psf = torch.from_numpy(psf).float().to(device)
    return psf

def load_stack_tiff(tiff_path, U, V):
    image = tiff.imread(tiff_path)
    image = image.reshape(V, U, *image.shape[1:])  # 注意原代码为13x13，顺序(V,U)
    return image

def preprocess_image(image, upsample, crop, psf, center_w, border_w):
    """裁剪、上采样、背景扣除、归一化、padding与omega权重生成。"""
    pad_h = psf.shape[3] // 2
    pad_w = psf.shape[4] // 2

    image = image[
        :,
        :,
        crop['y']:crop['y']+crop['h'],
        crop['x']:crop['x']+crop['w']
    ]
    image = interp_xy(image, upsample)
    image = np.float32(image)

    bgVal = image.mean() * 0.8
    image = np.clip(image - bgVal, 0, None)
    image = image / (image.max() + 1e-6)

    omega = np.ones(image.shape[2:]) * center_w
    image = np.pad(image, (
        (0, 0),
        (0, 0),
        (pad_h, pad_h),
        (pad_w, pad_w)
    ), mode='reflect')
    omega = np.pad(omega, ((pad_h, pad_h), (pad_w, pad_w)), constant_values=border_w)

    return image, omega, pad_h, pad_w

def ensure_dir(d):
    Path(d).mkdir(parents=True, exist_ok=True)

def deconvolve(psf, image, omega, ranges, iters, tv_lambda, conv_mode, device, save_iters=False, out_dir='iter', checkpoint=None):
    """执行RL解卷积（带可选TV），返回体数据guess。"""
    V_RANGE = range(ranges['v_start'], ranges['v_end'])
    U_RANGE = range(ranges['u_start'], ranges['u_end'])

    image_t = torch.from_numpy(image).float().to(device)
    omega_t = torch.from_numpy(omega).float().to(device)

    Z = psf.shape[0]
    H, W = image_t.shape[2:]

    if checkpoint:
        guess = torch.load(checkpoint, map_location=device)
        print('Using checkpoint:', checkpoint)
    else:
        mean_xy = image_t.mean(dim=(0, 1))  # (H,W)
        guess = torch.ones((Z//2+1, H, W), device=device) * mean_xy[None]

    if save_iters:
        ensure_dir(out_dir)

    for i in range(iters):
        for v in V_RANGE:
            for u in tqdm.tqdm(U_RANGE, desc=f'Deconvolve {i}-{v}'):
                psf_here = psf[:, v, u].to(device)
                conv = conv3d(guess, psf_here, mode=conv_mode)
                error = image_t[None, u, v] / conv
                psf_conj = torch.flip(psf_here, (0, 1, 2))
                error = conv3d(error, psf_conj, mode=conv_mode)
                guess = (1-omega_t) * guess + omega_t * guess * error
                if tv_lambda and tv_lambda > 0:
                    guess = apply_tv_regularization(guess, tv_lambda)
                # 数值稳健性
                guess[torch.isnan(guess)] = 0
                floor = guess.max() * 1e-5
                guess[guess < floor] = floor
                
            # 每个v完成后释放临时变量的引用（Python自动处理）

        if save_iters:
            guess_norm = robust_normalize(guess, 0.999, 0.6)
            tiff.imwrite(str(Path(out_dir) / f'guess-{i}.tiff'), guess_norm.cpu().numpy())

    return guess

def parse_args():
    p = argparse.ArgumentParser(description='Light-field 3D RL deconvolution (GPU)')
    p.add_argument('--psf', type=str, default=DEFAULTS['psf_path'])
    p.add_argument('--tiff', type=str, default=DEFAULTS['input_tiff'])
    p.add_argument('--U', type=int, default=DEFAULTS['U'])
    p.add_argument('--V', type=int, default=DEFAULTS['V'])
    p.add_argument('--crop_x', type=int, default=DEFAULTS['crop_x'])
    p.add_argument('--crop_y', type=int, default=DEFAULTS['crop_y'])
    p.add_argument('--crop_w', type=int, default=DEFAULTS['crop_w'])
    p.add_argument('--crop_h', type=int, default=DEFAULTS['crop_h'])
    p.add_argument('--iter', type=int, default=DEFAULTS['iter'])
    p.add_argument('--upsample', type=float, default=DEFAULTS['upsample'])
    p.add_argument('--center_w', type=float, default=DEFAULTS['center_w'])
    p.add_argument('--border_w', type=float, default=DEFAULTS['border_w'])
    p.add_argument('--v_start', type=int, default=DEFAULTS['v_start'])
    p.add_argument('--v_end', type=int, default=DEFAULTS['v_end'])
    p.add_argument('--u_start', type=int, default=DEFAULTS['u_start'])
    p.add_argument('--u_end', type=int, default=DEFAULTS['u_end'])
    p.add_argument('--tv_lambda', type=float, default=DEFAULTS['tv_lambda'])
    p.add_argument('--conv_mode', type=str, choices=['whole','per_layer'], default=DEFAULTS['conv_mode'])
    p.add_argument('--save_iters', action='store_true', default=DEFAULTS['save_iters'])
    p.add_argument('--out_dir', type=str, default=DEFAULTS['out_dir'])
    p.add_argument('--checkpoint', type=str, default=DEFAULTS['checkpoint'])
    return p.parse_args()

def main():
    args = parse_args()
    device = get_device()
    print('[INFO] device:', device)

    # 载入PSF与图像栈
    psf = load_psf(args.psf, device)
    image = load_stack_tiff(args.tiff, args.U, args.V)

    crop = dict(x=args.crop_x, y=args.crop_y, w=args.crop_w, h=args.crop_h)
    image, omega, pad_h, pad_w = preprocess_image(image, args.upsample, crop, psf, args.center_w, args.border_w)

    ranges = dict(v_start=args.v_start, v_end=args.v_end, u_start=args.u_start, u_end=args.u_end)
    guess = deconvolve(
        psf=psf,
        image=image,
        omega=omega,
        ranges=ranges,
        iters=args.iter,
        tv_lambda=args.tv_lambda,
        conv_mode=args.conv_mode,
        device=device,
        save_iters=args.save_iters,
        out_dir=args.out_dir,
        checkpoint=args.checkpoint
    )

    # 去padding并保存最终体
    guess = guess[:, pad_h:-pad_h, pad_w:-pad_w]
    guess_norm = robust_normalize(guess, 0.999, 0.6)
    tiff.imwrite('reconstruct.tiff', guess_norm.cpu().numpy())

if __name__ == '__main__':
    main()