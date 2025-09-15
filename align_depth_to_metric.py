#!/usr/bin/env python3
import argparse, os
import numpy as np
from pathlib import Path
from PIL import Image

# Optional backends for color map
_HAS_CV2 = False
try:
    import cv2
    _HAS_CV2 = True
except Exception:
    pass

_HAS_MPL = False
try:
    import matplotlib.cm as cm
    _HAS_MPL = True
except Exception:
    pass


def _to_hw(arr: np.ndarray) -> np.ndarray:
    """
    입력을 (H, W) 단일 채널로 정규화:
    - 허용: (H,W), (H,W,1), (1,H,W), (C,H,W), (H,W,C), (1,1,H,W), (B,1,H,W)
    - 채널>1이면 첫 채널만 사용 (depth는 단일 채널 가정)
    """
    a = np.asarray(arr)
    a = np.squeeze(a)
    if a.ndim == 1:
        raise ValueError(f"Expected 2D/3D array for depth, got 1D after squeeze: shape={arr.shape}")
    if a.ndim == 3:
        # HWC
        if a.shape[2] in (1, 3, 4) and a.shape[0] > 8 and a.shape[1] > 8:
            a = a[..., 0]
        # CHW
        elif a.shape[0] in (1, 3, 4) and a.shape[1] > 8 and a.shape[2] > 8:
            a = a[0, ...]
        else:
            raise ValueError(f"Unrecognized 3D layout for depth: shape={a.shape}")
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array after normalization, got shape={a.shape}")
    return a.astype(np.float32)


def _resize_to(img: np.ndarray, hw: tuple[int, int], is_mask: bool = False) -> np.ndarray:
    """img를 (H,W)로 리사이즈. depth/연속값은 bilinear, mask는 nearest."""
    H, W = hw
    if img.shape == (H, W):
        return img
    if _HAS_CV2:
        interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        return cv2.resize(img, (W, H), interpolation=interp)
    pil = Image.fromarray(img)
    pil = pil.resize((W, H), resample=Image.NEAREST if is_mask else Image.BILINEAR)
    return np.array(pil)


def _corr(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    aa = a[m].ravel().astype(np.float64)
    bb = b[m].ravel().astype(np.float64)
    if aa.size == 0:
        return 0.0
    aa = (aa - aa.mean()) / (aa.std() + 1e-9)
    bb = (bb - bb.mean()) / (bb.std() + 1e-9)
    return float((aa * bb).mean())


def fit_scale_shift(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    xv = x[m].ravel().astype(np.float64)
    yv = y[m].ravel().astype(np.float64)
    if xv.size == 0:
        return 1.0, 0.0
    A11 = (xv * xv).sum() + 1e-9
    A12 = xv.sum()
    A22 = float(xv.size)
    b1 = (xv * yv).sum()
    b2 = yv.sum()
    det = A11 * A22 - A12 * A12 + 1e-9
    s = (A22 * b1 - A12 * b2) / det
    t = (-A12 * b1 + A11 * b2) / det
    return float(s), float(t)


def save_plasma(depth_m: np.ndarray, valid: np.ndarray, out_path: Path,
                clip_max=80.0, auto=True, pct=98.0, log=False):
    eps = 1e-6
    m = valid & np.isfinite(depth_m) & (depth_m > 0)
    if not np.any(m):
        Image.fromarray(np.zeros((*depth_m.shape, 3), dtype=np.uint8)).save(out_path)
        return
    vals = depth_m[m]
    vmax = float(np.percentile(vals, pct)) if auto else float(clip_max)
    vmax = max(vmax, eps)

    z = depth_m.copy()
    z[~m] = vmax
    if log:
        vis = 1.0 - (np.log(z + eps) / np.log(vmax + eps))
    else:
        vis = 1.0 - (z / vmax)
    vis = np.clip(vis, 0.0, 1.0)
    vis[~m] = 0.0

    if _HAS_CV2:
        u8 = (vis * 255.0 + 0.5).astype(np.uint8)
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_PLASMA)
        rgb = bgr[:, :, ::-1]
        Image.fromarray(rgb).save(out_path)
    elif _HAS_MPL:
        rgb = cm.get_cmap('plasma')(vis)[:, :, :3]
        rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(rgb).save(out_path)
    else:
        u8 = (vis * 255.0 + 0.5).astype(np.uint8)
        gray3 = np.stack([u8, u8, u8], axis=-1)
        Image.fromarray(gray3).save(out_path)


def main():
    ap = argparse.ArgumentParser(description="Align mono depth to metric depth using GT (Cityscapes).")
    ap.add_argument("--pred", required=True, type=Path, help="Lite-Mono prediction .npy (BCHW/HW)")
    ap.add_argument("--gt",   required=True, type=Path, help="GT metric depth .npy (H,W) in meters")
    ap.add_argument("--out-prefix", type=Path, default=None,
                    help="Output prefix (defaults to CWD/<pred-basename-without-ext>)")
    ap.add_argument("--ref-image", type=Path, default=None,
                    help="Reference RGB path; outputs will be resized to this image size")
    ap.add_argument("--mode", choices=["median", "scaleshift"], default="median", help="Alignment mode")
    ap.add_argument("--inverse", choices=["auto", "yes", "no"], default="auto", help="Use 1/pred?")
    ap.add_argument("--min-depth", type=float, default=0.1)
    ap.add_argument("--max-depth", type=float, default=80.0)
    ap.add_argument("--vis-auto", action="store_true", help="Auto contrast by percentile for visualization")
    ap.add_argument("--vis-pct", type=float, default=98.0)
    ap.add_argument("--vis-log", action="store_true")
    args = ap.parse_args()

    # Load
    pred = np.load(args.pred)
    gt = np.load(args.gt)
    pred = _to_hw(pred)
    gt   = _to_hw(gt)

    # Align GT to pred size for fitting
    if gt.shape != pred.shape:
        gt = _resize_to(gt, pred.shape, is_mask=False)

    valid_gt = np.isfinite(gt) & (gt > 0) & (gt >= args.min_depth) & (gt <= args.max_depth)

    # Decide inverse
    if args.inverse == "auto":
        c_dir = _corr(pred, gt, valid_gt)
        c_inv = _corr(1.0 / (pred + 1e-6), gt, valid_gt)
        use_inverse = (abs(c_inv) > abs(c_dir))
    else:
        use_inverse = (args.inverse == "yes")

    x = (1.0 / (pred + 1e-6)) if use_inverse else pred

    # Fit scaling
    if args.mode == "median":
        s = np.median(gt[valid_gt] / np.maximum(x[valid_gt], 1e-6)) if valid_gt.any() else 1.0
        t = 0.0
        d_metric = s * x
    else:
        lo, hi = np.percentile(x[valid_gt], [2, 98]) if valid_gt.any() else (0, 1)
        mask2 = valid_gt & (x >= lo) & (x <= hi)
        s, t = fit_scale_shift(x, gt, mask2)
        d_metric = s * x + t

    # If a reference image is provided, resize outputs to its size
    if args.ref_image is not None:
        with Image.open(args.ref_image) as im:
            W_ref, H_ref = im.size
        d_metric = _resize_to(d_metric, (H_ref, W_ref), is_mask=False)

    # Build output prefix in CWD by default
    if args.out_prefix is None:
        base = Path(args.pred).stem  # e.g., frankfurt_..._disp
        out_prefix = Path.cwd() / base
    else:
        out_prefix = Path(args.out_prefix)

    # Save outputs in current working directory (or given prefix)
    np.save(str(out_prefix) + "_metric_m.npy", d_metric.astype(np.float32))
    save_plasma(d_metric, np.isfinite(d_metric) & (d_metric > 0),
                Path(str(out_prefix) + "_metric_vis.png"),
                clip_max=args.max_depth, auto=args.vis_auto, pct=args.vis_pct, log=args.vis_log)

    # Report
    valid = np.isfinite(d_metric) & (d_metric > 0)
    if valid.any():
        mn = float(np.nanmin(d_metric[valid])); mx = float(np.nanmax(d_metric[valid]))
    else:
        mn = float(np.nanmin(d_metric)); mx = float(np.nanmax(d_metric))
    print("=== Metric alignment done ===")
    print(f"use_inverse: {use_inverse}  mode: {args.mode}")
    print(f"scale s: {s:.6f}  shift t: {t:.6f}")
    print(f"metric depth range: [{mn:.3f}, {mx:.3f}] m")
    print(f"saved: {out_prefix}_metric_m.npy")
    print(f"saved: {out_prefix}_metric_vis.png")


if __name__ == "__main__":
    main()
