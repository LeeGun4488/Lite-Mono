#!/usr/bin/env python3
import argparse, os, glob, json
from pathlib import Path
import numpy as np
import PIL.Image as pil
import torch
from torchvision import transforms
import matplotlib.cm as cm

import networks
from layers import disp_to_depth


def parse_args():
    ap = argparse.ArgumentParser("Batch infer Lite-Mono predictions to .npy + image + plasma colormap")
    ap.add_argument("--image-dir", required=True, type=Path,
                    help="Input folder containing images")
    ap.add_argument("--out-dir",   required=True, type=Path,
                    help="Output folder to save results")
    ap.add_argument("--load-weights-folder", required=True, type=Path,
                    help="Folder with encoder.pth and depth.pth")
    ap.add_argument("--model", type=str, default="lite-mono-8m",
                    choices=["lite-mono","lite-mono-small","lite-mono-tiny","lite-mono-8m"])
    ap.add_argument("--exts", type=str, default="png,jpg,jpeg",
                    help="Comma-separated image extensions")
    ap.add_argument("--recursive", action="store_true",
                    help="Recurse into subdirectories")
    ap.add_argument("--keep-structure", action="store_true",
                    help="Preserve input subdirectory structure under out-dir (use with --recursive)")
    ap.add_argument("--save-size", choices=["orig","feed"], default="orig",
                    help="Save outputs at original image size or model feed size")
    ap.add_argument("--squeeze", action="store_true", default=True,
                    help="Save npy as (H,W) instead of (1,1,H,W)")
    ap.add_argument("--no-cuda", action="store_true")
    # visualization
    ap.add_argument("--vis-auto", action="store_true",
                    help="Auto-contrast by percentile (ignores outliers)")
    ap.add_argument("--vis-pct", type=float, default=98.0,
                    help="Percentile for auto-contrast (e.g., 98)")
    ap.add_argument("--vis-log", action="store_true",
                    help="Log scaling for visualization (near bright, far dark)")
    # absolute depth mapping
    ap.add_argument("--scale-shift-json", type=Path, default=None,
                    help='JSON with keys: {"use_inverse": bool, "s": float, "t": float}')
    ap.add_argument("--scale", type=float, default=1.0, help="Global scale S")
    ap.add_argument("--shift", type=float, default=0.0, help="Global shift T")
    ap.add_argument("--use-inverse", type=str, choices=["yes","no"], default="yes",
                    help='If "yes": depth_m = S/(disp+eps) + T ; else depth_m = S*disp + T')
    ap.add_argument("--eps", type=float, default=1e-6)
    return ap.parse_args()


def list_images(root: Path, exts, recursive=False):
    patterns = []
    for e in exts:
        if recursive:
            patterns.append(str(root / f"**/*.{e}"))
        else:
            patterns.append(str(root / f"*.{e}"))
    paths = []
    for p in patterns:
        paths.extend(glob.glob(p, recursive=recursive))
    paths = [p for p in paths if not (
        p.endswith("_disp.jpg") or p.endswith("_disp.jpeg") or p.endswith("_disp.png") or p.endswith("_disp.npy")
        or p.endswith("_image.png") or p.endswith("_plasma.png") or p.endswith("_metric_m.npy")
    )]
    return sorted(paths)


def save_plasma_near_bright(depth_m: np.ndarray, out_path: Path, *, auto=True, pct=98.0, log=False):
    """
    depth_m: (H, W) float32 in meters
    Render with 'near = bright' by inverting the normalized depth for visualization.
    """
    a = np.asarray(depth_m, dtype=np.float32)
    m = np.isfinite(a) & (a > 0)
    if not np.any(m):
        pil.fromarray(np.zeros((a.shape[0], a.shape[1], 3), dtype=np.uint8)).save(out_path)
        return

    vals = a[m]
    vmin = float(vals.min())
    vmax = float(np.percentile(vals, pct)) if auto else float(vals.max())
    if vmax <= vmin:
        vmax = vmin + 1e-6

    z = a.copy()
    z[~m] = vmin

    if log:
        z_norm = (np.log((z - vmin) + 1e-6) / np.log((vmax - vmin) + 1e-6))
    else:
        z_norm = (z - vmin) / (vmax - vmin)
    z_norm = np.clip(z_norm, 0.0, 1.0)

    vis = 1.0 - z_norm

    rgb = cm.get_cmap("plasma")(vis)[:, :, :3]  # 0..1
    rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
    pil.fromarray(rgb).save(out_path)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    exts = [e.strip().lower() for e in args.exts.split(",") if e.strip()]


    enc_p = args.load_weights_folder / "encoder.pth"
    dec_p = args.load_weights_folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights at {args.load_weights_folder}"

    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")


    if args.scale_shift_json is not None and args.scale_shift_json.exists():
        cfg = json.load(open(args.scale_shift_json, "r"))
        use_inverse = bool(cfg.get("use_inverse", True))
        S = float(cfg.get("s", 1.0))
        T = float(cfg.get("t", 0.0))
    else:
        use_inverse = (args.use_inverse.lower() == "yes")
        S = float(args.scale)
        T = float(args.shift)
    eps = float(args.eps)


    feed_h = int(encoder_ckpt["height"]); feed_w = int(encoder_ckpt["width"])

    print(f"-> Loading model from {args.load_weights_folder}")
    print("   Loading encoder/decoder...")
    encoder = networks.LiteMono(model=args.model, height=feed_h, width=feed_w)
    enc_sd = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_ckpt.items() if k in enc_sd})
    encoder.to(device).eval()

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    dec_sd = depth_decoder.state_dict()
    depth_decoder.load_state_dict({k: v for k, v in decoder_ckpt.items() if k in dec_sd})
    depth_decoder.to(device).eval()


    img_paths = list_images(args.image_dir, exts, recursive=args.recursive)
    print(f"-> Found {len(img_paths)} images under {args.image_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    to_tensor = transforms.ToTensor()

    with torch.no_grad():
        for i, p in enumerate(img_paths, 1):
            p = Path(p)
            im = pil.open(p).convert("RGB")
            W0, H0 = im.size

            im_feed = im.resize((feed_w, feed_h), pil.LANCZOS)
            x = to_tensor(im_feed).unsqueeze(0).to(device)


            feats = encoder(x)
            outs  = depth_decoder(feats)
            
            scales = sorted([k[1] for k in outs.keys()
                             if isinstance(k, tuple) and len(k) == 2 and k[0] == "disp"])
            print(f"[{i}/{len(img_paths)}] file='{p.name}'  feed(HxW)=({feed_h},{feed_w})  orig(HxW)=({H0},{W0})")
            for s in scales:
                t = outs[('disp', s)]
                print(f"    disp[{s}] shape: {tuple(t.shape)}  (HxW={t.shape[-2]}x{t.shape[-1]})")
            
            disp  = outs[("disp", 0)]
            scaled_disp, depth_rel = disp_to_depth(disp, 0.1, 80.0)

            if args.save_size == "orig":
                scaled_disp = torch.nn.functional.interpolate(
                    scaled_disp, (H0, W0), mode="bilinear", align_corners=False)
                depth_rel = torch.nn.functional.interpolate(
                    depth_rel, (H0, W0), mode="bilinear", align_corners=False)
                img_to_save = im
            else:
                img_to_save = im_feed


            disp_arr = scaled_disp.detach().cpu().numpy()  # (1,1,H,W)
            if args.squeeze:
                disp_arr = np.squeeze(disp_arr).astype(np.float32)  # (H,W)


            if use_inverse:
                metric_m = S / (disp_arr + eps) + T
            else:
                metric_m = S * disp_arr + T
            metric_m = metric_m.astype(np.float32)


            if args.keep_structure and args.recursive:
                rel = p.relative_to(args.image_dir)
                out_dir = args.out_dir / rel.parent
                name = rel.stem
            else:
                out_dir = args.out_dir
                name = p.stem
            out_dir.mkdir(parents=True, exist_ok=True)


            np.save(out_dir / f"{name}_disp.npy", disp_arr)               # scaled disparity
            np.save(out_dir / f"{name}_metric_m.npy", metric_m)           # meters
            img_to_save.save(out_dir / f"{name}_image.png")               # reference image
            save_plasma_near_bright(metric_m, out_dir / f"{name}_plasma.png",
                                    auto=args.vis_auto, pct=args.vis_pct, log=args.vis_log)


            if (i % 50 == 0) or (i == len(img_paths)):
                print(f"   {i}/{len(img_paths)} -> {out_dir / (name+'_metric_m.npy')}")

    print("-> Done.")


if __name__ == "__main__":
    main()
