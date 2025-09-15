#!/usr/bin/env python3
import argparse, os, glob
from pathlib import Path
import numpy as np
import PIL.Image as pil
import torch
from torchvision import transforms

import networks
from layers import disp_to_depth  # 동일 저장소 함수 사용

def parse_args():
    ap = argparse.ArgumentParser("Batch infer Lite-Mono predictions to .npy")
    ap.add_argument("--image-dir", required=True, type=Path,
                    help="Input folder containing images")
    ap.add_argument("--out-dir",   required=True, type=Path,
                    help="Output folder to save .npy")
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
                    help="Save npy at original image size or model feed size")
    ap.add_argument("--squeeze", action="store_true", default=True,
                    help="Save npy as (H,W) instead of (1,1,H,W)")
    ap.add_argument("--no-cuda", action="store_true")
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
    # 간단 필터: 이미 만든 *_disp.* 파일은 스킵
    paths = [p for p in paths if not (p.endswith("_disp.jpg") or p.endswith("_disp.jpeg") or p.endswith("_disp.png") or p.endswith("_disp.npy"))]
    return sorted(paths)

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    exts = [e.strip().lower() for e in args.exts.split(",") if e.strip()]

    # ── Load model (same logic as test_simple.py)
    enc_p = args.load_weights_folder / "encoder.pth"
    dec_p = args.load_weights_folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights at {args.load_weights_folder}"

    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")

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

    # ── Collect images
    img_paths = list_images(args.image_dir, exts, recursive=args.recursive)
    print(f"-> Found {len(img_paths)} images under {args.image_dir}")

    # ── Run
    args.out_dir.mkdir(parents=True, exist_ok=True)
    to_tensor = transforms.ToTensor()

    with torch.no_grad():
        for i, p in enumerate(img_paths, 1):
            p = Path(p)
            # Load image
            im = pil.open(p).convert("RGB")
            W0, H0 = im.size

            im_feed = im.resize((feed_w, feed_h), pil.LANCZOS)
            x = to_tensor(im_feed).unsqueeze(0).to(device)

            # forward
            feats = encoder(x)
            outs  = depth_decoder(feats)
            disp  = outs[("disp", 0)]  # (1,1,feed_h,feed_w)

            # scale to (0.1, 100) scheme as in test_simple
            scaled_disp, _ = disp_to_depth(disp, 0.1, 100.0)  # same as test_simple.py

            # choose save size
            if args.save_size == "orig":
                scaled_disp = torch.nn.functional.interpolate(
                    scaled_disp, (H0, W0), mode="bilinear", align_corners=False)

            arr = scaled_disp.detach().cpu().numpy()  # (1,1,H,W) or (1,1,feed_h,feed_w)
            if args.squeeze:
                arr = np.squeeze(arr)  # -> (H, W)

            # output path
            if args.keep_structure and args.recursive:
                rel = p.relative_to(args.image_dir).with_suffix("")  # preserve subdirs
                out_path = args.out_dir / rel.parent
                out_path.mkdir(parents=True, exist_ok=True)
                name = rel.name
            else:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                name = p.stem
                out_path = args.out_dir

            npy_path = out_path / f"{name}_disp.npy"
            np.save(npy_path, arr)

            if i % 50 == 0 or i == len(img_paths):
                print(f"   {i}/{len(img_paths)} saved  ->  {npy_path}")

    print("-> Done.")

if __name__ == "__main__":
    main()
