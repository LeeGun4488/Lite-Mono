#!/usr/bin/env python3
# train_litemono_head.py
from __future__ import annotations, absolute_import, division, print_function

import os, sys, argparse
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import PIL.Image as pil

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import networks
from layers import disp_to_depth


# ----------------- Dataset -----------------
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def _load_image_rgb(p: Path) -> pil.Image.Image:
    return pil.open(p).convert("RGB")

def _load_depth_npy(p: Path) -> np.ndarray:
    # (H,W) float32
    d = np.load(str(p))
    return d.astype(np.float32)

def _pil_resize_float(arr_hw: np.ndarray, size_hw: Tuple[int,int]) -> np.ndarray:
    # arr: (H,W) float32 → PIL → resize(BILINEAR) → np.float32
    im = pil.fromarray(arr_hw)
    im = im.resize((size_hw[1], size_hw[0]), resample=pil.BILINEAR)
    return np.array(im).astype(np.float32)

class PairFolder(Dataset):
    def __init__(self,
                 image_dir: Path,
                 depth_dir: Path,
                 feed_hw: Tuple[int,int],
                 depth_suffix: str = "_metric_m.npy",
                 gt_type: str = "metric",   # "metric" or "disp"
                 exts: Optional[List[str]] = None):
        """
        image_dir: RGB image folder
        depth_dir: matching depth npy folder
        feed_hw: (Hf, Wf) model input size
        depth_suffix: depth file = <image_stem><suffix>.npy (fallback: <stem>.npy)
        gt_type: 'metric' for meter GT, 'disp' for scaled disparity GT
        """
        self.image_dir = Path(image_dir)
        self.depth_dir = Path(depth_dir)
        self.feed_h, self.feed_w = feed_hw
        self.depth_suffix = depth_suffix
        self.gt_type = gt_type
        self.exts = [e.lower() for e in (exts or ["png","jpg","jpeg"])]

        self.samples = []
        for e in self.exts:
            for p in sorted(self.image_dir.glob(f"*.{e}")):
                stem = p.stem
                dpath = self.depth_dir / f"{stem}{depth_suffix}"
                if dpath.exists():
                    self.samples.append((p, dpath))
                else:
                    # fallback: same stem.npy
                    dpath2 = self.depth_dir / f"{stem}.npy"
                    if dpath2.exists():
                        self.samples.append((p, dpath2))
        if not self.samples:
            raise RuntimeError(
                f"No matched (image, depth) pairs found under:\n  {image_dir}\n  {depth_dir}\n  suffix={depth_suffix}"
            )

        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ip, dp = self.samples[i]
        im = _load_image_rgb(ip)
        W0, H0 = im.size
        im_feed = im.resize((self.feed_w, self.feed_h), pil.LANCZOS)
        x = self.to_tensor(im_feed)  # [3,Hf,Wf], 0..1

        depth = _load_depth_npy(dp)  # (H?,W?) float
        depth_feed = _pil_resize_float(depth, (self.feed_h, self.feed_w))  # (Hf,Wf)
        depth_feed = torch.from_numpy(depth_feed).float()  # [Hf,Wf]

        return x, depth_feed, str(ip), str(dp), (H0, W0)


# ----------------- Train utils -----------------
def compute_pred_scaled_disp_frozen_enc(encoder, decoder, x):
    """
    Encoder forward is executed without grad; only decoder is trainable.
    Returns scaled disparity in the standard Monodepth-style range mapping.
    """
    with torch.no_grad():
        feats = encoder(x)
    outs  = decoder(feats)
    disp  = outs[("disp", 0)]  # (B,1,Hf,Wf), sigmoid output in (0,1)
    scaled_disp, _ = disp_to_depth(disp, 0.1, 100.0)
    return scaled_disp

def l1_metric_loss_from_disp(pred_scaled_disp, gt_metric_m, *,
                             use_inverse=True, S=1.0, T=0.0, eps=1e-6, max_depth=None):
    """
    pred_scaled_disp: (B,1,H,W)
    gt_metric_m:     (B,H,W)
    Returns L1 in meters with a valid mask.
    """
    if use_inverse:
        pred_m = S / (pred_scaled_disp + eps) + T
    else:
        pred_m = S * pred_scaled_disp + T

    gt = gt_metric_m.unsqueeze(1)  # (B,1,H,W)
    valid = torch.isfinite(gt) & (gt > 0)
    if max_depth is not None:
        valid = valid & (gt <= max_depth)

    diff = torch.abs(pred_m - gt)
    if valid.any():
        return diff[valid].mean()
    else:
        return diff.mean()

def l1_disp_loss(pred_scaled_disp, gt_disp):
    gt = gt_disp.unsqueeze(1)  # (B,1,H,W)
    valid = torch.isfinite(gt) & (gt > 0)
    diff = torch.abs(pred_scaled_disp - gt)
    if valid.any():
        return diff[valid].mean()
    else:
        return diff.mean()

def save_ckpt_like_litemono(out_folder: Path,
                            encoder_state: dict,
                            decoder_state: dict,
                            feed_h: int, feed_w: int,
                            tag: str = "last",
                            is_main: bool = True):
    if not is_main:
        return
    out_folder.mkdir(parents=True, exist_ok=True)

    # Encoder checkpoint includes height/width metadata (Lite-Mono format)
    enc_to_save = {"height": int(feed_h), "width": int(feed_w)}
    enc_to_save.update(encoder_state)

    torch.save(enc_to_save, str(out_folder / f"encoder_{tag}.pth"))
    torch.save(decoder_state, str(out_folder / f"depth_{tag}.pth"))
    if tag in ("last", "best"):
        torch.save(enc_to_save, str(out_folder / "encoder.pth"))
        torch.save(decoder_state, str(out_folder / "depth.pth"))


# ----------------- Main train -----------------
def parse_args():
    ap = argparse.ArgumentParser("Train Lite-Mono (decoder head only) with paired images and depth npy")
    # data
    ap.add_argument("--train-images", required=True, type=Path)
    ap.add_argument("--train-depths", required=True, type=Path)
    ap.add_argument("--val-images", type=Path, default=None)
    ap.add_argument("--val-depths", type=Path, default=None)
    ap.add_argument("--depth-suffix", type=str, default="_metric_m.npy",
                    help="Depth file name = <image_stem><suffix>.npy (fallback: <stem>.npy)")
    ap.add_argument("--gt-type", choices=["metric","disp"], default="metric",
                    help="'metric' for depth in meters, 'disp' to match scaled disparity directly")
    ap.add_argument("--max-depth", type=float, default=80.0,
                    help="Mask out GT > max-depth when gt-type=metric (None/<=0 to disable)")
    # model
    ap.add_argument("--load-weights-folder", required=True, type=Path)
    ap.add_argument("--model", type=str, default="lite-mono-8m",
                    choices=["lite-mono","lite-mono-small","lite-mono-tiny","lite-mono-8m"])
    # scale/shift when gt-type=metric
    ap.add_argument("--use-inverse", type=str, default="yes", choices=["yes","no"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=1e-6)
    # train
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3, help="You can use a slightly higher LR for head-only")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    # save
    ap.add_argument("--out-weights-folder", required=True, type=Path,
                    help="Where to save updated encoder/depth .pth")
    return ap.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    # Load weights to get feed size
    enc_p = args.load_weights_folder / "encoder.pth"
    dec_p = args.load_weights_folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights at {args.load_weights_folder}"

    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")

    feed_h = int(encoder_ckpt["height"]); feed_w = int(encoder_ckpt["width"])

    # Build model
    print(f"[INFO] Loading Lite-Mono ({args.model})  feed=({feed_h},{feed_w})")
    encoder = networks.LiteMono(model=args.model, height=feed_h, width=feed_w)
    enc_sd = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_ckpt.items() if k in enc_sd})
    encoder.to(device).eval()  # encoder frozen → eval mode

    # Freeze encoder parameters
    for p in encoder.parameters():
        p.requires_grad = False

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    dec_sd = depth_decoder.state_dict()
    depth_decoder.load_state_dict({k: v for k, v in decoder_ckpt.items() if k in dec_sd})
    depth_decoder.to(device).train()  # decoder trainable

    # Optimizer on decoder (head) only
    params = list(depth_decoder.parameters())
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    # Data
    train_set = PairFolder(args.train_images, args.train_depths, (feed_h, feed_w),
                           depth_suffix=args.depth_suffix, gt_type=args.gt_type)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )

    if args.val_images and args.val_depths and args.val_images.exists() and args.val_depths.exists():
        val_set = PairFolder(args.val_images, args.val_depths, (feed_h, feed_w),
                             depth_suffix=args.depth_suffix, gt_type=args.gt_type)
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False,
            num_workers=max(1, args.num_workers//2), pin_memory=True, drop_last=False
        )
    else:
        val_loader = None

    use_inverse = (args.use_inverse.lower() == "yes")
    S = float(args.scale); T = float(args.shift); eps = float(args.eps)
    max_depth = None if (args.max_depth is None or args.max_depth <= 0) else float(args.max_depth)

    best_val = float("inf")

    for epoch in range(1, args.epochs+1):
        depth_decoder.train()
        running = 0.0; nstep = 0

        for x, depth_gt, *_ in train_loader:
            x = x.to(device, non_blocking=True)
            depth_gt = depth_gt.to(device, non_blocking=True)

            # Encoder forward without grad; decoder trains
            pred_disp = compute_pred_scaled_disp_frozen_enc(encoder, depth_decoder, x)  # (B,1,Hf,Wf)

            if args.gt_type == "metric":
                loss = l1_metric_loss_from_disp(pred_disp, depth_gt, use_inverse=use_inverse,
                                                S=S, T=T, eps=eps, max_depth=max_depth)
            else:
                loss = l1_disp_loss(pred_disp, depth_gt)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            optim.step()

            running += float(loss.detach().item())
            nstep += 1

        train_loss = running / max(1, nstep)
        log = f"[E{epoch:02d}] train_loss={train_loss:.4f}"

        # Validation (encoder frozen; decoder eval)
        if val_loader is not None:
            depth_decoder.eval()
            v_sum = 0.0; v_n = 0
            with torch.no_grad():
                for x, depth_gt, *_ in val_loader:
                    x = x.to(device, non_blocking=True)
                    depth_gt = depth_gt.to(device, non_blocking=True)
                    pred_disp = compute_pred_scaled_disp_frozen_enc(encoder, depth_decoder, x)
                    if args.gt_type == "metric":
                        vloss = l1_metric_loss_from_disp(pred_disp, depth_gt, use_inverse=use_inverse,
                                                         S=S, T=T, eps=eps, max_depth=max_depth)
                    else:
                        vloss = l1_disp_loss(pred_disp, depth_gt)
                    v_sum += float(vloss.item()); v_n += 1
            val_loss = v_sum / max(1, v_n)
            log += f"  |  val_loss={val_loss:.4f}"

            if val_loss < best_val:
                best_val = val_loss
                save_ckpt_like_litemono(Path(args.out_weights_folder),
                                        encoder.state_dict(), depth_decoder.state_dict(), feed_h, feed_w, tag="best")

        print(log)

    # Save last checkpoint
    save_ckpt_like_litemono(Path(args.out_weights_folder),
                            encoder.state_dict(), depth_decoder.state_dict(), feed_h, feed_w, tag="last")

if __name__ == "__main__":
    main()
