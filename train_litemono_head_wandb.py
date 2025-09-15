#!/usr/bin/env python3
# train_litemono_head.py  (DDP + W&B + Cosine LR + 5m weighted loss)
from __future__ import annotations, absolute_import, division, print_function

import os, sys, argparse
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import PIL.Image as pil

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

import networks
from layers import disp_to_depth

# ----------------- (Optional) W&B -----------------
try:
    import wandb
except Exception:
    wandb = None

# ----------------- Dataset -----------------
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

def _load_image_rgb(p: Path) -> pil.Image.Image:
    return pil.open(p).convert("RGB")

def _load_depth_npy(p: Path) -> np.ndarray:
    d = np.load(str(p))
    return d.astype(np.float32)

def _pil_resize_float(arr_hw: np.ndarray, size_hw: Tuple[int,int]) -> np.ndarray:
    im = pil.fromarray(arr_hw)
    im = im.resize((size_hw[1], size_hw[0]), resample=pil.BILINEAR)
    return np.array(im).astype(np.float32)

class PairFolder(Dataset):
    def __init__(self,
                 image_dir: Path,
                 depth_dir: Path,
                 feed_hw: Tuple[int,int],
                 depth_suffix: str = "_metric_m.npy",
                 gt_type: str = "metric",
                 exts: Optional[List[str]] = None):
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
    Encoder forward without grad; only decoder is trainable.
    Returns scaled disparity in the standard Monodepth-style range mapping.
    NOTE: user's disp_to_depth returns (scaled_disp, depth)
    """
    with torch.no_grad():
        feats = encoder(x)
    outs  = decoder(feats)
    disp  = outs[("disp", 0)]  # (B,1,Hf,Wf), sigmoid output in (0,1)
    scaled_disp, _ = disp_to_depth(disp, 0.1, 40.0)
    return scaled_disp

def l1_metric_loss_from_disp(pred_scaled_disp, gt_metric_m, *,
                             use_inverse=True, S=1.0, T=0.0, eps=1e-6, max_depth=None):
    """
    Baseline L1 in meters with valid mask.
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

def l1_metric_loss_near_weighted(
    pred_scaled_disp, gt_metric_m, *,
    use_inverse=True, S=1.0, T=0.0, eps=1e-6,
    d_focus=5.0,                # near-range focus (meters)
    p=2.0,                      # weighting exponent
    w_far=0.25,                 # min weight for > d_focus
    w_max=4.0,                  # cap for near weights
    normalize=True,             # make mean weight ~ 1.0
    max_depth=None              # optional GT mask upper bound
):
    """
    Weighted L1(m): closer than d_focus gets larger gradients.
    w(d) = clip( (d_focus/d)^p , [w_far, w_max] )
    """
    # disp -> meters
    if use_inverse:
        pred_m = S / (pred_scaled_disp + eps) + T
    else:
        pred_m = S * pred_scaled_disp + T

    gt = gt_metric_m.unsqueeze(1)  # (B,1,H,W)

    valid = torch.isfinite(gt) & (gt > 0)
    if max_depth is not None and max_depth > 0:
        valid = valid & (gt <= max_depth)

    if not valid.any():
        return (pred_m - gt).abs().mean()

    # continuous weighting by distance
    d = gt.clamp_min(1e-6)
    w = (d_focus / d).pow(p)
    w = torch.clamp(w, min=w_far, max=w_max)

    # normalize mean weight to ~1 for LR stability
    if normalize:
        w_sum = w[valid].sum()
        n = valid.sum()
        w = w * (n / (w_sum + eps))

    diff = (pred_m - gt).abs()
    loss = (w[valid] * diff[valid]).sum() / (w[valid].sum() + eps)
    return loss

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

    enc_to_save = {"height": int(feed_h), "width": int(feed_w)}
    enc_to_save.update(encoder_state)

    torch.save(enc_to_save, str(out_folder / f"encoder_{tag}.pth"))
    torch.save(decoder_state, str(out_folder / f"depth_{tag}.pth"))
    if tag in ("last", "best"):
        torch.save(enc_to_save, str(out_folder / "encoder.pth"))
        torch.save(decoder_state, str(out_folder / "depth.pth"))

def get_state_dict(model: nn.Module):
    return model.module.state_dict() if isinstance(model, nn.parallel.DistributedDataParallel) else model.state_dict()

def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()

def get_rank():
    return dist.get_rank() if is_dist_avail_and_initialized() else 0

def get_world_size():
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1

# ----------------- Main train -----------------
def parse_args():
    ap = argparse.ArgumentParser("Train Lite-Mono (decoder head only) with paired images and depth npy (DDP + W&B)")
    # data
    ap.add_argument("--train-images", required=True, type=Path)
    ap.add_argument("--train-depths", required=True, type=Path)
    ap.add_argument("--val-images", type=Path, default=None)
    ap.add_argument("--val-depths", type=Path, default=None)
    ap.add_argument("--depth-suffix", type=str, default="_metric_m.npy",
                    help="Depth file name = <image_stem><suffix>.npy (fallback: <stem>.npy)")
    ap.add_argument("--gt-type", choices=["metric","disp"], default="metric",
                    help="'metric' for depth in meters, 'disp' to match scaled disparity directly")
    ap.add_argument("--max-depth", type=float, default=40.0,
                    help="Mask out GT > max-depth when gt-type=metric (None/<=0 to disable)")
    # model
    ap.add_argument("--load-weights-folder", required=True, type=Path)
    ap.add_argument("--out-weights-folder", required=True, type=Path,
                help="Where to save updated encoder/depth .pth")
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
    ap.add_argument("--lr", type=float, default=1e-3, help="Slightly higher LR is fine for head-only")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    # logging
    ap.add_argument("--log-interval", type=int, default=50, help="Steps between wandb step-logs")
    ap.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    ap.add_argument("--wandb-project", type=str, default="depth-training")
    ap.add_argument("--wandb-run-name", type=str, default=None)
    ap.add_argument("--wandb-entity", type=str, default=None)
    ap.add_argument("--wandb-mode", type=str, default="online", choices=["online","offline","disabled"])
    # cosine LR
    ap.add_argument("--cosine", action="store_true", help="Use cosine LR schedule (per step)")
    ap.add_argument("--min-lr", type=float, default=1e-6, help="Cosine eta_min")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup steps before cosine")
    # near-weighted loss (5m)
    ap.add_argument("--focus-depth", type=float, default=5.0, help="Near focus distance (meters)")
    ap.add_argument("--focus-exp", type=float, default=2.0, help="Exponent p in (d_focus/d)^p")
    ap.add_argument("--focus-wfar", type=float, default=0.25, help="Minimum weight for > focus-depth")
    ap.add_argument("--focus-wmax", type=float, default=4.0, help="Maximum near weight cap")
    ap.add_argument("--focus-no-norm", action="store_true", help="Disable mean-weight normalization")
    return ap.parse_args()

def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True

    # --- DDP init (torchrun sets env vars) ---
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available() and not args.no_cuda
    ddp = use_cuda and world_size > 1

    if ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    # seeds per-rank
    base_seed = int(args.seed)
    torch.manual_seed(base_seed + rank)
    np.random.seed(base_seed + rank)

    # --- W&B init (rank0만) ---
    use_wandb = bool(args.wandb) and (wandb is not None) and (rank == 0)
    if args.wandb and wandb is None and rank == 0:
        print("[WARN] wandb is not installed. Proceeding without W&B logging.", flush=True)
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
            config=vars(args),
        )

    # Load weights to get feed size
    enc_p = args.load_weights_folder / "encoder.pth"
    dec_p = args.load_weights_folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights at {args.load_weights_folder}"

    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")

    feed_h = int(encoder_ckpt["height"]); feed_w = int(encoder_ckpt["width"])

    # Build model
    if rank == 0:
        print(f"[INFO] Loading Lite-Mono ({args.model})  feed=({feed_h},{feed_w})")
    encoder = networks.LiteMono(model=args.model, height=feed_h, width=feed_w)
    enc_sd = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_ckpt.items() if k in enc_sd})
    encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    dec_sd = depth_decoder.state_dict()
    depth_decoder.load_state_dict({k: v for k, v in decoder_ckpt.items() if k in dec_sd})
    depth_decoder.to(device)

    if ddp:
        depth_decoder = nn.parallel.DistributedDataParallel(
            depth_decoder, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )

    # Optimizer (decoder only)
    optim = torch.optim.AdamW(depth_decoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Data + samplers
    train_set = PairFolder(args.train_images, args.train_depths, (feed_h, feed_w),
                           depth_suffix=args.depth_suffix, gt_type=args.gt_type)
    if ddp:
        train_sampler = DistributedSampler(train_set, num_replicas=world_size, rank=rank, shuffle=True, drop_last=False)
        shuffle_flag = False
    else:
        train_sampler = None
        shuffle_flag = True

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=shuffle_flag, sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )

    if args.val_images and args.val_depths and args.val_images.exists() and args.val_depths.exists():
        val_set = PairFolder(args.val_images, args.val_depths, (feed_h, feed_w),
                             depth_suffix=args.depth_suffix, gt_type=args.gt_type)
        if ddp:
            val_sampler = DistributedSampler(val_set, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            val_loader = DataLoader(
                val_set, batch_size=args.batch_size, shuffle=False, sampler=val_sampler,
                num_workers=max(1, args.num_workers//2), pin_memory=True, drop_last=False
            )
        else:
            val_sampler = None
            val_loader = DataLoader(
                val_set, batch_size=args.batch_size, shuffle=False,
                num_workers=max(1, args.num_workers//2), pin_memory=True, drop_last=False
            )
    else:
        val_loader = None
        val_sampler = None

    use_inverse = (args.use_inverse.lower() == "yes")
    S = float(args.scale); T = float(args.shift); eps = float(args.eps)
    max_depth = None if (args.max_depth is None or args.max_depth <= 0) else float(args.max_depth)

    # cosine scheduler (per-step) + warmup
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * max(1, steps_per_epoch)
    scheduler = None
    base_lr = args.lr
    if args.cosine:
        t_max = max(1, total_steps - args.warmup_steps)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=t_max, eta_min=args.min_lr
        )

    # near-weighted loss params
    d_focus = float(args.focus_depth)
    p_exp   = float(args.focus_exp)
    w_far   = float(args.focus_wfar)
    w_max   = float(args.focus_wmax)
    do_norm = (not args.focus_no_norm)

    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs+1):
        if ddp and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        depth_decoder.train()
        running = 0.0; nstep = 0

        for x, depth_gt, *_ in train_loader:
            x = x.to(device, non_blocking=True)
            depth_gt = depth_gt.to(device, non_blocking=True)

            pred_disp = compute_pred_scaled_disp_frozen_enc(encoder, depth_decoder, x)

            if args.gt_type == "metric":
                loss = l1_metric_loss_near_weighted(
                    pred_disp, depth_gt,
                    use_inverse=use_inverse, S=S, T=T, eps=eps,
                    d_focus=d_focus, p=p_exp, w_far=w_far, w_max=w_max,
                    normalize=do_norm, max_depth=max_depth
                )
            else:
                loss = l1_disp_loss(pred_disp, depth_gt)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(depth_decoder.parameters(), args.grad_clip)
            optim.step()

            # LR schedule: warmup then cosine per-step
            global_step += 1
            if args.cosine:
                if args.warmup_steps > 0 and global_step <= args.warmup_steps:
                    warmup_lr = base_lr * (global_step / float(args.warmup_steps))
                    for pg in optim.param_groups:
                        pg["lr"] = warmup_lr
                else:
                    scheduler.step()

            running += float(loss.detach().item())
            nstep += 1

            # per-step W&B log (rank0)
            if use_wandb and (global_step % max(1, args.log_interval) == 0):
                current_lr = optim.param_groups[0]["lr"]
                wandb.log({
                    "train/loss_step": float(loss.detach().item()),
                    "lr": float(current_lr),
                    "epoch": epoch,
                    "step": global_step
                }, step=global_step)

        # epoch-average (reduced across ranks)
        train_loss = running / max(1, nstep)
        train_loss_tensor = torch.tensor([train_loss], device=device)
        if ddp:
            dist.all_reduce(train_loss_tensor, op=dist.ReduceOp.SUM)
            train_loss = (train_loss_tensor.item() / get_world_size())

        log = f"[E{epoch:02d}] train_loss={train_loss:.4f}"

        # Validation (same near-weighted criterion for consistency)
        if val_loader is not None:
            depth_decoder.eval()
            v_sum = 0.0; v_n = 0
            with torch.no_grad():
                if ddp and val_sampler is not None:
                    val_sampler.set_epoch(epoch)
                for x, depth_gt, *_ in val_loader:
                    x = x.to(device, non_blocking=True)
                    depth_gt = depth_gt.to(device, non_blocking=True)
                    pred_disp = compute_pred_scaled_disp_frozen_enc(encoder, depth_decoder, x)
                    if args.gt_type == "metric":
                        vloss = l1_metric_loss_near_weighted(
                            pred_disp, depth_gt,
                            use_inverse=use_inverse, S=S, T=T, eps=eps,
                            d_focus=d_focus, p=p_exp, w_far=w_far, w_max=w_max,
                            normalize=do_norm, max_depth=max_depth
                        )
                    else:
                        vloss = l1_disp_loss(pred_disp, depth_gt)
                    v_sum += float(vloss.item()); v_n += 1

            v_sum_tensor = torch.tensor([v_sum], device=device)
            v_n_tensor   = torch.tensor([v_n], device=device)
            if ddp:
                dist.all_reduce(v_sum_tensor, op=dist.ReduceOp.SUM)
                dist.all_reduce(v_n_tensor,   op=dist.ReduceOp.SUM)
            val_loss = (v_sum_tensor.item() / max(1, v_n_tensor.item())) if v_n_tensor.item() > 0 else float("inf")

            if rank == 0:
                log += f"  |  val_loss={val_loss:.4f}"

            # save best (rank0)
            if rank == 0 and val_loss < best_val:
                best_val = val_loss
                save_ckpt_like_litemono(
                    Path(args.out_weights_folder),
                    encoder.state_dict(),
                    get_state_dict(depth_decoder),
                    feed_h, feed_w, tag="best", is_main=True
                )

            # per-epoch W&B log (rank0)
            if use_wandb and rank == 0:
                wandb.log({
                    "train/loss_epoch": float(train_loss),
                    "val/loss_epoch": float(val_loss),
                    "epoch": epoch,
                    "lr": float(optim.param_groups[0]["lr"])
                }, step=global_step)

        if rank == 0:
            print(log)

    # Save last (rank0)
    if rank == 0:
        save_ckpt_like_litemono(
            Path(args.out_weights_folder),
            encoder.state_dict(),
            get_state_dict(depth_decoder),
            feed_h, feed_w, tag="last", is_main=True
        )

    if use_wandb and rank == 0:
        wandb.finish()

    if ddp:
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
