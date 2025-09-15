#!/usr/bin/env python3
from __future__ import annotations, absolute_import, division, print_function

import os, sys, argparse
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import PIL.Image as pil

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torchvision import transforms

import networks
from layers import disp_to_depth


# ----------------- Dataset -----------------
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
                f"No matched (image, depth) pairs found under:\n"
                f"  {image_dir}\n  {depth_dir}\n  suffix={depth_suffix}"
            )
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ip, dp = self.samples[i]
        im = _load_image_rgb(ip)
        W0, H0 = im.size
        im_feed = im.resize((self.feed_w, self.feed_h), pil.LANCZOS)
        x = self.to_tensor(im_feed)  # [3,Hf,Wf]

        depth = _load_depth_npy(dp)
        depth_feed = _pil_resize_float(depth, (self.feed_h, self.feed_w))  # (Hf,Wf)
        depth_feed = torch.from_numpy(depth_feed).float()

        return x, depth_feed, str(ip), str(dp), (H0, W0)


# ----------------- Train utils -----------------
def compute_pred_scaled_disp(encoder, decoder, x):
    feats = encoder(x)
    outs  = decoder(feats)
    disp  = outs[("disp", 0)]  # (B,1,H,W)
    scaled_disp, _ = disp_to_depth(disp, 0.1, 100.0)
    return scaled_disp

def l1_metric_loss_from_disp(pred_scaled_disp, gt_metric_m, *,
                             use_inverse=True, S=1.0, T=0.0, eps=1e-6, max_depth=None):
    if use_inverse:
        pred_m = S / (pred_scaled_disp + eps) + T
    else:
        pred_m = S * pred_scaled_disp + T

    gt = gt_metric_m.unsqueeze(1)  # (B,1,H,W)
    valid = torch.isfinite(gt) & (gt > 0)
    if max_depth is not None:
        valid = valid & (gt <= max_depth)

    diff = torch.abs(pred_m - gt)
    return diff[valid].mean() if valid.any() else diff.mean()

def l1_disp_loss(pred_scaled_disp, gt_disp):
    gt = gt_disp.unsqueeze(1)
    valid = torch.isfinite(gt) & (gt > 0)
    diff = torch.abs(pred_scaled_disp - gt)
    return diff[valid].mean() if valid.any() else diff.mean()

def save_ckpt_like_litemono(out_folder: Path,
                            encoder_state: dict,
                            decoder_state: dict,
                            feed_h: int, feed_w: int,
                            tag: str = "last",
                            is_main: bool = True):
    if not is_main:
        return
    out_folder.mkdir(parents=True, exist_ok=True)

    # ★ encoder는 height/width 메타를 포함해서 저장
    enc_to_save = {"height": int(feed_h), "width": int(feed_w)}
    enc_to_save.update(encoder_state)

    torch.save(enc_to_save, str(out_folder / f"encoder_{tag}.pth"))
    torch.save(decoder_state, str(out_folder / f"depth_{tag}.pth"))
    if tag in ("last", "best"):
        torch.save(enc_to_save, str(out_folder / "encoder.pth"))
        torch.save(decoder_state, str(out_folder / "depth.pth"))

def is_main_process():
    # rank 0만 True
    r = int(os.environ.get("RANK", "0"))
    return r == 0

def setup_ddp():
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_world_size()

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


# ----------------- Main (DDP) -----------------
def parse_args():
    ap = argparse.ArgumentParser("DDP Train Lite-Mono (encoder+decoder) with paired images/depth npy")
    # data
    ap.add_argument("--train-images", required=True, type=Path)
    ap.add_argument("--train-depths", required=True, type=Path)
    ap.add_argument("--val-images", type=Path, default=None)
    ap.add_argument("--val-depths", type=Path, default=None)
    ap.add_argument("--depth-suffix", type=str, default="_metric_m.npy")
    ap.add_argument("--gt-type", choices=["metric","disp"], default="metric")
    ap.add_argument("--max-depth", type=float, default=80.0)
    # model
    ap.add_argument("--load-weights-folder", required=True, type=Path)
    ap.add_argument("--model", type=str, default="lite-mono-8m",
                    choices=["lite-mono","lite-mono-small","lite-mono-tiny","lite-mono-8m"])
    # scale/shift for metric GT
    ap.add_argument("--use-inverse", type=str, default="yes", choices=["yes","no"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=1e-6)
    # train
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)           # per-GPU
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--num-workers", type=int, default=4)          # per-GPU
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--amp", action="store_true")                  # mixed precision
    ap.add_argument("--seed", type=int, default=0)
    # save
    ap.add_argument("--out-weights-folder", required=True, type=Path)
    ap.add_argument("--save-every", type=int, default=0, help=">0이면 매 save_every epoch마다 체크포인트 저장")
    ap.add_argument("--track-train-best", action="store_true", help="val이 없을 때 train_loss 기준으로 best 저장")
    return ap.parse_args()

def main():
    args = parse_args()

    # DDP setup
    local_rank, world_size = setup_ddp()
    main_proc = is_main_process()
    device = torch.device(f"cuda:{local_rank}")

    torch.cuda.manual_seed_all(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    # Load base weights
    enc_p = args.load_weights_folder / "encoder.pth"
    dec_p = args.load_weights_folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights at {args.load_weights_folder}"

    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")
    feed_h = int(encoder_ckpt["height"]); feed_w = int(encoder_ckpt["width"])

    # Build model
    if main_proc:
        print(f"[DDP] world_size={world_size} | local_rank={local_rank}")
        print(f"[INFO] Loading Lite-Mono ({args.model})  feed=({feed_h},{feed_w})")

    encoder = networks.LiteMono(model=args.model, height=feed_h, width=feed_w)
    enc_sd = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_ckpt.items() if k in enc_sd})
    encoder.to(device)

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=[0])
    dec_sd = depth_decoder.state_dict()
    depth_decoder.load_state_dict({k: v for k, v in decoder_ckpt.items() if k in dec_sd})
    depth_decoder.to(device)

    # Wrap with DDP (각각 감싸기)
    encoder = DDP(encoder, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    depth_decoder = DDP(depth_decoder, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # Data
    train_set = PairFolder(args.train_images, args.train_depths, (feed_h, feed_w),
                           depth_suffix=args.depth_suffix, gt_type=args.gt_type)
    train_sampler = DistributedSampler(train_set, shuffle=True, drop_last=False)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=False, sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=False, persistent_workers=args.num_workers>0
    )

    if args.val_images and args.val_depths and args.val_images.exists() and args.val_depths.exists():
        val_set = PairFolder(args.val_images, args.val_depths, (feed_h, feed_w),
                             depth_suffix=args.depth_suffix, gt_type=args.gt_type)
        val_sampler = DistributedSampler(val_set, shuffle=False, drop_last=False)
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False, sampler=val_sampler,
            num_workers=max(1, args.num_workers//2), pin_memory=True, drop_last=False, persistent_workers=args.num_workers>0
        )
    else:
        val_loader = None
        val_sampler = None

    # Optimizer / AMP
    params = list(encoder.parameters()) + list(depth_decoder.parameters())
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    use_inverse = (args.use_inverse.lower() == "yes")
    S = float(args.scale); T = float(args.shift); eps = float(args.eps)
    max_depth = None if (args.max_depth is None or args.max_depth <= 0) else float(args.max_depth)

    best_val = float("inf")
    best_train = float("inf")

    for epoch in range(1, args.epochs+1):
        # 각 epoch마다 sampler에 seed 설정
        train_sampler.set_epoch(epoch)
        if val_sampler is not None:
            val_sampler.set_epoch(epoch)

        encoder.train(); depth_decoder.train()
        running = 0.0; nstep = 0

        for x, depth_gt, *_ in train_loader:
            x = x.to(device, non_blocking=True)
            depth_gt = depth_gt.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=args.amp):
                pred_disp = compute_pred_scaled_disp(encoder, depth_decoder, x)
                if args.gt_type == "metric":
                    loss = l1_metric_loss_from_disp(pred_disp, depth_gt, use_inverse=use_inverse,
                                                    S=S, T=T, eps=eps, max_depth=max_depth)
                else:
                    loss = l1_disp_loss(pred_disp, depth_gt)

            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optim)
            scaler.update()

            running += float(loss.detach().item())
            nstep += 1

        # 평균 train loss (DDP all-reduce)
        loss_tensor = torch.tensor([running, nstep], dtype=torch.float32, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        train_loss = (loss_tensor[0].item() / max(1.0, loss_tensor[1].item()))
        if main_proc:
            log = f"[E{epoch:02d}] train_loss={train_loss:.4f}"
        else:
            log = None

        # Validation (옵션)
        if val_loader is not None:
            encoder.eval(); depth_decoder.eval()
            v_sum = 0.0; v_n = 0
            with torch.no_grad():
                for x, depth_gt, *_ in val_loader:
                    x = x.to(device, non_blocking=True)
                    depth_gt = depth_gt.to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=args.amp):
                        pred_disp = compute_pred_scaled_disp(encoder, depth_decoder, x)
                        if args.gt_type == "metric":
                            vloss = l1_metric_loss_from_disp(pred_disp, depth_gt, use_inverse=use_inverse,
                                                             S=S, T=T, eps=eps, max_depth=max_depth)
                        else:
                            vloss = l1_disp_loss(pred_disp, depth_gt)
                    v_sum += float(vloss.item()); v_n += 1

            v_tensor = torch.tensor([v_sum, v_n], dtype=torch.float32, device=device)
            dist.all_reduce(v_tensor, op=dist.ReduceOp.SUM)
            val_loss = (v_tensor[0].item() / max(1.0, v_tensor[1].item()))
            if main_proc:
                log += f"  |  val_loss={val_loss:.4f}"
                if val_loss < best_val:
                    best_val = val_loss
                    save_ckpt_like_litemono(Path(args.out_weights_folder),
                                            encoder.module.state_dict(),
                                            depth_decoder.module.state_dict(),
                                            feed_h, feed_w,
                                            tag="best",
                                            is_main=True)

        if main_proc and log:
            print(log)

    # 마지막 저장 (rank0)
    save_ckpt_like_litemono(Path(args.out_weights_folder),
                            encoder.module.state_dict(),
                            depth_decoder.module.state_dict(),
                            feed_h, feed_w,
                            tag="last",
                            is_main=main_proc)

    cleanup_ddp()

if __name__ == "__main__":
    main()
