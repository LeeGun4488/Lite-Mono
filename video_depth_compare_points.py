#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, os, sys, glob
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
import PIL.Image as pil
import matplotlib.cm as cm

import networks
from layers import disp_to_depth


# ─────────────── Utils ───────────────
def colorize_depth_near_bright(depth_m: np.ndarray, auto=True, pct=98.0, log=False,
                               gamma: float = 1.0, cap_high: float = 1.0) -> np.ndarray:
    a = np.asarray(depth_m, dtype=np.float32)
    h, w = a.shape
    m = np.isfinite(a) & (a > 0)
    if not np.any(m):
        return np.zeros((h, w, 3), dtype=np.uint8)

    vmin = float(a[m].min())
    vmax = float(np.percentile(a[m], pct)) if auto else float(a[m].max())
    if vmax <= vmin:
        vmax = vmin + 1e-6

    z = a.copy()
    z[~m] = vmin
    if log:
        z = np.log((z - vmin) + 1e-6) / np.log((vmax - vmin) + 1e-6)
    else:
        z = (z - vmin) / (vmax - vmin)
    z = np.clip(z, 0.0, 1.0)

    # near=bright
    vis = 1.0 - z

    # 상한 캡
    if 0.0 < cap_high < 1.0:
        vis = np.minimum(vis, cap_high) / cap_high
        vis = np.clip(vis, 0.0, 1.0)

    # 감마
    if gamma > 0 and gamma != 1.0:
        vis = np.clip(vis, 0.0, 1.0) ** (1.0 / gamma)

    rgb = cm.get_cmap("plasma")(vis)[:, :, :3]
    rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
    return rgb


def grid_points(h, w, nxy=4, margin=0.0):
    cell_w = w / float(nxy)
    cell_h = h / float(nxy)
    pts = []
    for j in range(nxy):
        cy = (j + 0.5) * cell_h
        for i in range(nxy):
            cx = (i + 0.5) * cell_w
            cx = np.clip(cx, margin, w - 1 - margin)
            cy = np.clip(cy, margin, h - 1 - margin)
            xi = int(np.clip(round(cx), 0, w - 1))
            yi = int(np.clip(round(cy), 0, h - 1))
            pts.append((xi, yi))
    return pts


def draw_points_with_values(img_bgr, pts, values, title=None,
                            dot_color=(0, 255, 255), text_color=(255, 255, 255),
                            font_scale=0.5, thickness=1,
                            title_align='left', title_margin=10, title_y=28):
    out = img_bgr.copy()

    # ── 제목 위치 계산 ──
    if title:
        font = cv2.FONT_HERSHEY_SIMPLEX
        title_scale = 0.9    # 기존과 동일
        title_thick = 2
        (tw, th), _ = cv2.getTextSize(title, font, title_scale, title_thick)

        if title_align == 'right':
            tx = max(title_margin, out.shape[1] - tw - title_margin)
        elif title_align == 'center':
            tx = max(title_margin, (out.shape[1] - tw) // 2)
        else:  # 'left'
            tx = title_margin

        # 아웃라인 + 본문
        cv2.putText(out, title, (tx, title_y), font, title_scale, (0,0,0), title_thick+1, cv2.LINE_AA)
        cv2.putText(out, title, (tx, title_y), font, title_scale, (255,255,255), title_thick, cv2.LINE_AA)

    # 점 + 값 표시는 그대로
    for (x, y), v in zip(pts, values):
        cv2.circle(out, (x, y), 4, (0,0,0), -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), 3, dot_color, -1, cv2.LINE_AA)
        txt = "-" if (v is None or not np.isfinite(v)) else f"{float(v):.2f}m"
        tx, ty = x + 6, y - 6
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)
    return out


def pick_file(title, filetypes):
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(title=title, filetypes=filetypes)
    root.update(); root.destroy()
    if not path:
        raise SystemExit("파일 선택 취소")
    return Path(path)


def pick_file_or_dir_for_depth():
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(title="GT depth .npy(스택/단일) 또는 폴더를 선택(취소 시 폴더 선택으로 이동)",
                                      filetypes=[("NumPy","*.npy")])
    if path:
        root.update(); root.destroy()
        return Path(path), False
    d = filedialog.askdirectory(title="GT depth .npy 파일들이 있는 폴더 선택")
    root.update(); root.destroy()
    if not d:
        raise SystemExit("파일/폴더 선택 취소")
    return Path(d), True


class GTDepthSource:
    """프레임 index→GT depth(H,W) 반환. 폴더/스택/단일 모두 지원."""
    def __init__(self, path: Path):
        self.path = path
        self.mode = None  # 'dir'|'stack'|'single'
        self.files = None
        self.stack = None

        if path.is_dir():
            self.mode = 'dir'
            self.files = sorted([Path(p) for p in glob.glob(str(path / "*.npy"))])
        elif path.is_file() and path.suffix.lower()=='.npy':
            arr = np.load(path, mmap_mode='r')
            if arr.ndim >= 3:
                self.mode = 'stack'
                self.stack = arr
            else:
                self.mode = 'single'
                self.stack = arr  # (H,W)
        else:
            raise FileNotFoundError(f"잘못된 GT depth 경로: {path}")

    def __len__(self):
        if self.mode == 'dir':
            return len(self.files)
        if self.mode == 'stack':
            return self.stack.shape[0]
        return sys.maxsize  # single은 길이 무한처럼 취급

    def get(self, idx, expect_hw):
        H, W = expect_hw
        if self.mode == 'dir':
            if idx >= len(self.files): return None
            d = np.load(self.files[idx]).astype(np.float32)
        elif self.mode == 'stack':
            if self.stack.ndim == 4:
                d = np.asarray(self.stack[idx]).squeeze().astype(np.float32)  # (N,1,H,W)
            else:
                d = np.asarray(self.stack[idx]).astype(np.float32)            # (N,H,W)
        else:
            d = np.asarray(self.stack).astype(np.float32)  # (H,W)
        if d.ndim == 3: d = d.squeeze(-1)
        if d.shape != (H, W):
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
        return d


# ─────────────── Single-GPU Depth wrapper ───────────────
class DepthModule(nn.Module):
    """encoder+decoder 래퍼: scaled disparity (B,1,Hf,Wf) 반환"""
    def __init__(self, encoder, decoder, min_depth=0.1, max_depth=40.0):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.min_depth = float(min_depth)
        self.max_depth = float(max_depth)

    def forward(self, x):
        feats = self.encoder(x)
        outs  = self.decoder(feats)
        disp  = outs[("disp", 0)]
        scaled_disp, _ = disp_to_depth(disp, self.min_depth, self.max_depth)
        return scaled_disp


# ─────────────── Main ───────────────
def parse_args():
    ap = argparse.ArgumentParser("Video SxS with per-frame ≤5m MAE overlay + final filename tagging [Single-GPU]")
    ap.add_argument("--video-path", type=Path, default="/mnt/ssd/home/feuser/lg/Lite-Mono/output_clip.mp4",
                    help="입력 비디오 (미지정시 파일 선택창)")
    ap.add_argument("--gt-depth", type=Path, default="/mnt/ssd/home/feuser/lg/Lite-Mono/capture_depth_gt/",
                    help="GT depth .npy(스택) 또는 .npy 폴더 (미지정시 파일/폴더 선택창)")
    ap.add_argument("--out-video", type=Path, default=Path("depth_compare.mp4"))

    # 모델/가중치
    ap.add_argument("--load-weights-folder", required=True, type=Path)
    ap.add_argument("--model", type=str, default="lite-mono-8m",
                    choices=["lite-mono","lite-mono-small","lite-mono-tiny","lite-mono-8m"])
    ap.add_argument("--device", type=int, default=0, help="사용할 GPU id (CPU는 --no-cuda)")
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--amp", action="store_true")

    # absolute depth mapping
    ap.add_argument("--scale-shift-json", type=Path, default=None)
    ap.add_argument("--use-inverse", choices=["yes","no"], default="yes")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=1e-6)

    # viz & grid
    ap.add_argument("--vis-auto", action="store_true")
    ap.add_argument("--vis-pct", type=float, default=98.0)
    ap.add_argument("--vis-log", action="store_true")
    ap.add_argument("--grid-n", type=int, default=4)

    # output codec
    ap.add_argument("--fourcc", type=str, default="mp4v")
    ap.add_argument("--override-fps", type=float, default=0.0)
    ap.add_argument("--vis-gamma", type=float, default=1.4,
                    help="감마 보정 (1.0=보정 없음, >1이면 밝은 톤 완화/어둡게)")
    ap.add_argument("--vis-cap-high", type=float, default=0.9,
                    help="밝은 영역 상한(0~1). 예: 0.9면 상위 10%를 눌러서 덜 눈부심")
    ap.add_argument("--depth-every", type=int, default=1,
                    help="N프레임마다 포인트 값 다시 찍기(표시 캐시용)")

    # 배치
    ap.add_argument("--batch-size", type=int, default=16, help="프레임 배치 크기 (VRAM에 맞게)")

    # ≤5m MAE 측정 파라미터
    ap.add_argument("--loss-max-depth", type=float, default=5.0, help="MAE 계산시 GT 상한(m) (기본 5m)")

    return ap.parse_args()


def main():
    args = parse_args()

    use_cuda = torch.cuda.is_available() and not args.no_cuda
    main_device = torch.device(f"cuda:{args.device}") if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(main_device)
        torch.backends.cudnn.benchmark = True  # 고정 해상도 가속

    # 파일 선택
    if args.video_path is None:
        args.video_path = pick_file("비디오 파일 선택", [("Videos","*.mp4;*.mov;*.avi;*.mkv;*.m4v")])
    if args.gt_depth is None:
        path, is_dir = pick_file_or_dir_for_depth()
        args.gt_depth = path

    # depth 매핑 파라미터
    if args.scale_shift_json and args.scale_shift_json.exists():
        cfg = json.load(open(args.scale_shift_json, "r"))
        use_inverse = bool(cfg.get("use_inverse", True))
        S = float(cfg.get("s", 1.0)); T = float(cfg.get("t", 0.0))
    else:
        use_inverse = (args.use_inverse == "yes")
        S = float(args.scale); T = float(args.shift)
    eps = float(args.eps)

    # 모델 로드 (학습과 동일하게 scales=[0])
    enc_p = args.load_weights_folder / "encoder.pth"
    dec_p = args.load_weights_folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights in {args.load_weights_folder}"
    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")
    feed_h = int(encoder_ckpt["height"]); feed_w = int(encoder_ckpt["width"])

    encoder = networks.LiteMono(model=args.model, height=feed_h, width=feed_w)
    encoder.load_state_dict({k:v for k,v in encoder_ckpt.items() if k in encoder.state_dict()})
    encoder.to(main_device).eval()
    for p in encoder.parameters(): p.requires_grad = False

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=[0])
    dd_sd = depth_decoder.state_dict()
    filt = {k: v for k, v in decoder_ckpt.items() if k in dd_sd}
    depth_decoder.load_state_dict(filt, strict=False)
    missing = set(dd_sd.keys()) - set(filt.keys())
    if missing:
        print("[WARN] Decoder missing keys (ok with scales=[0]):", sorted(list(missing))[:8], "...")
    depth_decoder.to(main_device).eval()
    for p in depth_decoder.parameters(): p.requires_grad = False

    model = DepthModule(encoder, depth_decoder, min_depth=0.1, max_depth=40.0).to(main_device).eval()

    # 비디오 IO
    cap = cv2.VideoCapture(str(args.video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if fps_in is None or fps_in != fps_in or fps_in <= 1:
        fps_in = 30.0
    fps = args.override_fps if args.override_fps > 0 else fps_in
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else -1

    out_w, out_h = int(W*2), int(H)
    args.out_video.parent.mkdir(parents=True, exist_ok=True)

    # 코덱 폴백
    codec_try = [args.fourcc, "avc1", "H264", "XVID", "MJPG"]
    writer = None
    for fc in codec_try:
        fourcc = cv2.VideoWriter_fourcc(*fc)
        wr = cv2.VideoWriter(str(args.out_video), fourcc, float(fps), (out_w, out_h))
        if wr.isOpened():
            writer = wr
            print(f"[INFO] Using fourcc={fc}, fps={fps:.2f}, size={(out_w,out_h)}")
            break
    if writer is None:
        raise RuntimeError(
            f"Failed to open VideoWriter. Tried: {codec_try}. "
            f"Tip: --fourcc XVID 로 .avi 저장 시도"
        )

    # GT depth 소스
    gt = GTDepthSource(args.gt_depth)
    to_tensor = transforms.ToTensor()
    pts = grid_points(H, W, nxy=args.grid_n)

    print(f"→ Start: {args.video_path.name} {W}x{H}@{fps:.2f}fps, out={args.out_video.name}")

    # 캐시(포인트값), 배치, 손실 누적기
    last_vals_gt, last_vals_pred = None, None
    depth_every = max(1, int(args.depth_every))
    B = max(1, int(args.batch_size))
    batch_rgb, batch_x, batch_idx = [], [], []

    total_abs5 = 0.0  # 전체 절대오차 합(≤5m)
    total_cnt5 = 0    # 전체 유효 픽셀 수(≤5m)

    def put_center_top_text(img, text, y=34, font_scale=0.9, thick=2):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        x = max(10, (img.shape[1] - tw) // 2)
        # outline
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), thick+1, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thick, cv2.LINE_AA)

    def flush_batch():
        nonlocal last_vals_gt, last_vals_pred, total_abs5, total_cnt5
        if len(batch_x) == 0:
            return

        x_batch = torch.stack(batch_x, dim=0).to(main_device, non_blocking=True)  # (B,3,Hf,Wf)

        with torch.no_grad():
            if args.amp and main_device.type == "cuda":
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    disp_s = model(x_batch)  # (B,1,Hf,Wf)
            else:
                disp_s = model(x_batch)

            disp_full = torch.nn.functional.interpolate(
                disp_s, size=(H, W), mode="bilinear", align_corners=False
            )  # (B,1,H,W)
            disp_np = disp_full.squeeze(1).detach().cpu().numpy().astype(np.float32)  # (B,H,W)

        # 각 프레임 후처리 + 쓰기
        for k in range(len(batch_x)):
            idx1 = batch_idx[k]
            frame_bgr = batch_rgb[k]
            disp_arr = disp_np[k]

            # meter 변환
            depth_pred = (S / (disp_arr + eps) + T) if use_inverse else (S * disp_arr + T)

            # 오른쪽 패널 컬러맵
            depth_rgb = colorize_depth_near_bright(
                depth_pred,
                auto=args.vis_auto, pct=args.vis_pct, log=args.vis_log,
                gamma=args.vis_gamma, cap_high=args.vis_cap_high
            )
            right_bgr = cv2.cvtColor(depth_rgb, cv2.COLOR_RGB2BGR)

            # GT 현재 프레임
            depth_gt = gt.get(idx1 - 1, (H, W))  # 0-based

            # N프레임마다 포인트값 갱신
            need_update = (idx1 == 1) or (((idx1 - 1) % depth_every) == 0) or (last_vals_gt is None)
            if need_update:
                vals_gt, vals_pred = [], []
                for (xpt, ypt) in pts:
                    if depth_gt is None:
                        vals_gt.append(None)
                    else:
                        vgt = depth_gt[ypt, xpt]
                        vals_gt.append(vgt if np.isfinite(vgt) and vgt > 0 else None)
                    vpd = depth_pred[ypt, xpt]
                    vals_pred.append(vpd if np.isfinite(vpd) and vpd > 0 else None)
                last_vals_gt, last_vals_pred = vals_gt, vals_pred

            # 좌/우 패널 합치기
            left  = draw_points_with_values(frame_bgr,  pts, last_vals_gt,
                                            title="Original + GT depth", dot_color=(0,255,255))
            right = draw_points_with_values(right_bgr, pts, last_vals_pred,
                                            title="Model depth", dot_color=(0,255,0), title_align='right')
            sbs = np.hstack([left, right])
            if sbs.shape[1] != W*2 or sbs.shape[0] != H:
                sbs = cv2.resize(sbs, (W*2, H), interpolation=cv2.INTER_AREA)
            if sbs.dtype != np.uint8:
                sbs = np.clip(sbs, 0, 255).astype(np.uint8)
            sbs = np.ascontiguousarray(sbs)

            # ─── 프레임별 ≤5m MAE 계산 & 오버레이 ───
            frame_mae_txt = "≤5m MAE: -"
            if depth_gt is not None:
                m = (np.isfinite(depth_gt) & (depth_gt > 0) &
                     np.isfinite(depth_pred) & (depth_pred > 0) &
                     (depth_gt <= float(args.loss_max_depth)))
                if np.any(m):
                    diff = np.abs(depth_pred[m] - depth_gt[m])
                    frame_mae = float(diff.mean())
                    frame_mae_txt = f"≤{args.loss_max_depth:.0f}m MAE: {frame_mae:.3f} m"
                    # 전체 누적
                    total_abs5 += float(diff.sum())
                    total_cnt5 += int(m.sum())

            put_center_top_text(sbs, frame_mae_txt, y=34, font_scale=0.9, thick=2)

            # 쓰기 & 로그
            writer.write(sbs)
            if (idx1 % 50 == 0):
                print(f"  [{idx1}/{total if total>0 else '?'}]  {frame_mae_txt}")

        # 배치 비움
        batch_rgb.clear(); batch_x.clear(); batch_idx.clear()

    # 메인 루프
    idx = 0
    with torch.no_grad():
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            idx += 1

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            im_feed = pil.fromarray(frame_rgb).resize((feed_w, feed_h), pil.LANCZOS)
            x = to_tensor(im_feed)

            batch_rgb.append(frame_bgr)
            batch_x.append(x)
            batch_idx.append(idx)

            if len(batch_x) >= B:
                flush_batch()

        flush_batch()

    cap.release(); writer.release()

    # ─── 전체 ≤5m MAE 계산 & 파일명 리네임 ───
    overall_mae = (total_abs5 / total_cnt5) if total_cnt5 > 0 else float("nan")
    if np.isfinite(overall_mae):
        tag = f"mae_5m_{overall_mae:.3f}m"
    else:
        tag = "mae_5m_NA"

    new_out = args.out_video.with_name(f"{args.out_video.stem}_{tag}{args.out_video.suffix}")
    try:
        os.replace(str(args.out_video), str(new_out))
        print(f"→ Done: {new_out}")
    except Exception as e:
        print(f"[WARN] 파일명 리네임 실패: {e}")
        print(f"→ Done: {args.out_video} (전체 ≤5m MAE = {overall_mae})")


if __name__ == "__main__":
    main()
