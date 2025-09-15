#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json, os, sys, glob
from pathlib import Path
import numpy as np
import cv2
import torch
from torchvision import transforms
import PIL.Image as pil
import matplotlib.cm as cm
import tkinter as tk
from tkinter import filedialog

import networks
from layers import disp_to_depth


# ---------- Utils ----------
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

    vis = 1.0 - z  # near=bright

    if 0.0 < cap_high < 1.0:
        vis = np.minimum(vis, cap_high) / cap_high
        vis = np.clip(vis, 0.0, 1.0)

    if gamma > 0 and gamma != 1.0:
        vis = np.clip(vis, 0.0, 1.0) ** (1.0 / gamma)

    rgb = cm.get_cmap("plasma")(vis)[:, :, :3]
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def grid_points(h, w, nxy=4, margin=0.0):
    """nxy×nxy 셀 중심에 점 배치. margin 픽셀만큼 가장자리에서 안쪽으로."""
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
        title_scale = 0.9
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


def put_center_top_text(img_bgr, text, y=34, font_scale=0.9, thick=2, color=(255,255,255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
    x = max(10, (img_bgr.shape[1] - tw) // 2)
    cv2.putText(img_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), thick+1, cv2.LINE_AA)
    cv2.putText(img_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thick, cv2.LINE_AA)


# ---------- GT depth helpers ----------
def pick_file_or_dir_for_depth():
    root = tk.Tk(); root.withdraw()
    # 먼저 .npy 파일(스택/단일) 시도
    path = filedialog.askopenfilename(title="GT depth .npy(스택/단일) 또는 폴더 선택 (취소 시 폴더 선택창)",
                                      filetypes=[("NumPy","*.npy")])
    if path:
        root.update(); root.destroy()
        return Path(path), False
    # 폴더 선택
    d = filedialog.askdirectory(title="GT depth .npy 파일들이 있는 폴더 선택")
    root.update(); root.destroy()
    if not d:
        raise SystemExit("GT depth 경로 선택 취소")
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
            # 필요하면 자연 정렬로 교체 가능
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
        return sys.maxsize  # single은 사실상 무한

    def get(self, idx, expect_hw):
        H, W = expect_hw
        if self.mode == 'dir':
            if idx >= len(self.files): return None
            d = np.load(self.files[idx]).astype(np.float32)
        elif self.mode == 'stack':
            if self.stack.ndim == 4:   # (N,1,H,W)
                d = np.asarray(self.stack[idx]).squeeze().astype(np.float32)
            else:                       # (N,H,W)
                d = np.asarray(self.stack[idx]).astype(np.float32)
        else:
            d = np.asarray(self.stack).astype(np.float32)  # (H,W)
        if d.ndim == 3: d = d.squeeze(-1)
        if d.shape != (H, W):
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
        return d


# ---------- Model loader ----------
def load_litemono_from_folder(folder: Path, model_name: str, device: torch.device):
    enc_p = folder / "encoder.pth"
    dec_p = folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights in {folder}"
    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")
    feed_h = int(encoder_ckpt["height"]); feed_w = int(encoder_ckpt["width"])

    encoder = networks.LiteMono(model=model_name, height=feed_h, width=feed_w)
    encoder.load_state_dict({k:v for k,v in encoder_ckpt.items() if k in encoder.state_dict()})
    encoder.to(device).eval()

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    depth_decoder.load_state_dict({k:v for k,v in decoder_ckpt.items() if k in depth_decoder.state_dict()})
    depth_decoder.to(device).eval()
    return encoder, depth_decoder, feed_h, feed_w


# ---------- Args ----------
def parse_args():
    ap = argparse.ArgumentParser("Two-model depth side-by-side (A | B) with 16 points and ≤5m MAE overlay")

    ap.add_argument("--video-path", type=Path, default="/mnt/ssd/home/feuser/lg/Lite-Mono/output_clip.mp4")
    ap.add_argument("--out-video",  type=Path, default=Path("depth_compare_two_models.mp4"))

    # 모델 A
    ap.add_argument("--load-weights-folder-a", type=Path, required=True)
    ap.add_argument("--model-a", type=str, default="lite-mono-8m",
                    choices=["lite-mono","lite-mono-small","lite-mono-tiny","lite-mono-8m"])
    ap.add_argument("--title-a", type=str, default="Model A depth")

    # 모델 B
    ap.add_argument("--load-weights-folder-b", type=Path, required=True)
    ap.add_argument("--model-b", type=str, default="lite-mono-8m",
                    choices=["lite-mono","lite-mono-small","lite-mono-tiny","lite-mono-8m"])
    ap.add_argument("--title-b", type=str, default="Model B depth")

    # GT depth
    ap.add_argument("--gt-depth", type=Path, default="/mnt/ssd/home/feuser/lg/Lite-Mono/capture_depth_gt/",
                    help="GT depth .npy 스택 또는 .npy 파일이 있는 폴더 경로. 미지정 시 선택창 표시")

    # 공통 런타임/가시화
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--fourcc", type=str, default="mp4v")
    ap.add_argument("--override-fps", type=float, default=0.0)

    # 절대깊이 매핑(두 모델 공통으로 적용)
    ap.add_argument("--scale-shift-json", type=Path, default=None)
    ap.add_argument("--use-inverse", choices=["yes","no"], default="yes")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=1e-6)

    # 점/표시
    ap.add_argument("--grid-n", type=int, default=4)
    ap.add_argument("--grid-margin", type=float, default=0.0)
    ap.add_argument("--depth-every", type=int, default=1,
                    help="점/텍스트 값은 N프레임마다만 갱신(그 외 프레임은 직전 값 유지)")

    # 컬러매핑
    ap.add_argument("--vis-auto", action="store_true")
    ap.add_argument("--vis-pct", type=float, default=98.0)
    ap.add_argument("--vis-log", action="store_true")
    ap.add_argument("--vis-gamma", type=float, default=1.0)
    ap.add_argument("--vis-cap-high", type=float, default=1.0)

    # ≤5m 손실
    ap.add_argument("--loss-max-depth", type=float, default=5.0,
                    help="MAE 계산시 GT 상한(m) (기본 5m)")

    return ap.parse_args()


# ---------- Main ----------
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    # 깊이 매핑 설정(공통)
    if args.scale_shift_json and args.scale_shift_json.exists():
        cfg = json.load(open(args.scale_shift_json, "r"))
        use_inverse = bool(cfg.get("use_inverse", True))
        S = float(cfg.get("s", 1.0)); T = float(cfg.get("t", 0.0))
    else:
        use_inverse = (args.use_inverse == "yes")
        S = float(args.scale); T = float(args.shift)
    eps = float(args.eps)

    # 두 모델 로드
    encA, decA, feed_hA, feed_wA = load_litemono_from_folder(args.load_weights_folder_a, args.model_a, device)
    encB, decB, feed_hB, feed_wB = load_litemono_from_folder(args.load_weights_folder_b, args.model_b, device)

    # GT depth 경로 (미지정 시 선택창)
    if args.gt_depth is None:
        gt_path, _ = pick_file_or_dir_for_depth()
    else:
        gt_path = args.gt_depth
    gt = GTDepthSource(gt_path)

    # 비디오 IO
    cap = cv2.VideoCapture(str(args.video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = args.override_fps if args.override_fps > 0 else fps_in
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else -1

    out_w, out_h = int(W * 2), int(H)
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
        raise RuntimeError(f"Failed to open VideoWriter. Tried: {codec_try}")

    to_tensor = transforms.ToTensor()
    pts = grid_points(H, W, nxy=args.grid_n, margin=args.grid_margin)

    # 값 캐시(항상 점은 보이게)
    last_vals_A, last_vals_B = None, None

    # 전체 MAE 누적
    sum_abs_A = 0.0
    cnt_A     = 0
    sum_abs_B = 0.0
    cnt_B     = 0

    print(f"→ Start: {args.video_path.name} {W}x{H}@{fps:.2f}fps, out={args.out_video.name}")
    idx = 0

    with torch.no_grad():
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            idx += 1

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # --- 모델 A 추론 ---
            imA = pil.fromarray(frame_rgb).resize((feed_wA, feed_hA), pil.LANCZOS)
            xA = to_tensor(imA).unsqueeze(0).to(device)
            # --- 모델 B 추론 ---
            imB = pil.fromarray(frame_rgb).resize((feed_wB, feed_hB), pil.LANCZOS)
            xB = to_tensor(imB).unsqueeze(0).to(device)

            def run(enc, dec, x):
                if args.amp and device.type == "cuda":
                    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        feats = enc(x); outs = dec(feats)
                        disp = outs[("disp", 0)]
                        disp_s, _ = disp_to_depth(disp, 0.1, 40.0)
                else:
                    feats = enc(x); outs = dec(feats)
                    disp = outs[("disp", 0)]
                    disp_s, _ = disp_to_depth(disp, 0.1, 40.0)
                return disp_s

            dispA = run(encA, decA, xA)
            dispB = run(encB, decB, xB)

            dispA = torch.nn.functional.interpolate(dispA, (H, W), mode="bilinear", align_corners=False)
            dispB = torch.nn.functional.interpolate(dispB, (H, W), mode="bilinear", align_corners=False)

            da = dispA.squeeze().detach().cpu().numpy().astype(np.float32)
            db = dispB.squeeze().detach().cpu().numpy().astype(np.float32)

            depthA = (S / (da + eps) + T) if use_inverse else (S * da + T)
            depthB = (S / (db + eps) + T) if use_inverse else (S * db + T)

            # 컬러맵
            rgbA = colorize_depth_near_bright(depthA, auto=args.vis_auto, pct=args.vis_pct,
                                              log=args.vis_log, gamma=args.vis_gamma, cap_high=args.vis_cap_high)
            rgbB = colorize_depth_near_bright(depthB, auto=args.vis_auto, pct=args.vis_pct,
                                              log=args.vis_log, gamma=args.vis_gamma, cap_high=args.vis_cap_high)
            left_bgr  = cv2.cvtColor(rgbA, cv2.COLOR_RGB2BGR)
            right_bgr = cv2.cvtColor(rgbB, cv2.COLOR_RGB2BGR)

            # 값 갱신은 N프레임마다만
            need_update = (idx == 1) or (((idx - 1) % args.depth_every) == 0) or (last_vals_A is None)
            if need_update:
                valsA, valsB = [], []
                for (xpt, ypt) in pts:
                    vA = depthA[ypt, xpt]
                    vB = depthB[ypt, xpt]
                    valsA.append(vA if np.isfinite(vA) and vA > 0 else None)
                    valsB.append(vB if np.isfinite(vB) and vB > 0 else None)
                last_vals_A, last_vals_B = valsA, valsB

            # 오버레이(항상 점/텍스트 보이게)
            left  = draw_points_with_values(left_bgr,  pts, last_vals_A, title=args.title_a, dot_color=(0,255,255))
            right = draw_points_with_values(right_bgr, pts, last_vals_B, title=args.title_b, dot_color=(0,255,0), title_align='right')

            sbs = np.hstack([left, right])
            if sbs.shape[1] != out_w or sbs.shape[0] != out_h:
                sbs = cv2.resize(sbs, (out_w, out_h), interpolation=cv2.INTER_AREA)
            if sbs.dtype != np.uint8:
                sbs = np.clip(sbs, 0, 255).astype(np.uint8)
            sbs = np.ascontiguousarray(sbs)

            # ─── 프레임별 ≤5m MAE 계산 & 중앙 상단 표시 ───
            frame_txt = "{:.0f}m MAE  A: -  |  B: -".format(args.loss_max_depth)
            depth_gt = gt.get(idx-1, (H, W))
            if depth_gt is not None:
                # 공통 GT 마스크
                m_gt = (np.isfinite(depth_gt) & (depth_gt > 0) & (depth_gt <= float(args.loss_max_depth)))

                # A
                mA = (np.isfinite(depthA) & (depthA > 0) & m_gt)
                txtA = "-"
                if np.any(mA):
                    diffA = np.abs(depthA[mA] - depth_gt[mA])
                    maeA = float(diffA.mean())
                    sum_abs_A += float(diffA.sum()); cnt_A += int(mA.sum())
                    txtA = f"{maeA:.3f} m"

                # B
                mB = (np.isfinite(depthB) & (depthB > 0) & m_gt)
                txtB = "-"
                if np.any(mB):
                    diffB = np.abs(depthB[mB] - depth_gt[mB])
                    maeB = float(diffB.mean())
                    sum_abs_B += float(diffB.sum()); cnt_B += int(mB.sum())
                    txtB = f"{maeB:.3f} m"

                frame_txt = f"≤{args.loss_max_depth:.0f}m MAE  A: {txtA}  |  B: {txtB}"

            put_center_top_text(sbs, frame_txt, y=34, font_scale=0.9, thick=2)

            writer.write(sbs)

            if (idx % 50 == 0) or (total > 0 and idx == total):
                print(f"  [{idx}/{total if total>0 else '?'}]  {frame_txt}")

    cap.release(); writer.release()

    # ─── 전체 ≤5m MAE 계산 & 파일명 리네임 ───
    overallA = (sum_abs_A / cnt_A) if cnt_A > 0 else float("nan")
    overallB = (sum_abs_B / cnt_B) if cnt_B > 0 else float("nan")

    tagA = f"A_mae_5m_{overallA:.3f}m" if np.isfinite(overallA) else "A_mae_5m_NA"
    tagB = f"B_mae_5m_{overallB:.3f}m" if np.isfinite(overallB) else "B_mae_5m_NA"

    new_out = args.out_video.with_name(f"{args.out_video.stem}_{tagA}__{tagB}{args.out_video.suffix}")
    try:
        os.replace(str(args.out_video), str(new_out))
        print(f"→ Done: {new_out}")
    except Exception as e:
        print(f"[WARN] 파일명 리네임 실패: {e}")
        print(f"→ Done: {args.out_video} (A≤5m MAE={overallA}, B≤5m MAE={overallB})")


if __name__ == "__main__":
    main()
