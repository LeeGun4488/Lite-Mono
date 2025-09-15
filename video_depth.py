#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json
from pathlib import Path
import numpy as np
import cv2
import torch
from torchvision import transforms
import matplotlib.cm as cm
import PIL.Image as pil

import networks
from layers import disp_to_depth


def parse_args():
    ap = argparse.ArgumentParser("Video → side-by-side (original | depth) renderer with Lite-Mono")
    # 입력/출력
    ap.add_argument("--video-path", required=True, type=Path, help="입력 동영상 경로")
    ap.add_argument("--out-video",  required=True, type=Path, help="출력 동영상 경로 (예: out.mp4)")

    # 모델 가중치
    ap.add_argument("--load-weights-folder", required=True, type=Path,
                    help="encoder.pth + depth.pth가 들어있는 폴더")
    ap.add_argument("--model", type=str, default="lite-mono-8m",
                    choices=["lite-mono","lite-mono-small","lite-mono-tiny","lite-mono-8m"])

    # 디바이스/성능
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--amp", action="store_true", help="CUDA일 때 autocast 활성화(bfloat16/float16 한정)")

    # 시각화(깊이 → 컬러)
    ap.add_argument("--vis-auto", action="store_true", help="백분위 기반 auto-contrast")
    ap.add_argument("--vis-pct", type=float, default=98.0, help="auto-contrast 백분위 (예: 98)")
    ap.add_argument("--vis-log", action="store_true", help="log 스케일 가시화")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="오른쪽 깊이맵에 원본을 조금 섞고 싶으면 0<alpha<1 (1=깊이만)")

    # 절대깊이 매핑 설정
    ap.add_argument("--scale-shift-json", type=Path, default=None,
                    help='{"use_inverse": bool, "s": float, "t": float}')
    ap.add_argument("--scale", type=float, default=1.0, help="전역 scale S")
    ap.add_argument("--shift", type=float, default=0.0, help="전역 shift T")
    ap.add_argument("--use-inverse", type=str, choices=["yes","no"], default="yes",
                    help='yes: depth = S/(disp+eps) + T ; no: depth = S*disp + T')
    ap.add_argument("--eps", type=float, default=1e-6)

    # 출력을 줄이고 싶을 때(선택): 전체 프레임을 비율로 축소
    ap.add_argument("--resize-ratio", type=float, default=1.0,
                    help="최종 (좌우 합성) 프레임에 적용할 전체 축소 비율(<=1 권장)")
    # 코덱/프레임레이트(필요 시 강제 설정)
    ap.add_argument("--fourcc", type=str, default="mp4v", help="비디오 코덱 (예: mp4v, avc1, XVID)")
    ap.add_argument("--override-fps", type=float, default=0.0, help="0이면 입력 영상 fps 사용")
    
    ap.add_argument("--vis-gamma", type=float, default=1.3,
                help="시각화 감마(>1이면 밝은 영역을 눌러 덜 눈부심; 1.2~1.6 권장)")
    ap.add_argument("--vis-cap-high", type=float, default=1.0,
                help="상단 클리핑(0<값≤1). 예: 0.9면 상위 10%%를 잘라 재정규화")

    return ap.parse_args()


def colorize_depth_near_bright(depth_m: np.ndarray, auto=True, pct=98.0, log=False,
                               gamma: float = 1.0, cap_high: float = 1.0) -> np.ndarray:
    a = np.asarray(depth_m, dtype=np.float32)
    h, w = a.shape
    m = np.isfinite(a) & (a > 0)

    if not np.any(m):
        return np.zeros((h, w, 3), dtype=np.uint8)

    vals = a[m]
    vmin = float(vals.min())
    vmax = float(np.percentile(vals, pct)) if auto else float(vals.max())
    if vmax <= vmin:
        vmax = vmin + 1e-6

    z = a.copy()
    z[~m] = vmin

    if log:
        z_norm = np.log((z - vmin) + 1e-6) / np.log((vmax - vmin) + 1e-6)
    else:
        z_norm = (z - vmin) / (vmax - vmin)
    z_norm = np.clip(z_norm, 0.0, 1.0)

    # near=bright
    vis = 1.0 - z_norm

    # ⬇️ 상단 클리핑 → 재정규화
    if 0.0 < cap_high < 1.0:
        vis = np.clip(vis, 0.0, cap_high) / cap_high

    # ⬇️ 감마(>1이면 하이라이트가 눌림)
    if gamma != 1.0:
        vis = np.power(vis, gamma)

    rgb = cm.get_cmap("plasma")(vis)[:, :, :3]
    rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
    return rgb


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    # 절대 깊이 매핑 파라미터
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

    # 가중치 로드
    enc_p = args.load_weights_folder / "encoder.pth"
    dec_p = args.load_weights_folder / "depth.pth"
    assert enc_p.exists() and dec_p.exists(), f"Missing weights at {args.load_weights_folder}"

    encoder_ckpt = torch.load(str(enc_p), map_location="cpu")
    decoder_ckpt = torch.load(str(dec_p), map_location="cpu")

    feed_h = int(encoder_ckpt["height"]); feed_w = int(encoder_ckpt["width"])

    print(f"-> Loading model from {args.load_weights_folder}")
    encoder = networks.LiteMono(model=args.model, height=feed_h, width=feed_w)
    enc_sd = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_ckpt.items() if k in enc_sd})
    encoder.to(device).eval()

    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    dec_sd = depth_decoder.state_dict()
    depth_decoder.load_state_dict({k: v for k, v in decoder_ckpt.items() if k in dec_sd})
    depth_decoder.to(device).eval()

    # 비디오 열기
    cap = cv2.VideoCapture(str(args.video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video_path}")

    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = args.override_fps if args.override_fps > 0 else fps_in
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else -1

    # 출력 비디오 준비: 좌우 합치므로 폭=2*in_w, 높이=in_h
    out_w = int(2 * in_w * args.resize_ratio)
    out_h = int(in_h * args.resize_ratio)
    fourcc = cv2.VideoWriter_fourcc(*args.fourcc)
    args.out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out_video), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {args.out_video} (fourcc={args.fourcc})")

    to_tensor = transforms.ToTensor()

    print(f"-> Start rendering {args.video_path.name} ({in_w}x{in_h}@{fps:.2f}fps) → {args.out_video.name} ({out_w}x{out_h})")
    frame_idx = 0

    with torch.no_grad():
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_idx += 1

            # 원본 BGR → PIL RGB로 변환(모델 feeding 위해)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            im_pil = pil.fromarray(frame_rgb)
            im_feed = im_pil.resize((feed_w, feed_h), pil.LANCZOS)

            x = to_tensor(im_feed).unsqueeze(0).to(device)

            # 추론
            if args.amp and device.type == "cuda":
                # bfloat16/float16 환경에서만 의미
                amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    feats = encoder(x)
                    outs = depth_decoder(feats)
                    disp = outs[("disp", 0)]
                    scaled_disp, depth_rel = disp_to_depth(disp, 0.1, 80.0)
            else:
                feats = encoder(x)
                outs = depth_decoder(feats)
                disp = outs[("disp", 0)]
                scaled_disp, depth_rel = disp_to_depth(disp, 0.1, 80.0)

            # 원본 해상도로 업샘플링
            scaled_disp = torch.nn.functional.interpolate(
                scaled_disp, (in_h, in_w), mode="bilinear", align_corners=False)

            # numpy 변환
            disp_arr = scaled_disp.squeeze().detach().cpu().numpy().astype(np.float32)  # (H,W)

            # 절대 깊이로 매핑
            if use_inverse:
                depth_m = S / (disp_arr + eps) + T
            else:
                depth_m = S * disp_arr + T
            depth_m = depth_m.astype(np.float32)

            # 깊이 시각화 (RGB)
            depth_rgb = colorize_depth_near_bright(
                            depth_m,
                            auto=args.vis_auto,
                            pct=args.vis_pct,
                            log=args.vis_log,
                            gamma=args.vis_gamma,         # ⬅️ 추가
                            cap_high=args.vis_cap_high,   # ⬅️ 추가
                        )

            # 필요하면 원본과 블렌드(오른쪽 패널만)
            if args.alpha < 1.0 and args.alpha > 0.0:
                blend = (args.alpha * depth_rgb.astype(np.float32) +
                         (1.0 - args.alpha) * frame_rgb.astype(np.float32))
                depth_rgb = np.clip(blend, 0, 255).astype(np.uint8)

            # 좌우 합치기
            left_bgr  = frame_bgr
            right_bgr = cv2.cvtColor(depth_rgb, cv2.COLOR_RGB2BGR)

            sbs = np.concatenate([left_bgr, right_bgr], axis=1)  # (H, 2W, 3)

            # 최종 축소(옵션)
            if args.resize_ratio != 1.0:
                sbs = cv2.resize(sbs, (out_w, out_h), interpolation=cv2.INTER_AREA)

            writer.write(sbs)

            if (frame_idx % 50 == 0) or (total > 0 and frame_idx == total):
                if total > 0:
                    print(f"  [{frame_idx}/{total}] frames")
                else:
                    print(f"  processed {frame_idx} frames")

    cap.release()
    writer.release()
    print("-> Done.")


if __name__ == "__main__":
    main()
