from __future__ import absolute_import, division, print_function

import os
import sys
import glob
import argparse
import json
import numpy as np
import PIL.Image as pil
import matplotlib as mpl
import matplotlib.cm as cm

import torch
from torchvision import transforms

import networks
from layers import disp_to_depth
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# NEW
import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description='Simple testing function for Lite-Mono models (with global scale/shift to metric depth).')

    # --- inputs ---
    parser.add_argument('--image_path', type=str, default=None,
                        help='path to a test image or folder of images')
    parser.add_argument('--video_path', type=str, default=None,
                        help='path to a video file to process')  # NEW

    parser.add_argument('--load_weights_folder', type=str, required=True,
                        help='path of a pretrained model to use (folder with encoder.pth & depth.pth)')

    parser.add_argument('--test', action='store_true',
                        help='if set, read images from a .txt file (kitti-style)')

    parser.add_argument('--model', type=str, default="lite-mono",
                        choices=["lite-mono", "lite-mono-small", "lite-mono-tiny", "lite-mono-8m"],
                        help='model variant')

    parser.add_argument('--ext', type=str, default="jpg",
                        help='image extension to search for in folder')

    parser.add_argument('--no_cuda', action='store_true',
                        help='disables CUDA')

    parser.add_argument('--output-dir', type=str, default=None,
                        help='결과 파일들을 저장할 디렉토리 (지정하지 않으면 입력 경로 기준으로 저장)')

    # --- video output options (NEW) ---
    parser.add_argument('--output-video', type=str, default=None,
                        help='저장할 출력 동영상 경로(.mp4 등). 미지정시 입력 경로 기준으로 생성')
    parser.add_argument('--video_codec', type=str, default='mp4v',
                        help="cv2.VideoWriter FourCC (예: mp4v, XVID, avc1 - 빌드에 따라 미지원 가능)")
    parser.add_argument('--video_fps', type=float, default=0.0,
                        help='>0이면 이 FPS로 저장, 아니면 입력 영상 FPS 사용')
    parser.add_argument('--concat', action='store_true',
                        help='원본과 깊이 시각화 영상을 좌우로 합쳐 저장')

    # --------- global scale/shift options ----------
    parser.add_argument('--scale-shift-json', type=str, default=None,
                        help='JSON file with keys: use_inverse(bool), s(float), t(float)')
    parser.add_argument('--scale', type=float, default=1.0,
                        help='Global scale S (used if --scale-shift-json is not given)')
    parser.add_argument('--shift', type=float, default=0.0,
                        help='Global shift T (used if --scale-shift-json is not given)')
    parser.add_argument('--use-inverse', type=str, default="yes", choices=["yes", "no"],
                        help='If "yes": depth = S/(pred+eps)+T, else depth=S*pred+T')
    parser.add_argument('--eps', type=float, default=1e-6, help='epsilon to avoid division by zero')

    # visualization (metric depth)
    parser.add_argument('--vis-auto', action='store_true',
                        help='auto contrast by percentile for metric visualization')
    parser.add_argument('--vis-pct', type=float, default=98.0,
                        help='percentile for auto contrast')
    parser.add_argument('--vis-log', action='store_true',
                        help='log scaling for visualization (near bright, far dark)')
    parser.add_argument('--max-depth', type=float, default=80.0,
                        help='clip max depth (m) for visualization if not auto')

    args = parser.parse_args()

    # sanity: at least one of image_path or video_path
    if not args.image_path and not args.video_path:
        parser.error("하나는 반드시 지정해야 합니다: --image_path 또는 --video_path")

    return args


def render_plasma(depth_m: np.ndarray,
                  valid_mask: np.ndarray = None,
                  clip_max=80.0, auto=True, pct=98.0, log=False) -> np.ndarray:
    """Return depth visualization as uint8 RGB (near=bright, far=dark)."""
    eps = 1e-6
    if valid_mask is None:
        valid_mask = np.isfinite(depth_m) & (depth_m > 0)

    m = valid_mask & np.isfinite(depth_m) & (depth_m > 0)
    if not np.any(m):
        return np.zeros((*depth_m.shape, 3), dtype=np.uint8)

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

    rgb = cm.get_cmap('plasma')(vis)[:, :, :3]
    rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
    return rgb


def save_plasma(depth_m: np.ndarray, out_path: str,
                valid_mask: np.ndarray = None,
                clip_max=80.0, auto=True, pct=98.0, log=False):
    """Save metric depth as plasma-colored PNG. Near=bright, far=dark."""
    rgb = render_plasma(depth_m, valid_mask, clip_max, auto, pct, log)
    pil.fromarray(rgb).save(out_path)


def load_model(args, device):
    print("-> Loading model from ", args.load_weights_folder)
    encoder_path = os.path.join(args.load_weights_folder, "encoder.pth")
    decoder_path = os.path.join(args.load_weights_folder, "depth.pth")

    encoder_dict = torch.load(encoder_path, map_location="cpu")
    decoder_dict = torch.load(decoder_path, map_location="cpu")

    feed_height = int(encoder_dict['height'])
    feed_width = int(encoder_dict['width'])

    print("   Loading pretrained encoder")
    encoder = networks.LiteMono(model=args.model, height=feed_height, width=feed_width)
    model_dict = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_dict.items() if k in model_dict})
    encoder.to(device).eval()

    print("   Loading pretrained decoder")
    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    depth_model_dict = depth_decoder.state_dict()
    depth_decoder.load_state_dict({k: v for k, v in decoder_dict.items() if k in depth_model_dict})
    depth_decoder.to(device).eval()

    return encoder, depth_decoder, feed_height, feed_width


def get_scale_shift(args):
    if args.scale_shift_json is not None:
        with open(args.scale_shift_json, 'r') as f:
            cfg = json.load(f)
        use_inverse = bool(cfg.get("use_inverse", True))
        S = float(cfg.get("s", 1.0))
        T = float(cfg.get("t", 0.0))
    else:
        use_inverse = (args.use_inverse.lower() == "yes")
        S = float(args.scale)
        T = float(args.shift)
    eps = float(args.eps)
    return use_inverse, S, T, eps


def test_simple(args):
    """Predict for a single image or folder of images, and save:
       - raw disp (*.npy, *.jpeg) as before
       - metric depth (*.npy, *.png) with global scale/shift applied
    """
    assert args.load_weights_folder is not None, \
        "You must specify the --load_weights_folder parameter"

    # ---- load global scale/shift ----
    use_inverse, S, T, eps = get_scale_shift(args)

    # device
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    encoder, depth_decoder, feed_height, feed_width = load_model(args, device)

    # FIND INPUTS
    if args.image_path is None:
        raise Exception("image 모드에서는 --image_path가 필요합니다.")

    if os.path.isfile(args.image_path) and not args.test:
        paths = [args.image_path]
        output_directory = args.output_dir if args.output_dir else os.path.dirname(args.image_path)
    elif os.path.isdir(args.image_path):
        paths = glob.glob(os.path.join(args.image_path, f'*.{args.ext}'))
        output_directory = args.output_dir if args.output_dir else args.image_path
    elif os.path.isfile(args.image_path) and args.test:
        raise NotImplementedError("txt-list mode is not adapted in this patched script.")
    else:
        raise Exception(f"Can not find args.image_path: {args.image_path}")

    os.makedirs(output_directory, exist_ok=True)

    print("-> Predicting on {:d} test images".format(len(paths)))
    print(f"   Global correction: use_inverse={use_inverse}, S={S:.6f}, T={T:.6f}")

    to_tensor = transforms.ToTensor()

    with torch.no_grad():
        for idx, image_path in enumerate(paths):
            if image_path.endswith("_disp.jpg") or image_path.endswith("_disp.jpeg"):
                continue

            input_image = pil.open(image_path).convert('RGB')
            original_width, original_height = input_image.size
            input_feed = input_image.resize((feed_width, feed_height), pil.LANCZOS)
            input_feed = to_tensor(input_feed).unsqueeze(0).to(device)

            features = encoder(input_feed)
            outputs = depth_decoder(features)
            disp = outputs[("disp", 0)]

            scaled_disp, depth = disp_to_depth(disp, 0.1, 100.0)

            disp_resized = torch.nn.functional.interpolate(
                disp, (original_height, original_width),
                mode="bilinear", align_corners=False
            )
            scaled_disp_resized = torch.nn.functional.interpolate(
                scaled_disp, (original_height, original_width),
                mode="bilinear", align_corners=False
            )

            output_name = os.path.splitext(os.path.basename(image_path))[0]
            name_npy = os.path.join(output_directory, f"{output_name}_disp.npy")
            np.save(name_npy, scaled_disp.cpu().numpy())

            disp_resized_np = disp_resized.squeeze().cpu().numpy()
            vmax = np.percentile(disp_resized_np, 95)
            normalizer = mpl.colors.Normalize(vmin=disp_resized_np.min(), vmax=vmax)
            mapper = cm.ScalarMappable(norm=normalizer, cmap='magma')
            colormapped_im = (mapper.to_rgba(disp_resized_np)[:, :, :3] * 255).astype(np.uint8)
            pil.fromarray(colormapped_im).save(
                os.path.join(output_directory, f"{output_name}_disp.jpeg")
            )

            pred = scaled_disp_resized.squeeze().cpu().numpy().astype(np.float32)
            if use_inverse:
                depth_metric = S / (pred + eps) + T
            else:
                depth_metric = S * pred + T

            metric_npy = os.path.join(output_directory, f"{output_name}_metric_m.npy")
            np.save(metric_npy, depth_metric.astype(np.float32))

            metric_png = os.path.join(output_directory, f"{output_name}_metric_vis.png")
            valid = np.isfinite(depth_metric) & (depth_metric > 0)
            save_plasma(depth_metric, metric_png,
                        valid_mask=valid,
                        clip_max=args.max_depth,
                        auto=args.vis_auto, pct=args.vis_pct, log=args.vis_log)

            print(f"   Processed {idx+1}/{len(paths)} images - saved predictions to:")
            print(f"   - {os.path.join(output_directory, f'{output_name}_disp.jpeg')}")
            print(f"   - {name_npy}")
            print(f"   - {metric_png}")
            print(f"   - {metric_npy}")

    print('-> Done!')


def process_video(args):
    """Read a video, predict depth per frame, and save a depth visualization video."""
    assert args.video_path is not None and os.path.isfile(args.video_path), \
        f"영상 파일을 찾을 수 없습니다: {args.video_path}"

    # ---- load global scale/shift ----
    use_inverse, S, T, eps = get_scale_shift(args)

    # device
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    # model
    encoder, depth_decoder, feed_height, feed_width = load_model(args, device)
    to_tensor = transforms.ToTensor()

    # I/O
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"비디오를 열 수 없습니다: {args.video_path}")

    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    if fps_in is None or fps_in <= 0 or np.isnan(fps_in):
        fps_in = 30.0
    fps_out = args.video_fps if args.video_fps and args.video_fps > 0 else fps_in

    # output path
    if args.output_video:
        out_path = args.output_video
        out_dir = os.path.dirname(out_path) or "."
    else:
        base = os.path.splitext(os.path.basename(args.video_path))[0]
        out_dir = args.output_dir if args.output_dir else os.path.dirname(args.video_path)
        out_path = os.path.join(out_dir, f"{base}_metric_vis.mp4")
    os.makedirs(out_dir, exist_ok=True)

    # video writer
    fourcc = cv2.VideoWriter_fourcc(*args.video_codec)
    if args.concat:
        out_size = (in_w * 2, in_h)
    else:
        out_size = (in_w, in_h)
    writer = cv2.VideoWriter(out_path, fourcc, fps_out, out_size)
    if not writer.isOpened():
        raise RuntimeError("VideoWriter 초기화 실패: 코덱이 시스템에서 지원되지 않을 수 있습니다. "
                           "다른 --video_codec (예: XVID, mp4v)을 시도해보세요.")

    print(f"-> Processing video: {args.video_path}")
    print(f"   Input size: {in_w}x{in_h}, FPS(in/out): {fps_in:.2f}/{fps_out:.2f}")
    print(f"   Output: {out_path} (concat={args.concat})")
    print(f"   Global correction: use_inverse={use_inverse}, S={S:.6f}, T={T:.6f}")

    frame_idx = 0
    with torch.no_grad():
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            # convert BGR->RGB for PIL, then resize to feed size
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = pil.fromarray(frame_rgb)
            input_feed = pil_img.resize((feed_width, feed_height), pil.LANCZOS)
            input_feed = to_tensor(input_feed).unsqueeze(0).to(device)

            # inference
            features = encoder(input_feed)
            outputs = depth_decoder(features)
            disp = outputs[("disp", 0)]
            scaled_disp, _ = disp_to_depth(disp, 0.1, 100.0)

            # resize to original frame size
            scaled_disp_resized = torch.nn.functional.interpolate(
                scaled_disp, (in_h, in_w), mode="bilinear", align_corners=False
            )

            # to depth metric
            pred = scaled_disp_resized.squeeze().cpu().numpy().astype(np.float32)
            if use_inverse:
                depth_metric = S / (pred + eps) + T
            else:
                depth_metric = S * pred + T

            # visualization (RGB)
            valid = np.isfinite(depth_metric) & (depth_metric > 0)
            vis_rgb = render_plasma(depth_metric,
                                    valid_mask=valid,
                                    clip_max=args.max_depth,
                                    auto=args.vis_auto,
                                    pct=args.vis_pct,
                                    log=args.vis_log)

            # compose output frame
            vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)
            if args.concat:
                # ensure same size (already in in_w x in_h)
                out_frame = cv2.hconcat([frame_bgr, vis_bgr])
            else:
                out_frame = vis_bgr

            writer.write(out_frame)
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"   Processed {frame_idx} frames...")

    cap.release()
    writer.release()
    print(f"-> Done! Saved depth video to: {out_path}")


if __name__ == '__main__':
    args = parse_args()

    # 라우팅: video 우선
    if args.video_path is not None:
        process_video(args)
    else:
        test_simple(args)
