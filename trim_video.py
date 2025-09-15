import os, subprocess
import imageio_ffmpeg as iioff

def cut_copy(input_path, output_path, start="00:03:00", duration="00:01:00"):
    ff = iioff.get_ffmpeg_exe()  # ffmpeg 실행파일 경로
    cmd = [
        ff,
        "-ss", start,         # 시작시각 (키프레임 기준: 아주 약간 어긋날 수 있음)
        "-i", input_path,
        "-t", duration,       # 구간 길이
        "-c", "copy",         # 재인코딩 없이 스트림 복사 → 품질 손실 0, 아주 빠름
        "-map", "0",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.run(cmd, check=True)

cut_copy("capture.mp4", "output_clip.mp4", start="00:03:00", duration="00:01:00")