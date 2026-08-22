import argparse
import json
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    tqdm = None

OUT_DIR = Path("./data_unet/metadata")
VIDEO_DIR = Path("./data_unet/video_data")
P1080 = {(1920, 1080), (1080, 1920)}


def get_video_size(video_path: Path):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return width, height


def build_wotext_metadata(video_dir: Path, show_progress: bool = True):
    videos = sorted(video_dir.glob("*.mp4"))
    results = []

    iterator = videos
    if show_progress and tqdm is not None:
        iterator = tqdm(videos, desc="Check 1080p videos", unit="video", dynamic_ncols=True)

    for video in iterator:
        size = get_video_size(video)
        if size is None:
            print(f"skip unreadable video: {video}")
            continue

        width, height = size
        if (width, height) not in P1080:
            print(f"skip non-1080p video: {video} ({width}x{height})")
            continue

        results.append(
            {
                "video": video.name,
                "label": "wotext",
                "records": [],
            }
        )

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=str, default=str(VIDEO_DIR))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar.")
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folder_results = build_wotext_metadata(
        video_dir=video_dir,
        show_progress=not args.no_progress,
    )

    output_stem = video_dir.name or "videos"
    out_path = out_dir / f"{output_stem}_subtitles.json"
    out_path.write_text(
        json.dumps(folder_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"saved subtitle result: {out_path}")
    print(f"kept 1080p videos: {len(folder_results)}")


if __name__ == "__main__":
    main()
