import argparse
import json
import multiprocessing as mp
import os
import tempfile
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

OUT_DIR = Path("./data_unet/metadata")
VIDEO_DIR = Path("./data_unet/video_data")
TEXT_LABELS = {"text", "paragraph_title"}
PAD = 8
FRAME_INTERVAL_SEC = 1.0
POSITION_TOLERANCE_PX = 5
P1080 = {(1920, 1080), (1080, 1920)}


def merge_lines(parts):
    rows = []
    for part in sorted(parts, key=lambda p: (p["bbox"][1], p["bbox"][0])):
        box = part["bbox"]
        row = next(
            (
                r
                for r in rows
                if max(0, min(box[3], r["bbox"][3]) - max(box[1], r["bbox"][1]))
                / max(1, min(box[3] - box[1], r["bbox"][3] - r["bbox"][1]))
                >= 0.45
            ),
            None,
        )
        if row is None:
            rows.append({"bbox": box, "parts": [part]})
            continue
        row["parts"].append(part)
        xs1, ys1, xs2, ys2 = zip(*(p["bbox"] for p in row["parts"]))
        row["bbox"] = [min(xs1), min(ys1), max(xs2), max(ys2)]

    lines = []
    for row in sorted(rows, key=lambda r: (r["bbox"][1], r["bbox"][0])):
        text = ""
        for part in sorted(row["parts"], key=lambda p: p["bbox"][0]):
            cur = part["text"]
            text += (" " if text and cur and text[-1].isascii() and cur[0].isascii() else "") + cur
        lines.append(
            {
                "text": text,
                "bbox": row["bbox"],
                "font_size_px_est": int(row["bbox"][3] - row["bbox"][1]),
            }
        )
    return lines


def subtitle_info(line_ocr, image, block):
    import numpy as np

    raw_text = block["block_content"].replace("\r", "")
    text = raw_text.replace("\n", "")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in block["block_bbox"]]
    x1, y1, x2, y2 = max(0, x1 - PAD), max(0, y1 - PAD), min(width, x2 + PAD), min(height, y2 + PAD)

    parts = []
    results = list(line_ocr.predict(image[y1:y2, x1:x2]))
    if results:
        data = results[0].json() if callable(results[0].json) else results[0].json
        data = data.get("res", data)
        texts = data.get("rec_texts")
        boxes = data.get("rec_boxes")
        polys = data.get("rec_polys")
        if polys is None:
            polys = data.get("dt_polys")
        texts = [] if texts is None else texts
        boxes = [] if boxes is None else boxes
        polys = [] if polys is None else polys
        texts = texts.tolist() if hasattr(texts, "tolist") else texts
        boxes = boxes.tolist() if hasattr(boxes, "tolist") else boxes
        polys = polys.tolist() if hasattr(polys, "tolist") else polys

        for i, line_text in enumerate(texts):
            if not line_text.strip():
                continue
            if i < len(boxes):
                box = boxes[i]
            elif i < len(polys):
                points = np.asarray(polys[i], dtype=float)
                box = [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]
            else:
                continue
            bx1, by1, bx2, by2 = [int(round(v)) for v in box]
            parts.append({"text": line_text, "bbox": [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1]})

    lines = merge_lines(parts) or [
        {
            "text": text,
            "bbox": block["block_bbox"],
            "font_size_px_est": block["block_bbox"][3] - block["block_bbox"][1],
        }
    ]
    raw_lines = [line.strip() for line in raw_text.split("\n") if line.strip()]
    if len(raw_lines) > 1:
        raw_tail = raw_lines[-1]
        raw_tail_key = "".join(raw_tail.split())
        line_text_key = "".join("".join(line["text"].split()) for line in lines)
        if (
            raw_tail_key
            and len(raw_tail_key) <= 12
            and raw_tail_key.isascii()
            and raw_tail_key.isupper()
            and raw_tail_key not in line_text_key
            and text.endswith(raw_tail)
        ):
            text = text[: -len(raw_tail)].rstrip()

    pairs = [(i, ch) for i, ch in enumerate(text) if not ch.isspace()]
    if pairs:
        compact_text = "".join(ch for _, ch in pairs)
        index_map = [i for i, _ in pairs]
        starts, cursor = [], 0
        for line in lines:
            compact_line = "".join(ch for ch in line["text"] if not ch.isspace())
            pos = compact_text.find(compact_line, cursor) if compact_line else cursor
            pos = min(cursor, len(index_map) - 1) if pos < 0 else pos
            starts.append(index_map[pos])
            cursor = min(pos + len(compact_line), len(index_map) - 1)
    else:
        starts = [0] * len(lines)

    chars = list(text)
    for start in sorted(starts[1:], reverse=True):
        if 0 < start < len(chars):
            if start + 1 < len(chars) and chars[start - 1].isalpha() and chars[start].isalpha():
                if (
                    unicodedata.normalize("NFKD", chars[start - 1])[0].casefold()
                    == unicodedata.normalize("NFKD", chars[start])[0].casefold()
                ):
                    start += 1
                elif chars[start + 1].isspace():
                    start -= 1
                else:
                    prev_space = "".join(chars).rfind(" ", 0, start)
                    word_start = prev_space + 1
                    if 0 < start - word_start <= 3:
                        start = word_start
            chars.insert(start, "\n")
    formatted_text = "\n".join(line.strip() for line in "".join(chars).split("\n"))

    xs1, ys1, xs2, ys2 = zip(*(line["bbox"] for line in lines))
    text_box = [min(xs1), min(ys1), max(xs2), max(ys2)]

    return {
        "start_position": {"x": int(text_box[0]), "y": int(text_box[1])},
        "font_size_px": int(round(np.median([line["font_size_px_est"] for line in lines]))),
        "text": formatted_text,
        "line_start_positions": [{"x": int(line["bbox"][0]), "y": int(line["bbox"][1])} for line in lines],
    }


def process_video_group(
    video_paths,
    gpu_id,
    interval,
    position_tolerance,
    show_progress=False,
    progress_position=0,
    show_frame_progress=True,
):
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import cv2
    from paddleocr import PaddleOCR, PaddleOCRVL

    vl_ocr = PaddleOCRVL()
    line_ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    results = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        frame_path = Path(tmp_dir) / "frame.jpg"
        video_iter = video_paths
        if show_progress and tqdm is not None:
            desc = f"GPU {gpu_id} Videos" if gpu_id is not None else "Videos"
            video_iter = tqdm(
                video_paths,
                desc=desc,
                unit="video",
                position=progress_position,
                leave=True,
                dynamic_ncols=True,
            )

        for video_path in video_iter:
            video = Path(video_path)
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                print(f"skip unreadable video: {video}")
                continue

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if (width, height) not in P1080:
                print(f"skip non-1080p video: {video} ({width}x{height})")
                cap.release()
                continue

            kept_subtitles = []
            has_text = False
            subtitle_order = 0
            step = max(1, int(round(fps * interval)))
            frame_indices = range(0, frame_count, step)
            frame_iter = frame_indices
            if show_progress and show_frame_progress and tqdm is not None:
                frame_iter = tqdm(
                    frame_indices,
                    total=len(frame_indices),
                    desc=f"OCR {video.name}",
                    unit="frame",
                    leave=False,
                    position=progress_position + 1,
                    dynamic_ncols=True,
                )

            for frame_index in frame_iter:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok:
                    break

                cv2.imwrite(str(frame_path), frame)
                for result in vl_ocr.predict(str(frame_path)):
                    data = result.json() if callable(result.json) else result.json
                    for block in data.get("res", data).get("parsing_res_list", []):
                        if block.get("block_label") in TEXT_LABELS and block.get("block_content", "").strip():
                            has_text = True
                            subtitle = subtitle_info(line_ocr, frame, block)
                            start_position = subtitle.get("start_position", {})
                            x, y = start_position.get("x"), start_position.get("y")
                            text_key = "".join(str(subtitle.get("text", "")).split())
                            duplicate_index = None
                            for i, seen in enumerate(kept_subtitles):
                                seen_x, seen_y, seen_text = seen["x"], seen["y"], seen["text_key"]
                                same_position = (
                                    (x == seen_x and y == seen_y)
                                    if None in (x, y, seen_x, seen_y)
                                    else abs(x - seen_x) <= position_tolerance
                                    and abs(y - seen_y) <= position_tolerance
                                )
                                if not same_position:
                                    continue
                                shorter, longer = sorted((text_key, seen_text), key=len)
                                same_text = (
                                    text_key == seen_text
                                    or bool(shorter)
                                    and len(shorter) / max(1, len(longer)) >= 0.85
                                    and (shorter in longer or SequenceMatcher(None, text_key, seen_text).ratio() >= 0.95)
                                )
                                if same_text:
                                    duplicate_index = i
                                    break

                            subtitle_data = {
                                "frame_index": frame_index,
                                "time_sec": round(frame_index / fps, 3),
                                "order": subtitle_order,
                                "x": x,
                                "y": y,
                                "text_key": text_key,
                                "subtitle": subtitle,
                            }
                            subtitle_order += 1
                            if duplicate_index is None:
                                kept_subtitles.append(subtitle_data)
                            else:
                                kept_subtitles[duplicate_index] = subtitle_data

            cap.release()
            video_records = []
            for item in sorted(kept_subtitles, key=lambda v: (v["frame_index"], v["order"])):
                if not video_records or video_records[-1]["frame_index"] != item["frame_index"]:
                    video_records.append(
                        {
                            "frame_index": item["frame_index"],
                            "time_sec": item["time_sec"],
                            "subtitles": [],
                        }
                    )
                video_records[-1]["subtitles"].append(item["subtitle"])
            results.append(
                {
                    "video": video.name,
                    "label": "wtext" if has_text else "wotext",
                    "records": video_records,
                }
            )

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=str, default=VIDEO_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--interval", type=float, default=FRAME_INTERVAL_SEC)
    parser.add_argument("--position-tolerance", type=int, default=POSITION_TOLERANCE_PX)
    parser.add_argument("--gpus", default="", help="comma-separated GPU ids, for example: 0,1,2,3")
    args = parser.parse_args()

    video_dir, out_dir = Path(args.video_dir), Path(args.out_dir)
    position_tolerance = max(0, args.position_tolerance)
    videos = sorted(video_dir.glob("*.mp4"))
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)

    if not videos:
        folder_results = []
    elif gpus:
        groups = [(gpu, videos[i::len(gpus)]) for i, gpu in enumerate(gpus) if videos[i::len(gpus)]]
        folder_results = []
        with ProcessPoolExecutor(max_workers=len(groups), mp_context=mp.get_context("spawn")) as pool:
            futures = {
                pool.submit(
                    process_video_group,
                    [str(video) for video in group],
                    gpu,
                    args.interval,
                    position_tolerance,
                    True,
                    pos,
                    False,
                ): gpu
                for pos, (gpu, group) in enumerate(groups)
            }
            future_iter = as_completed(futures)
            if tqdm is not None:
                future_iter = tqdm(
                    future_iter,
                    total=len(futures),
                    desc="GPU groups",
                    unit="group",
                    position=len(groups),
                    leave=True,
                    dynamic_ncols=True,
                )
            for future in future_iter:
                folder_results.extend(future.result())
        video_order = {video.name: i for i, video in enumerate(videos)}
        folder_results.sort(key=lambda item: video_order.get(item["video"], len(video_order)))
    else:
        folder_results = process_video_group(
            [str(video) for video in videos],
            None,
            args.interval,
            position_tolerance,
            True,
        )

    output_stem = video_dir.name or "videos"
    out_path = out_dir / f"{output_stem}_subtitles.json"
    out_path.write_text(json.dumps(folder_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved subtitle result: {out_path}")


if __name__ == "__main__":
    main()
