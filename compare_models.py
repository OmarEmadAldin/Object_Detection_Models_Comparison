import argparse
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tabulate import tabulate
from _helpers import *
from detectors import call_all_detectors, build_transformer_detectors, build_classical_detectors


def parse_args():
    p = argparse.ArgumentParser(description="Compare 4 COCO detectors on a video.")
    p.add_argument("--source", type=str, default="0",
                   help="Video path or webcam index (default: 0)")
    p.add_argument("--conf", type=float, default=0.45,
                   help="Confidence threshold (default: 0.45)")
    p.add_argument("--max_frames", type=int, default=0,
                   help="Stop after N frames (0 = run until end / 'q')")
    p.add_argument("--no_display", action="store_true",
                   help="Disable live preview (useful on headless servers)")
    p.add_argument("--save_video", action="store_true",
                   help="Save per-model annotated videos to ./output/")
    p.add_argument("--resize", type=int, default=640,
                   help="Resize shorter side to this (default: 640)")
    p.add_argument("--models", type=str, default="all",
                   choices=["all", "classical", "transformers"],
                   help="Which models to run: all (6) | classical (4) | transformers (2)")
    return p.parse_args()


def main():
    args = parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    if args.models == "transformers":
        detectors = build_transformer_detectors(conf=args.conf)
    elif args.models == "classical":
        detectors = build_classical_detectors(conf=args.conf)
    else:
        detectors = call_all_detectors(conf=args.conf)
    for d in detectors:
        d.load()
    print(f"\n[{len(detectors)} models loaded — starting inference loop]\n")

    acc = {d.name: {"latencies": [], "detections": []} for d in detectors}
    writers = {}
    if args.save_video:
        os.makedirs("output", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        for d in detectors:
            safe = d.name.replace(" ", "_").replace("(", "").replace(")", "")
            writers[d.name] = cv2.VideoWriter(
                f"output/{safe}.mp4", fourcc, vid_fps, (vid_w, vid_h)
            )

    frame_idx = 0
    window_name = "Detector Comparison  [Q to quit]"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if args.max_frames and frame_idx > args.max_frames:
                break

            small = resize_frame(frame, args.resize)
            annotated_frames = []

            for d in detectors:
                boxes, scores, labels, elapsed = d.detect(small)
                acc[d.name]["latencies"].append(elapsed)
                acc[d.name]["detections"].append(len(boxes))

                vis = d.draw(small, boxes, scores, labels)
                fps_now = 1000.0 / elapsed if elapsed > 0 else 0
                vis = draw_stats_overlay(vis, fps_now, len(boxes))
                annotated_frames.append(vis)

                if args.save_video and d.name in writers:
                    writers[d.name].write(cv2.resize(vis, (vid_w, vid_h)))

            if not args.no_display:
                grid = make_grid(annotated_frames, [d.name for d in detectors])
                cv2.imshow(window_name, grid)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

            if frame_idx % 30 == 0:
                fps_list = [
                    f"{d.name}: {1000/np.mean(acc[d.name]['latencies'][-30:]):.1f} fps"
                    for d in detectors
                ]
                print(f"  Frame {frame_idx:5d} | " + "  |  ".join(fps_list))

    finally:
        cap.release()
        for w in writers.values():
            w.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    stats = []
    for d in detectors:
        lats = acc[d.name]["latencies"]
        dets = acc[d.name]["detections"]
        if lats:
            stats.append({
                "name": d.name,
                "avg_fps": 1000.0 / np.mean(lats),
                "avg_latency_ms": np.mean(lats),
                "avg_detections": np.mean(dets),
                "total_frames": len(lats),
            })

    save_comparison_chart(stats)
    print("\nDone.")


if __name__ == "__main__":
    main()
