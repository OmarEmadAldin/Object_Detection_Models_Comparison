import argparse, urllib.request, os
import cv2, numpy as np
from detectors import call_all_detectors, build_transformer_detectors, build_classical_detectors

img = r"/home/omar_ben_emad/OD_Comparison/test_img.webp"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="", help="Path to local image")
    p.add_argument("--conf", type=float, default=0.45)
    p.add_argument("--out", default="comparison_image.jpg")
    p.add_argument("--models", default="all",
                   choices=["all", "classical", "transformers"])
    return p.parse_args()


def tile_grid(tiles):
    n = len(tiles)
    cols = 3 if n == 6 else 2
    # pad to fill last row
    while len(tiles) % cols != 0:
        blank = np.zeros_like(tiles[0])
        tiles.append(blank)
    rows = [np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def main():
    args = parse_args()
    frame = cv2.imread(img)
    h, w = frame.shape[:2]
    if w > 800:
        frame = cv2.resize(frame, (800, int(h * 800 / w)))
    detectors = call_all_detectors(conf=args.conf)
    tiles = []
    print(f"\nRunning {len(detectors)} models:\n")

    for d in detectors:
        d.load()
        boxes, scores, labels, elapsed = d.detect(frame)
        vis = d.draw(frame, boxes, scores, labels)

        banner = np.zeros((38, vis.shape[1], 3), dtype=np.uint8)
        text = f"{d.name}  |  {len(boxes)} det  |  {elapsed:.0f} ms"
        cv2.putText(banner, text, (6, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.56, (0, 255, 180), 2, cv2.LINE_AA)
        tiles.append(np.vstack([banner, vis]))
        print(f"  {d.name:28s}  dets={len(boxes):3d}  latency={elapsed:.1f} ms")

    grid = tile_grid(tiles)
    cv2.imwrite(args.out, grid)
    print(f"\n[Saved] {args.out}")


if __name__ == "__main__":
    main()
