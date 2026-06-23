import cv2
import matplotlib.pyplot as plt
import numpy as np

def resize_frame(frame, short_side=640):
    h, w = frame.shape[:2]
    if min(h, w) <= short_side:
        return frame
    scale = short_side / min(h, w)
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


def make_grid(frames, labels):

    annotated = []
    for f, lbl in zip(frames, labels):
        f = f.copy()
        cv2.rectangle(f, (0, 0), (f.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(f, lbl, (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.60, (0, 255, 180), 2, cv2.LINE_AA)
        annotated.append(f)

    n = len(annotated)
    if n == 6:
        row1 = np.hstack(annotated[0:3])
        row2 = np.hstack(annotated[3:6])
        return np.vstack([row1, row2])
    elif n == 4:
        row1 = np.hstack(annotated[0:2])
        row2 = np.hstack(annotated[2:4])
        return np.vstack([row1, row2])
    else:
        return np.hstack(annotated)


def draw_stats_overlay(frame, fps, n_det):
    h = frame.shape[0]
    cv2.putText(frame, f"FPS: {fps:.1f}  Det: {n_det}",
                (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def save_comparison_chart(stats, out_path="comparison_chart.png"):
    """Bar chart comparing avg FPS, avg latency, avg detections."""
    names   = [s["name"] for s in stats]
    fps_v   = [s["avg_fps"] for s in stats]
    lat_v   = [s["avg_latency_ms"] for s in stats]
    det_v   = [s["avg_detections"] for s in stats]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Pretrained COCO Detector Comparison", fontsize=14, fontweight="bold")

    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    def bar(ax, values, ylabel, title, fmt=".1f"):
        bars = ax.bar(names, values, color=palette, edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
        for bar_, val in zip(bars, values):
            ax.text(bar_.get_x() + bar_.get_width() / 2,
                    bar_.get_height() + max(values) * 0.02,
                    f"{val:{fmt}}", ha="center", va="bottom", fontsize=9)
        ax.tick_params(axis="x", labelsize=9)

    bar(axes[0], fps_v,   "FPS",          "Average FPS (↑ better)")
    bar(axes[1], lat_v,   "ms / frame",   "Avg Inference Latency (↓ better)")
    bar(axes[2], det_v,   "detections",   "Avg Detections per Frame")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Chart] Saved → {out_path}")

