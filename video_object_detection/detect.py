import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

DEFAULT_MODEL = "yolo11n.pt"   # "nano" version: 2.6M parameters, fast on a CPU


def get_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description="Detect objects in a video")
    parser.add_argument("source", help="Video file path, or 0 for the webcam")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="e.g. yolo11s.pt for more accuracy")
    parser.add_argument("--conf", type=float, default=0.4, help="Minimum confidence (0-1)")
    parser.add_argument("--show", action="store_true", help="Show frames in a window")
    parser.add_argument("--output", default="output", help="Folder for the result video")
    args = parser.parse_args()

    device = get_device()
    model = YOLO(args.model)   # downloads the weights the first time
    print(f"Loaded {args.model} on {device}")

    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    Path(args.output).mkdir(exist_ok=True)
    name = "webcam" if isinstance(source, int) else Path(args.source).stem
    out_path = Path(args.output) / f"{name}_detected.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    counts = Counter()          # how many times each class was seen
    frames, total_time = 0, 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            start = time.perf_counter()
            result = model(frame, conf=args.conf, device=device, verbose=False)[0]
            total_time += time.perf_counter() - start
            frames += 1

            for class_id in result.boxes.cls.tolist():
                counts[model.names[int(class_id)]] += 1

            annotated = result.plot()   # draws boxes and labels on the frame
            writer.write(annotated)
            if args.show:
                cv2.imshow("YOLO detection (press q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if frames == 0:
        raise SystemExit("No frames were read from the video.")
    print(f"\nProcessed {frames} frames, average {total_time / frames * 1000:.0f} ms "
          f"per frame ({frames / total_time:.1f} FPS)")
    print(f"Saved: {out_path}")
    print("Detections (object-frames):")
    for cls, n in counts.most_common():
        print(f"  {cls:<15} {n}")


if __name__ == "__main__":
    main()
