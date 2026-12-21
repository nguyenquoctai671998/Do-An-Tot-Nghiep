import time
import statistics
import cv2
import torch
from ultralytics import YOLO

MODELS = [
            # "models/YOLOV8/150 epochs - v9/best.pt",
            # "models/YOLOV8/150 epochs - v10/best.pt",
            # "models/YOLO11/150 epochs - v9/best.pt",
            # "models/YOLO11/150 epochs - v10/best.pt",
            # "models/YOLO26/150 epochs - v9/best.pt",
            # "models/YOLO26/150 epochs - v10/best.pt",
            "models/YOLO26/150 epochs - v4/best.pt",
            "models/YOLO11/150 epochs - v4/best.pt",
            "models/YOLOV8/150 epochs - v4/best.pt"
        ]
SOURCE = "uploads/giaothong_khongmu_6.mp4"          # 0 = webcam, or a video path like "test.mp4"
IMGSZ = 640
CONF = 0.6
WARMUP = 50         # frames ignored (GPU/CPU warm-up)
N_FRAMES = 600      # frames measured
DEVICE = "mps" 
QUANTIZE = 16 if DEVICE != "cpu" else 32


def sync():
    if DEVICE == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif DEVICE.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(weights):
    model = YOLO(weights)
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise RuntimeError("Cannot open source")

    infer_ms, total_ms = [], []
    count = 0

    while count < WARMUP + N_FRAMES:
        ok, frame = cap.read()
        if not ok:  # loop video if it ends
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        sync()
        t0 = time.perf_counter()
        results = model.predict(frame, imgsz=IMGSZ, device=DEVICE, conf=CONF,
                                quantize=QUANTIZE, verbose=False)
        sync()
        t1 = time.perf_counter()

        if count >= WARMUP:
            total_ms.append((t1 - t0) * 1000)
            infer_ms.append(results[0].speed["inference"])
        count += 1

    cap.release()
    return {
        "model": weights,
        "inference_ms": statistics.mean(infer_ms),
        "total_ms": statistics.mean(total_ms),
        "FPS_model_only": 1000 / statistics.mean(infer_ms),
        "FPS_end_to_end": 1000 / statistics.mean(total_ms),
    }


if __name__ == "__main__":
    print(f"Device: {DEVICE}  imgsz: {IMGSZ}  quantize: {QUANTIZE}\n") 
    rows = [benchmark(m) for m in MODELS]

    col_w = max(len(r["model"]) for r in rows) + 2
    print(f"{'Model':<{col_w}}{'Infer ms':>10}{'Total ms':>10}{'FPS(model)':>12}{'FPS(e2e)':>10}")
    for r in rows:
        print(f"{r['model']:<{col_w}}{r['inference_ms']:>10.1f}{r['total_ms']:>10.1f}"
              f"{r['FPS_model_only']:>12.1f}{r['FPS_end_to_end']:>10.1f}")