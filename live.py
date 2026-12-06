"""Real-time webcam / video monitoring.   Usage: python live.py --source 0 --model knn [--log-every 10]
Press q to quit."""
import argparse
import time

import cv2

from sentinel import storage
from sentinel.pipeline import AnalysisConfig, SentinelPipeline

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="0", help="camera index or video path")
ap.add_argument("--model", default="knn", choices=["knn", "cnn", "ensemble"])
ap.add_argument("--location", default="Live camera")
ap.add_argument("--log-every", type=float, default=0, help="seconds between log entries (0 = no logging)")
ap.add_argument("--strict", action="store_true")
args = ap.parse_args()

pipe = SentinelPipeline(AnalysisConfig(model=args.model, strict=args.strict))
print(f"face detector: {pipe.detector.backend} | mask model: {args.model}")
cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
last_log, t_prev = 0.0, time.time()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    res = pipe.analyze(frame)
    now = time.time()
    fps = 1 / max(now - t_prev, 1e-6)
    t_prev = now
    cv2.putText(res.annotated, f"{fps:.1f} FPS", (res.annotated.shape[1] - 100, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.imshow("SentinelAI", res.annotated)
    if args.log_every and now - last_log >= args.log_every:
        storage.add_event(res, args.location, args.model, res.annotated)
        last_log = now
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
