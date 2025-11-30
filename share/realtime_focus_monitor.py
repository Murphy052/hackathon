# realtime_focus_monitor.py (headless, no video window)
#
# Uses webcam + trained model to detect focus vs distraction.
# Does NOT show any camera window.
# Sends an alert only if "distracted" is detected several windows in a row.
from multiprocessing import Queue, Event
from typing import Optional

import cv2
import time
import numpy as np
import joblib

from focus_features import EyeTracker, WindowAggregator

MODEL_PATH = "focus_model.joblib"
WINDOW_SECONDS = 5  # same as during training
CONSECUTIVE_DISTRACTED_THRESHOLD = 3  # how many windows in a row before alert


def realtime_focus_monitor(queue: Optional[Queue] = None, event: Optional[Event] = None):
    # Load model
    model = joblib.load(MODEL_PATH)
    feature_cols = [
        "blink_rate",
        "avg_eye_open_ratio",
        "avg_gaze_deviation",
        "face_present_ratio",
        "time_looking_away",
    ]

    # Open webcam (but we won't show any window)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    tracker = EyeTracker()
    aggregator = WindowAggregator()
    window_start_time = time.time()

    last_prediction = None
    consec_distracted = 0
    consec_focused = 0

    print("Headless Real-time Focus Monitor running.")
    print("Press Ctrl + C in this terminal to stop.\n")

    try:
        while not event or not event.is_set():
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            # Process each frame but don't display it
            metrics = tracker.process_frame(frame)
            aggregator.update(metrics)

            elapsed = time.time() - window_start_time

            # Once a full window has elapsed, compute features & predict
            if elapsed >= WINDOW_SECONDS:
                features = aggregator.compute_features(WINDOW_SECONDS)
                aggregator.reset()
                window_start_time = time.time()

                if features is None:
                    continue

                x = np.array([[features[col] for col in feature_cols]])
                pred = int(model.predict(x)[0])  # 0 = focused, 1 = distracted
                last_prediction = pred

                label_str = "FOCUSED" if pred == 0 else "DISTRACTED"

                # Update consecutive counters
                if pred == 1:
                    consec_distracted += 1
                    consec_focused = 0
                else:
                    consec_focused += 1
                    consec_distracted = 0

                timestamp = time.strftime("%H:%M:%S")

                print(
                    f"[{timestamp}] {label_str} | "
                    f"consec_distracted={consec_distracted} | "
                    f"features={features}"
                )

                # Trigger alert only if distracted N windows in a row
                if consec_distracted >= CONSECUTIVE_DISTRACTED_THRESHOLD:
                    # ALERT SIGNAL: terminal bell + message.
                    # You can replace this with sound change / API call / etc.
                    print("\a", end="", flush=True)  # system beep
                    print(">>> ALERT: distracted for several windows in a row! <<<")
                    if queue:
                        queue.put({"alert": "DISTRACTED"})
                    # Optionally reset the counter so it won't spam constantly
                    consec_distracted = 0

            # No cv2.imshow / cv2.waitKey here → fully headless

    except KeyboardInterrupt:
        print("\nStopped by user (Ctrl + C).")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
