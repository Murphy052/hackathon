# collect_data.py

import cv2
import os
import csv
import time

from focus_features import EyeTracker, WindowAggregator

DATASET_PATH = "focus_dataset.csv"
WINDOW_SECONDS = 10  # length of each labeled segment


def ensure_csv_has_header(path: str):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "blink_rate",
                "avg_eye_open_ratio",
                "avg_gaze_deviation",
                "face_present_ratio",
                "time_looking_away",
                "label",  # 0 = focused, 1 = distracted
            ])


def main():
    ensure_csv_has_header(DATASET_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    tracker = EyeTracker()
    aggregator = WindowAggregator()

    state = "idle"  # "idle" or "recording"
    current_label = None
    window_start_time = None

    print("Press 'f' to record FOCUSED segment, 'd' for DISTRACTED, 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from camera.")
                break

            key = cv2.waitKey(1) & 0xFF

            # Handle keyboard in both states
            if key == ord("q"):
                print("Quitting.")
                break

            if state == "idle":
                # Wait for label to start recording
                if key == ord("f"):
                    current_label = 0
                    state = "recording"
                    window_start_time = time.time()
                    aggregator.reset()
                    print("Recording FOCUSED segment...")
                elif key == ord("d"):
                    current_label = 1
                    state = "recording"
                    window_start_time = time.time()
                    aggregator.reset()
                    print("Recording DISTRACTED segment...")

                cv2.putText(
                    frame,
                    "Idle: press 'f' (focused), 'd' (distracted), 'q' (quit)",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

            elif state == "recording":
                elapsed = time.time() - window_start_time

                # Process frame to update metrics
                metrics = tracker.process_frame(frame)
                aggregator.update(metrics)

                # Show countdown
                cv2.putText(
                    frame,
                    f"Recording... {WINDOW_SECONDS - int(elapsed)}s left",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0) if current_label == 0 else (0, 0, 255),
                    2,
                )

                if elapsed >= WINDOW_SECONDS:
                    features = aggregator.compute_features(WINDOW_SECONDS)
                    if features is not None:
                        # Save to CSV
                        with open(DATASET_PATH, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                features["blink_rate"],
                                features["avg_eye_open_ratio"],
                                features["avg_gaze_deviation"],
                                features["face_present_ratio"],
                                features["time_looking_away"],
                                current_label,
                            ])
                        print("Segment saved.")

                    state = "idle"
                    current_label = None
                    aggregator.reset()
                    print("Back to idle: press 'f' or 'd' to record next segment.")

            cv2.imshow("Data Collection", frame)

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
