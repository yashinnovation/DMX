
import cv2
import os
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION
# ==========================================

# Automatically locate best.pt
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "weights" / "best.pt"

# Camera settings
# 0 = Default USB camera
# 1 = Second camera
# RTSP URL = Network camera
CAMERA_SOURCE = 0

# Detection settings
CONFIDENCE = 0.25
IMAGE_SIZE = 640

# Custom detection label
CLASS_LABEL = "Landmine"

# ==========================================
# 2. LOAD YOLO MODEL
# ==========================================

print("\nLoading YOLO model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at: {MODEL_PATH}"
    )

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded successfully!")

# ==========================================
# 3. CONNECT CAMERA
# ==========================================

print("\nConnecting to camera...")

if isinstance(CAMERA_SOURCE, int):
    cap = cv2.VideoCapture(
        CAMERA_SOURCE,
        cv2.CAP_DSHOW
    )
else:
    cap = cv2.VideoCapture(
        CAMERA_SOURCE,
        cv2.CAP_FFMPEG
    )

if not cap.isOpened():
    print("Camera connection failed!")
    raise SystemExit

print("Camera opened successfully!")

# Request a reasonable display resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ==========================================
# 4. CREATE CAMERA WINDOW
# ==========================================

WINDOW_NAME = "LANDMINE LIVE DETECTION"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    1000,
    700
)

print("\nStarting live detection...")
print("Press Q to exit.")

# ==========================================
# 5. LIVE DETECTION LOOP
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        # Check whether camera is sending frames
        if not ret or frame is None:
            print("Unable to receive camera frame.")
            break

        # Run YOLO detection
        results = model.predict(
            source=frame,
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        # Copy original frame
        output = frame.copy()

        # ==================================
        # 6. DRAW LANDMINE DETECTION BOXES
        # ==================================

        for result in results:

            for box in result.boxes:

                # Bounding box coordinates
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # Confidence score
                confidence = float(box.conf[0])

                # Draw green rectangle
                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Custom label
                label = f"{CLASS_LABEL} {confidence:.2f}"

                # Calculate label size
                (text_width, text_height), baseline = (
                    cv2.getTextSize(
                        label,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        2
                    )
                )

                # Keep label inside the frame
                label_y = max(y1, text_height + 10)

                # Label background
                cv2.rectangle(
                    output,
                    (x1, label_y - text_height - 10),
                    (x1 + text_width + 10, label_y),
                    (0, 255, 0),
                    -1
                )

                # Write Landmine label
                cv2.putText(
                    output,
                    label,
                    (x1 + 5, label_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2
                )

        # ==================================
        # 7. DISPLAY CAMERA FEED
        # ==================================

        cv2.imshow(
            WINDOW_NAME,
            output
        )

        # Exit when Q is pressed
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        if cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

except KeyboardInterrupt:
    print("\nDetection interrupted.")

finally:

    # ==================================
    # 8. RELEASE CAMERA
    # ==================================

    cap.release()
    cv2.destroyAllWindows()

    print("\nCamera disconnected.")
    print("Live detection stopped.")
