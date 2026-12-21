
import cv2

# =================================
# CAMERA CONFIGURATION
# =================================

# Option 1: USB camera
CAMERA_TYPE = "usb"
CAMERA_INDEX = 0

# Option 2: RTSP thermal camera
RTSP_URL = "rtsp://username:password@CAMERA_IP:554/stream"

# =================================
# CONNECT TO CAMERA
# =================================

if CAMERA_TYPE == "usb":
    cap = cv2.VideoCapture(CAMERA_INDEX)

elif CAMERA_TYPE == "rtsp":
    cap = cv2.VideoCapture(RTSP_URL)

else:
    raise ValueError("Invalid camera type")

# =================================
# CHECK CONNECTION
# =================================

if not cap.isOpened():
    print("Camera connection failed!")
    exit()

print("Camera connected successfully!")

# =================================
# LIVE VIDEO FEED
# =================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to receive video")
        break

    # Display live camera feed
    cv2.imshow("Thermal Camera Live Feed", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =================================
# RELEASE CAMERA
# =================================

cap.release()
cv2.destroyAllWindows()

print("Camera disconnected.")
