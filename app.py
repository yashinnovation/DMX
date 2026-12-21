import os
import glob
import tempfile
import cv2
import imageio
import gradio as gr
from PIL import Image
from ultralytics import YOLO

# Path to your trained weights
WEIGHTS_PATH = os.path.join("training_artifacts", "weights", "best.pt")

# Load model once at startup on CPU
model = YOLO(WEIGHTS_PATH)

# Replace the long Roboflow class name with an empty string so only the confidence score shows on the box
model.model.names[0] = ""


def detect_image(image, conf_threshold, iou_threshold):
    if image is None:
        return None, "Please upload an image first."

    results = model.predict(
        source=image,
        conf=conf_threshold,
        iou=iou_threshold,
        device="cpu",
        verbose=False
    )

    annotated_img = results[0].plot(pil=True)

    boxes = results[0].boxes
    if len(boxes) == 0:
        summary = "No detections above the selected confidence threshold."
    else:
        lines = [f"Total Detections: {len(boxes)}\n"]
        for i, box in enumerate(boxes, start=1):
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
            lines.append(f"{i}. Landmine — Confidence: {conf:.2%} | Box: [{x1}, {y1}, {x2}, {y2}]")
        summary = "\n".join(lines)

    return annotated_img, summary


def detect_video(video_path, conf_threshold, iou_threshold):
    if video_path is None:
        return None, "Please upload a video file first."

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Error: Could not open the uploaded video file."

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

    # Create a temporary H.264 MP4 file that browsers can natively play
    temp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    output_path = temp_out.name
    temp_out.close()

    writer = imageio.get_writer(output_path, fps=fps, codec="libx264", quality=8)

    total_frames = 0
    frames_with_detections = 0
    total_detections = 0
    max_conf = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        results = model.predict(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            device="cpu",
            verbose=False
        )

        boxes = results[0].boxes
        if len(boxes) > 0:
            frames_with_detections += 1
            total_detections += len(boxes)
            frame_max = float(boxes.conf.max())
            if frame_max > max_conf:
                max_conf = frame_max

        # Convert OpenCV BGR frame to RGB for imageio H.264 writer
        annotated_bgr = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        writer.append_data(annotated_rgb)

    cap.release()
    writer.close()

    if total_detections == 0:
        summary = f"Processed {total_frames} frames. No landmines detected above the selected confidence threshold."
    else:
        summary = (
            f"Video Processing Complete:\n"
            f"- Total Frames Processed: {total_frames}\n"
            f"- Frames with Detections: {frames_with_detections}\n"
            f"- Total Bounding Boxes Drawn: {total_detections}\n"
            f"- Highest Confidence Score: {max_conf:.2%}"
        )

    return output_path, summary


# Grab up to 4 sample validation images for quick click-to-test
sample_paths = glob.glob(os.path.join("dataset", "valid", "images", "*"))[:4]
examples = [[path, 0.25, 0.45] for path in sample_paths]

# Tab 1: Upload Image Interface
image_tab = gr.Interface(
    fn=detect_image,
    inputs=[
        gr.Image(type="pil", sources=["upload", "clipboard"], label="Upload Image"),
        gr.Slider(minimum=0.05, maximum=0.95, value=0.25, step=0.05, label="Confidence Threshold"),
        gr.Slider(minimum=0.10, maximum=0.95, value=0.45, step=0.05, label="IoU Threshold")
    ],
    outputs=[
        gr.Image(type="pil", label="Detection Output"),
        gr.Textbox(label="Detection Details", lines=6)
    ],
    examples=examples if examples else None,
    flagging_mode="never"
)

# Tab 2: Upload Video Interface
video_tab = gr.Interface(
    fn=detect_video,
    inputs=[
        gr.Video(sources=["upload"], label="Upload Video (.mp4, .avi, .mov)"),
        gr.Slider(minimum=0.05, maximum=0.95, value=0.35, step=0.05, label="Confidence Threshold"),
        gr.Slider(minimum=0.10, maximum=0.95, value=0.45, step=0.05, label="IoU Threshold")
    ],
    outputs=[
        gr.Video(label="Annotated Output Video"),
        gr.Textbox(label="Video Detection Summary", lines=6)
    ],
    flagging_mode="never"
)

# Combine both tabs into one clean app
demo = gr.TabbedInterface(
    interface_list=[image_tab, video_tab],
    tab_names=["Upload Image", "Upload Video"],
    title="Landmine Detection System (YOLO11)"
)

if __name__ == "__main__":
    demo.launch(inbrowser=True, share=False)