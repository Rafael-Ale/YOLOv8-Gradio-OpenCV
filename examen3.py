import os
import tempfile
import cv2 as cv
import gradio as gr  # type: ignore
from yolov8 import (
    load_image,
    load_yolo,
    detect_objects_yolo,
    get_box_dimensions_yolo,
    draw_labels_yolo,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model, classes, colors, output_layers = load_yolo(
    onnx_path=os.path.join(BASE_DIR, "yolov8n.onnx"),
    names_path=os.path.join(BASE_DIR, "coco.names"),
)


def img_inf(img):
    if img is None:
        return None

    image, height, width, _ = load_image(img)
    _, outputs = detect_objects_yolo(image, model, output_layers)
    boxes, confs, class_ids = get_box_dimensions_yolo(outputs, height, width)
    image = draw_labels_yolo(boxes, confs, colors, class_ids, classes, image)
    return cv.cvtColor(image, cv.COLOR_BGR2RGB)


image_examples = [
    [os.path.join(BASE_DIR, "sample", "Estudiante1.jpeg")],
]
image_examples = [ex for ex in image_examples if os.path.exists(ex[0])] or None

inputs_image = gr.Image(type="filepath", label="Input image")
outputs_image = gr.Image(type="numpy", label="Output Image")
interface_image = gr.Interface(
    fn=img_inf,
    inputs=inputs_image,
    outputs=outputs_image,
    title="Image Inference (YOLOv8)",
    description="Upload your photo",
    examples=image_examples,
    cache_examples=False,
)


def vid_inf(vid):
    if vid is None:
        yield None, None
        return

    cap = cv.VideoCapture(vid)
    if not cap.isOpened():
        raise gr.Error("No se pudo abrir el video.")

    frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS) or 30

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    output_video = tmp.name
    tmp.close()

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    out = cv.VideoWriter(output_video, fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
        cap.release()
        raise gr.Error("No se pudo crear el video de salida.")

    last_rgb = None
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        height, width, _ = frame.shape
        _, outputs = detect_objects_yolo(frame, model, output_layers)
        boxes, confs, class_ids = get_box_dimensions_yolo(outputs, height, width)
        frame = draw_labels_yolo(boxes, confs, colors, class_ids, classes, frame)
        out.write(frame)

        frame_idx += 1
        last_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        if frame_idx % 5 == 0:
            yield last_rgb, None

    cap.release()
    out.release()
    yield last_rgb, output_video


video_examples = [
    [os.path.join(BASE_DIR, "sample", "Estudiante.mp4")],
    [os.path.join(BASE_DIR, "sample", "Estudiante2.mp4")],
]
video_examples = [ex for ex in video_examples if os.path.exists(ex[0])] or None

input_video = gr.Video(sources=["upload"], label="Input Video")
output_frame = gr.Image(type="numpy", label="Output Frames")
output_video_file = gr.Video(label="Output Video")
interface_video = gr.Interface(
    fn=vid_inf,
    inputs=input_video,
    outputs=[output_frame, output_video_file],
    title="Video Inference (YOLOv8)",
    description="Upload your video and see the YOLOv8 detection results!",
    examples=video_examples,
    cache_examples=False,
)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    gr.TabbedInterface(
        [interface_image, interface_video],
        tab_names=["Image", "Video"],
        title="Gradio x OpenCV-DNN (YOLOv8)",
    ).queue().launch(server_name="0.0.0.0", server_port=port)