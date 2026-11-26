import cv2 as cv
import gradio as gr # type: ignore
from yolov8 import(
    load_image,
    load_yolo,
    detect_objects_yolo,
    get_box_dimensions_yolo,
    draw_labels_yolo,
)
