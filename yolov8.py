import os
import cv2 as cv
import numpy as np

def ensure_model_files(onnx_path="yolov8n.onnx", names_path="coco.names"):
    if os.path.exists(onnx_path) and os.path.exists(names_path):
        return
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    if not os.path.exists(onnx_path):
        model.export(format="onnx", imgsz=640, opset=12, simplify=True)
        if onnx_path != "yolov8n.onnx" and os.path.exists("yolov8n.onnx"):
            os.replace("yolov8n.onnx", onnx_path)
    if not os.path.exists(names_path):
        with open(names_path, "w", encoding="utf-8") as f:
            for idx in range(len(model.names)):
                f.write(model.names[idx] + "\n")


def load_yolo(onnx_path="yolov8n.onnx", names_path="coco.names"):
    ensure_model_files(onnx_path, names_path)
    net = cv.dnn.readNetFromONNX(onnx_path)
    with open(names_path, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]
    
    output_layers = net.getUnconnectedOutLayersNames()
    colors = np.random.uniform(0, 255, size=(len(classes),3))
    return net, classes, colors, output_layers


def load_image(img_input):
    img =cv.imread(img_input)
     
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {img_input}")
        
    height, width, channels = img.shape
    return img, height, width, channels


def start_webcam():
    cap = cv.VideoCapture(0)
    return cap


def display_blob(blob):
    for b in blob:
        for n, imgb in enumerate(b):
            cv.imshow(str(n), imgb)

def detect_objects_yolo(img, net, outputlayers):
    blob = cv.dnn.blobFromImage(
        img,
        scalefactor= 1/255.0,
        size=(640, 640),
        mean=(0,0,0),
        swapRB = True,
        crop =False,
    )
    net.setInput(blob)
    outputs = net.forward(outputlayers)
    return blob, outputs

def get_box_dimensions_yolo(outputs, height, width, conf_threshold=0.45):
    preds = np.squeeze(outputs[0]).T
    scores = preds[:, 4:]
    max_scores = np.max(scores, axis=1)
    mask = max_scores > conf_threshold

    if not np.any(mask):
        return [], [], []

    preds = preds[mask]
    confs = max_scores[mask].astype(float).tolist()
    class_ids = np.argmax(scores[mask], axis=1).astype(int).tolist()

    x_scale = width / 640.0
    y_scale = height / 640.0

    center_x = preds[:, 0] * x_scale
    center_y = preds[:, 1] * y_scale
    w = preds[:, 2] * x_scale
    h = preds[:, 3]* y_scale
    x = (center_x - w / 2).astype(int)
    y = (center_y - h / 2).astype(int)


    boxes = np.column_stack([x,y, w.astype(int), h.astype(int)]).tolist()
    return boxes, confs, class_ids


def draw_labels_yolo(boxes, confs, colors, class_ids, classes, img):
    indexes = cv.dnn.NMSBoxes(boxes, confs, 0.45, 0.4)
    font = cv.FONT_HERSHEY_SIMPLEX

    if len(indexes) > 0:
        for i in np.array(indexes).flatten():
            x, y, w, h = boxes[i]
            label = f"{classes[class_ids[i]]}{confs[i]:.2f}"
            color = tuple(int(c) for c in colors[class_ids[i]])
            cv.rectangle(img, (x,y), (x+w, y+h), color, 2)
            cv.putText(img, label, (x, max(y-8, 15)), font, 0.6, color, 2)
    return img

# MODEL, CLASSES, COLORS, OUTPUT_LAYERS = load_yolo()

# def image_detect_yolo(img_input):
#     image, height, width, channels = load_image(img_input)
#     blob, outputs = detect_objects_yolo(image, MODEL, OUTPUT_LAYERS)
#     boxes, confs, class_ids = get_box_dimensions_yolo(outputs, height, width)
#     image = draw_labels_yolo(boxes, confs, COLORS, class_ids, CLASSES, image)

#     return cv.cvtColor(image, cv.COLOR_BGR2RGB)
