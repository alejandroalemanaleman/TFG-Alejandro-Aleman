from ultralytics import YOLO, RTDETR

model_names = [
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolov8l",
    "yolo11n",
    "yolo11s",
    "yolo11m",
    "yolo11l",
    "yolo26n",
    "yolo26s",
    "yolo26m",
    "yolo26l",
    "rtdetr-l",
    "rtdetr-x",
]

for model_name in model_names:
    if "yolo" in model_name:
        model = YOLO(model_name+".pt")

        model.train(
            data="/home/alejandroaleman/TFG/src/YOLO/palmeras.yaml",
            epochs=500,
            patience=30,
            imgsz=800,
            batch=8,
            workers=2,
            cache="disk",
            device=0,
            plots=True,
            amp=True,
            cos_lr=True,
            close_mosaic=10,
            name=model_name,
        )

    else:
        model = RTDETR(model_name+".pt")
        model.train(
            data="/home/alejandroaleman/TFG/src/RT-DETR/palmeras.yaml",
            epochs=500,
            patience=30,
            imgsz=800,
            batch=8,
            workers=2,
            cache="disk",
            device=0,
            plots=True,
            amp=True,
            cos_lr=True,
            close_mosaic=10,
            name=model_name,
        )
