import cv2
from pathlib import Path


model_names = [
    "yolo11s",
    "yolo26s",
    "rtdetr-x",
]

for model_name in model_names:

    testing_root = Path("data/detection/results/testing/modelos_finales")
    output_dir = testing_root / model_name

    compare_dir = output_dir / "comparacion_gt_vs_pred"

    pred_dir_name = "predicciones_txt"
    pred_dir = output_dir / pred_dir_name / "labels"

    base_dir = Path("/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/detection/final/capturas_fase1_tip_amb_reducido_revisado_rect")
    test_dir = base_dir / "test"
    img_dir = test_dir / "images"
    gt_dir = test_dir / "labels"




    def leer_yolo_txt(txt_path, tiene_conf=False):
                boxes = []

                if not txt_path.exists():
                    return boxes

                with open(txt_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()

                        if len(parts) < 5:
                            continue

                        cls = int(float(parts[0]))
                        x_c = float(parts[1])
                        y_c = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])

                        conf = None
                        if tiene_conf and len(parts) >= 6:
                            conf = float(parts[5])

                        boxes.append((cls, x_c, y_c, w, h, conf))

                return boxes


    def yolo_a_xyxy(box, img_w, img_h):
        cls, x_c, y_c, w, h, conf = box

        x1 = int((x_c - w / 2) * img_w)
        y1 = int((y_c - h / 2) * img_h)
        x2 = int((x_c + w / 2) * img_w)
        y2 = int((y_c + h / 2) * img_h)

        return x1, y1, x2, y2, conf


    # ============================================================
    # 3) DIBUJAR GT VS PREDICCIÓN
    # Verde = real
    # Rojo = predicción
    # ============================================================
    extensiones = [".jpg", ".jpeg", ".png"]

    for img_path in img_dir.iterdir():

        if img_path.suffix.lower() not in extensiones:
            continue

        img = cv2.imread(str(img_path))

        if img is None:
            print(f"No se pudo leer la imagen: {img_path}")
            continue

        img_h, img_w = img.shape[:2]

        gt_txt = gt_dir / f"{img_path.stem}.txt"
        pred_txt = pred_dir / f"{img_path.stem}.txt"

        gt_boxes = leer_yolo_txt(gt_txt, tiene_conf=False)
        pred_boxes = leer_yolo_txt(pred_txt, tiene_conf=True)

        for box in gt_boxes:
            x1, y1, x2, y2, _ = yolo_a_xyxy(box, img_w, img_h)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                "REAL",
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1
            )

        for box in pred_boxes:
            x1, y1, x2, y2, conf = yolo_a_xyxy(box, img_w, img_h)

            texto = f"PRED {conf:.2f}" if conf is not None else "PRED"

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                img,
                texto,
                (x1, min(y2 + 15, img_h - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )

        out_path = compare_dir / img_path.name
        cv2.imwrite(str(out_path), img)
        
    print(f"{len(list(img_dir.glob('*png')))} imágenes procesadas y almacenadas en {str(compare_dir)}")