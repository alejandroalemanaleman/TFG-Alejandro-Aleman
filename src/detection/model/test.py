from ultralytics import YOLO, RTDETR
from pathlib import Path
import numpy as np
from ultralytics.utils.metrics import smooth
import pandas as pd


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================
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
# MATRIZ DE CONFUSIÓN PROPIA CON conf_opt E IoU=0.50
# ============================================================

def box_yolo_to_xyxy_norm(box):
    """
    Convierte una caja YOLO normalizada (x_c, y_c, w, h) a formato xyxy normalizado.
    """
    cls, x_c, y_c, w, h, conf = box

    x1 = x_c - w / 2
    y1 = y_c - h / 2
    x2 = x_c + w / 2
    y2 = y_c + h / 2

    return np.array([x1, y1, x2, y2], dtype=float)


def calcular_iou(box_a, box_b):
    """
    Calcula IoU entre dos cajas en formato xyxy.
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])

    union = area_a + area_b - inter_area

    if union == 0:
        return 0.0

    return inter_area / union


def calcular_matriz_confusion_deteccion(img_dir, gt_dir, pred_dir, conf_umbral, iou_umbral=0.50):
    """
    Calcula TP, FP y FN para detección de una sola clase usando:
    - predicciones ya generadas por model.predict()
    - ground truth en formato YOLO
    - emparejamiento uno a uno por IoU

    Convención de matriz:
        [[TP, FP],
         [FN, 0]]
    """
    TP = 0
    FP = 0
    FN = 0

    extensiones = [".jpg", ".jpeg", ".png"]

    for img_path in img_dir.iterdir():

        if img_path.suffix.lower() not in extensiones:
            continue

        gt_txt = gt_dir / f"{img_path.stem}.txt"
        pred_txt = pred_dir / f"{img_path.stem}.txt"

        gt_boxes_raw = leer_yolo_txt(gt_txt, tiene_conf=False)
        pred_boxes_raw = leer_yolo_txt(pred_txt, tiene_conf=True)

        # Filtrar predicciones por confianza, por seguridad.
        # Si has hecho predict(conf=conf_opt), ya deberían venir filtradas.
        pred_boxes_raw = [
            box for box in pred_boxes_raw
            if box[5] is not None and box[5] >= conf_umbral
        ]

        gt_boxes = [box_yolo_to_xyxy_norm(box) for box in gt_boxes_raw]
        pred_boxes = [box_yolo_to_xyxy_norm(box) for box in pred_boxes_raw]

        gt_usadas = set()

        # Ordenar predicciones por confianza descendente
        pred_indices = sorted(
            range(len(pred_boxes_raw)),
            key=lambda i: pred_boxes_raw[i][5],
            reverse=True
        )

        for pred_idx in pred_indices:
            pred_box = pred_boxes[pred_idx]

            mejor_iou = 0.0
            mejor_gt_idx = None

            for gt_idx, gt_box in enumerate(gt_boxes):

                if gt_idx in gt_usadas:
                    continue

                iou = calcular_iou(pred_box, gt_box)

                if iou > mejor_iou:
                    mejor_iou = iou
                    mejor_gt_idx = gt_idx

            if mejor_iou >= iou_umbral and mejor_gt_idx is not None:
                TP += 1
                gt_usadas.add(mejor_gt_idx)
            else:
                FP += 1

        # Las GT no emparejadas son falsos negativos
        FN += len(gt_boxes) - len(gt_usadas)

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    matriz = np.array([
        [TP, FP],
        [FN, 0]
    ])

    return matriz, TP, FP, FN, precision, recall, f1


# ---------------- MAIN ----------------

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
        model_name_gen = "YOLO"
    else:
        model_name_gen = "RT-DETR"

    model_path = Path(
        f"/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/detection/results/training/{model_name_gen}/{model_name}/weights/best.pt"
    )

    base_dir = Path(
        "/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/detection/final/capturas_fase1_tip_amb_reducido_revisado_rect"
    )

    test_dir = base_dir / "test"
    img_dir = test_dir / "images"
    gt_dir = test_dir / "labels"

    data_yaml = Path(
        f"/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/src/detection/training/YOLO/palmeras.yaml"
    )

    testing_root = Path(
        f"/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/detection/results/testing/modelos_finales"
    )

    output_dir = testing_root / model_name
    val_dir_name = "validacion"
    pred_dir_name = "predicciones_txt"

    compare_dir = output_dir / "comparacion_gt_vs_pred"
    metricas_path = output_dir / "metricas_test.txt"

    output_dir.mkdir(parents=True, exist_ok=True)
    compare_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # CARGAR MODELO
    # ============================================================
    if model_name_gen == "YOLO":
        model = YOLO(str(model_path))
    elif model_name_gen == "RT-DETR":
        model = RTDETR(str(model_path))

    # ============================================================
    # 1) VALIDACIÓN - MÉTRICAS OFICIALES
    # ============================================================

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        iou=0.7,
        project=str(output_dir),
        name=val_dir_name,
        exist_ok=True,
        plots=True
    )

    print("\n========== MÉTRICAS TEST ==========")
    print("mAP50:", metrics.box.map50)
    print("mAP75:", metrics.box.map75)
    print("mAP50-95:", metrics.box.map)
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print(metrics.confusion_matrix)
    print(metrics.confusion_matrix.matrix)
    print(metrics.summary())


    # ============================================================
    # EXPORTAR CURVAS P/R/F1 POR UMBRAL DE CONFIANZA
    # ============================================================
    curves = {}

    for x, y, xlabel, ylabel in metrics.curves_results:
        # Nos quedamos con las curvas que tienen eje X = Confidence
        if xlabel == "Confidence":
            curves[ylabel] = {
                "x": np.asarray(x),
                "y": np.asarray(y)
            }

    conf = curves["F1"]["x"]

    p_curve = curves["Precision"]["y"]
    r_curve = curves["Recall"]["y"]
    f1_curve = curves["F1"]["y"]

    # En tu caso solo hay una clase: palmera.
    # Aun así, Ultralytics guarda las curvas con forma (n_clases, n_puntos)
    p_curve = p_curve[0]
    r_curve = r_curve[0]
    f1_curve = f1_curve[0]

    df_curvas = pd.DataFrame({
        "confianza": conf,
        "precision": p_curve,
        "recall": r_curve,
        "f1": f1_curve
    })

    # Índice del máximo F1, usando el mismo suavizado que Ultralytics
    idx_max_f1 = int(smooth(f1_curve, 0.1).argmax())

    df_curvas["es_max_f1"] = False
    df_curvas.loc[idx_max_f1, "es_max_f1"] = True

    df_curvas["clase"] = "palmera"

    conf_opt = float(conf[idx_max_f1])
    precision_opt = float(p_curve[idx_max_f1])
    recall_opt = float(r_curve[idx_max_f1])
    f1_opt = float(f1_curve[idx_max_f1])

    print("Confianza óptima:", conf_opt)
    print("Precision en ese punto:", precision_opt)
    print("Recall en ese punto:", recall_opt)
    print("F1 óptimo:", f1_opt)

    with open(metricas_path, "w", encoding="utf-8") as f:
        f.write("========== MÉTRICAS TEST ==========\n")
        f.write(f"Modelo: {model_path}\n")
        f.write(f"Dataset: {data_yaml}\n\n")
        f.write(f"mAP50: {metrics.box.map50}\n")
        f.write(f"mAP75: {metrics.box.map75}\n")
        f.write(f"mAP50-95: {metrics.box.map}\n")
        f.write(f"Precision oficial: {metrics.box.mp}\n")
        f.write(f"Recall oficial: {metrics.box.mr}\n")
        f.write(f"Umbral óptimo F1: {conf_opt}\n")
        f.write(f"Precision en umbral óptimo: {precision_opt}\n")
        f.write(f"Recall en umbral óptimo: {recall_opt}\n")
        f.write(f"F1 óptimo: {f1_opt}\n")
        f.write("\nMatriz de confusión Ultralytics:\n")
        f.write(str(metrics.confusion_matrix.matrix))
        f.write("\n")


    save_dir = Path(metrics.save_dir)
    csv_path = save_dir / "curvas_confianza_precision_recall_f1.csv"

    df_curvas.to_csv(csv_path, index=False)

    # -- Obtenemos las predicciones para poder obtener los resaultados cualtativos --

    model.predict(
        source=str(img_dir),
        save=False,
        save_txt=True,
        save_conf=True,
        show_labels=False,
        show_conf=False,
        iou=0.7,
        conf=conf_opt,
        project=str(output_dir),
        name=pred_dir_name,
        exist_ok=True
    )

    pred_dir = output_dir / pred_dir_name / "labels"



    matriz_custom, TP, FP, FN, precision_custom, recall_custom, f1_custom = calcular_matriz_confusion_deteccion(
        img_dir=img_dir,
        gt_dir=gt_dir,
        pred_dir=pred_dir,
        conf_umbral=conf_opt,
        iou_umbral=0.50
    )

    print("\n========== MATRIZ PROPIA conf_opt + IoU=0.50 ==========")
    print(matriz_custom)
    print("TP:", TP)
    print("FP:", FP)
    print("FN:", FN)
    print("Precision custom:", precision_custom)
    print("Recall custom:", recall_custom)
    print("F1 custom:", f1_custom)

    matriz_custom_path = output_dir / "matriz_confusion_custom_conf_opt_iou50.txt"

    with open(matriz_custom_path, "w", encoding="utf-8") as f:
        f.write("========== MATRIZ DE CONFUSIÓN PROPIA ==========\n")
        f.write(f"conf_umbral: {conf_opt}\n")
        f.write("iou_umbral_evaluacion: 0.50\n\n")
        f.write("Convención:\n")
        f.write("[[TP, FP],\n")
        f.write(" [FN, 0]]\n\n")
        f.write(str(matriz_custom))
        f.write("\n\n")
        f.write(f"TP: {TP}\n")
        f.write(f"FP: {FP}\n")
        f.write(f"FN: {FN}\n")
        f.write(f"Precision custom: {precision_custom}\n")
        f.write(f"Recall custom: {recall_custom}\n")
        f.write(f"F1 custom: {f1_custom}\n")

    print("Matriz propia guardada en:", matriz_custom_path)