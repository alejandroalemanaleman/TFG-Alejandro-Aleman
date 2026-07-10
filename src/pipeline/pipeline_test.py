
from pathlib import Path
import json
import cv2
import pandas as pd
import torch
import torch.nn as nn
import math
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from ultralytics import YOLO

try:
    from ultralytics import RTDETR
except ImportError:
    RTDETR = None


# ============================================================
# RUTAS
# ============================================================

DETECTOR_WEIGHTS = "../../data/modelos/rt-detr-x.pt"

CLASSIFIER_WEIGHTS = "../../data/modelos/resnet-34.pth"
CLASS_TO_IDX_JSON = "class_to_idx.json"

TEST_IMAGES_DIR = "../../data/capturas_aereas_palmeras"

# Carpeta con un CSV por imagen.
# Cada CSV debe tener el mismo nombre base que la imagen.
datos_dir = "../../data/capturas_aereas_palmeras"

# Para evaluar imágenes espcíficas del directorio, sino comentar las dos lineas debajo
IMAGE_NAMES = [
    "tip_ud_mun_MOGA╠üN_UL_27.762190_-15.681617_LR_27.761403_-15.680342.png",
]
# Para evaluar todas las imágenes  del directorio
archivos_png = Path(datos_dir).glob('*.png')
IMAGE_NAMES = [archivo.name for archivo in archivos_png]

OUTPUT_DIR = f"../../data/resultados/pipeline_test"


MAX_IMAGES = 80


# ============================================================
# PARÁMETROS
# ============================================================

DETECTION_CONF = 0.68468
NMS_IOU = 0.70
MATCH_IOU_EVAL = 0.25
MAX_CENTER_DIST_NORM = 1.25
# IoU para decir que una detección del modelo coincide con una caja real del CSV.


SAVE_CROPS = True


# ============================================================
# DISPOSITIVO
# ============================================================

if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


# ============================================================
# UTILIDADES DE CLASES
# ============================================================

def normalize_pred_class(value):
    value = str(value).strip().lower()
    value = value.replace(" ", "_").replace("-", "_")

    if "no_canaria" in value or "datil" in value or "hibr" in value:
        return "no_canaria"

    if "canaria" in value:
        return "canaria"

    return value


def map_hibrid_de_to_class(value):
    """
    Convierte el campo Hibrid_de del CSV en canaria / no_canaria / None.

    None significa que no se evalúa la clasificación:
    - Palmera nueva
    - valores vacíos
    - valores desconocidos
    """
    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    if text == "":
        return None

    if "palmera nueva" in text:
        return None

    if "canaria" in text:
        return "canaria"

    if "datil" in text or "dátil" in text:
        return "no_canaria"

    if "hibr" in text or "híbr" in text:
        return "no_canaria"

    return None


# ============================================================
# CAJAS
# ============================================================

def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h

    return [x1, y1, x2, y2]


def clip_box(box, img_w, img_h):
    x1, y1, x2, y2 = box

    x1 = max(0, min(int(round(x1)), img_w - 1))
    y1 = max(0, min(int(round(y1)), img_h - 1))
    x2 = max(0, min(int(round(x2)), img_w - 1))
    y2 = max(0, min(int(round(y2)), img_h - 1))

    return [x1, y1, x2, y2]


def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)

    inter = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - inter

    if union == 0:
        return 0.0

    return inter / union

def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def normalized_center_distance(box_a, box_b):
    """
    Distancia entre centros normalizada por la diagonal de la caja real.
    """
    ax, ay = box_center(box_a)
    bx, by = box_center(box_b)

    x1, y1, x2, y2 = box_b
    diag = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    if diag == 0:
        return float("inf")

    return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2) / diag

# ============================================================
# DETECTOR
# ============================================================

def load_detector():
    weights_lower = DETECTOR_WEIGHTS.lower()

    if "rtdetr" in weights_lower or "rt-detr" in weights_lower:
        if RTDETR is None:
            raise ImportError("No se pudo importar RTDETR desde ultralytics.")
        print("Cargando detector como RT-DETR...")
        return RTDETR(DETECTOR_WEIGHTS)

    print("Cargando detector como YOLO...")
    return YOLO(DETECTOR_WEIGHTS)


def run_detector(detector, image_path):
    results = detector.predict(
        source=str(image_path),
        conf=DETECTION_CONF,
        iou=NMS_IOU,
        device=DEVICE,
        verbose=False,
    )

    result = results[0]
    detections = []

    if result.boxes is None:
        return detections

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    for det_id, (box, conf) in enumerate(zip(boxes, confs)):
        detections.append({
            "det_id": det_id,
            "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
            "det_conf": float(conf),
        })

    return detections


# ============================================================
# CLASIFICADOR RESNET34
# ============================================================

def build_resnet34(num_classes=2):
    model = models.resnet34(weights=None)
    num_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, num_classes)
    )

    return model


def load_classifier():
    with open(CLASS_TO_IDX_JSON, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    idx_to_class = {int(idx): name for name, idx in class_to_idx.items()}

    checkpoint = torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE)

    model = build_resnet34(num_classes=len(class_to_idx))

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    clean_state_dict = {}

    for key, value in state_dict.items():
        new_key = key

        if new_key.startswith("module."):
            new_key = new_key.replace("module.", "", 1)

        if new_key.startswith("model."):
            new_key = new_key.replace("model.", "", 1)

        clean_state_dict[new_key] = value

    model.load_state_dict(clean_state_dict)
    model.to(DEVICE)
    model.eval()

    return model, idx_to_class


def get_classifier_transform():
    return transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


@torch.no_grad()
def classify_crop(crop_bgr, classifier, transform, idx_to_class):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)

    x = transform(pil_img).unsqueeze(0).to(DEVICE)

    logits = classifier(x)
    probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs).item())
    pred_conf = float(probs[pred_idx].item())

    pred_class = normalize_pred_class(idx_to_class[pred_idx])

    return pred_class, pred_conf


# ============================================================
# GROUND TRUTH DESDE CSV POR IMAGEN
# ============================================================

def load_csv_gt_for_image(image_path, img_w, img_h):
    csv_path = Path(datos_dir) / f"{image_path.stem}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"No existe CSV para la imagen: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = [
        "palm_uid",
        "Hibrid_de",
        "bbox_x_norm",
        "bbox_y_norm",
        "bbox_w_norm",
        "bbox_h_norm",
    ]

    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Faltan columnas en {csv_path.name}: {missing}")

    gt_known = []
    gt_unknown = []

    for idx, row in df.iterrows():
        box = yolo_to_xyxy(
            float(row["bbox_x_norm"]),
            float(row["bbox_y_norm"]),
            float(row["bbox_w_norm"]),
            float(row["bbox_h_norm"]),
            img_w,
            img_h,
        )

        box = clip_box(box, img_w, img_h)

        gt_class = map_hibrid_de_to_class(row["Hibrid_de"])

        obj = {
            "gt_id": idx,
            "palm_uid": row["palm_uid"],
            "box": box,
            "hibrid_de": row["Hibrid_de"],
            "gt_class": gt_class,
        }

        if gt_class is None:
            gt_unknown.append(obj)
        else:
            gt_known.append(obj)

    return gt_known, gt_unknown


# ============================================================
# EMPAREJAMIENTO DETECCIONES VS CSV
# ============================================================

def match_detections_to_csv_gt(detections, gt_known, gt_unknown):
    """
    Empareja detecciones con las cajas reales del CSV.

    Para evitar falsos FP/FN por pequeñas diferencias entre cajas, usa dos criterios:
    - IoU suficiente.
    - Centro de la detección cercano al centro de la caja real.

    Las cajas con clase conocida se evalúan.
    Las cajas con clase desconocida o 'Palmera nueva' se ignoran en clasificación.
    """

    matches = []
    used_gt = set()

    gt_all = []

    for idx, gt in enumerate(gt_known):
        gt_all.append({
            "kind": "known_gt",
            "idx": idx,
            "box": gt["box"],
        })

    for idx, gt in enumerate(gt_unknown):
        gt_all.append({
            "kind": "unknown_gt",
            "idx": idx,
            "box": gt["box"],
        })

    detections_order = sorted(
        range(len(detections)),
        key=lambda i: detections[i]["det_conf"],
        reverse=True,
    )

    for det_idx in detections_order:
        det_box = detections[det_idx]["box"]

        best_candidate = None
        best_score = -1.0

        for global_gt_idx, gt in enumerate(gt_all):
            if global_gt_idx in used_gt:
                continue

            current_iou = box_iou(det_box, gt["box"])
            center_dist_norm = normalized_center_distance(det_box, gt["box"])

            # Se acepta si tiene suficiente IoU o si el centro está suficientemente cerca.
            valid_match = (
                current_iou >= MATCH_IOU_EVAL or
                center_dist_norm <= MAX_CENTER_DIST_NORM
            )

            if not valid_match:
                continue

            # Puntuación combinada.
            # Prioriza IoU, pero permite recuperar casos donde la caja está desplazada.
            center_score = max(0.0, 1.0 - center_dist_norm / MAX_CENTER_DIST_NORM)
            score = current_iou + 0.35 * center_score

            if score > best_score:
                best_score = score
                best_candidate = {
                    "global_gt_idx": global_gt_idx,
                    "kind": gt["kind"],
                    "idx": gt["idx"],
                    "iou": current_iou,
                    "center_dist_norm": center_dist_norm,
                }

        if best_candidate is not None:
            used_gt.add(best_candidate["global_gt_idx"])

            matches.append({
                "det_idx": det_idx,
                "match_type": best_candidate["kind"],
                "gt_idx": best_candidate["idx"],
                "iou": best_candidate["iou"],
                "center_dist_norm": best_candidate["center_dist_norm"],
            })

        else:
            matches.append({
                "det_idx": det_idx,
                "match_type": "fp",
                "gt_idx": None,
                "iou": 0.0,
                "center_dist_norm": None,
            })

    unmatched_known = []

    for idx, gt in enumerate(gt_known):
        found = False

        for global_gt_idx in used_gt:
            used_gt_obj = gt_all[global_gt_idx]

            if used_gt_obj["kind"] == "known_gt" and used_gt_obj["idx"] == idx:
                found = True
                break

        if not found:
            unmatched_known.append(idx)

    return matches, unmatched_known


# ============================================================
# DIBUJO
# ============================================================

def draw_text_with_background(img, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2

    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    y = max(y, th + 10)

    cv2.rectangle(
        img,
        (x, y - th - 8),
        (x + tw + 8, y + baseline),
        color,
        -1,
    )

    cv2.putText(
        img,
        text,
        (x + 4, y - 4),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_box(img, box, label, color, thickness=2):
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    draw_text_with_background(img, label, x1, y1, color)


# ============================================================
# EVALUACIÓN DE UNA IMAGEN
# ============================================================

def evaluate_image(image_path, detector, classifier, transform, idx_to_class, output_dir):
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")

    img_h, img_w = image.shape[:2]

    gt_known, gt_unknown = load_csv_gt_for_image(image_path, img_w, img_h)

    detections = run_detector(detector, image_path)

    for det in detections:
        det["box"] = clip_box(det["box"], img_w, img_h)

    matches, unmatched_known = match_detections_to_csv_gt(
        detections,
        gt_known,
        gt_unknown,
    )

    pred_image = image.copy()
    eval_image = image.copy()

    rows = []

    tp_detection_known = 0
    fp_detection = 0
    fn_detection_known = len(unmatched_known)

    ignored_unknown = 0

    cls_evaluable = 0
    cls_correct = 0
    cls_wrong = 0

    # Colores BGR
    color_canaria = (0, 180, 0)
    color_no_canaria = (0, 140, 255)

    color_ok = (0, 180, 0)
    color_error = (0, 0, 255)
    color_unknown = (255, 120, 0)
    color_fp = (180, 0, 180)
    color_fn = (0, 180, 255)

    crops_dir = output_dir / "crops"

    if SAVE_CROPS:
        crops_dir.mkdir(parents=True, exist_ok=True)

    for match in matches:
        det = detections[match["det_idx"]]
        x1, y1, x2, y2 = det["box"]

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            pred_class = "crop_invalido"
            pred_conf = 0.0
        else:
            pred_class, pred_conf = classify_crop(
                crop,
                classifier,
                transform,
                idx_to_class,
            )

        if SAVE_CROPS and crop.size != 0:
            crop_name = f"{image_path.stem}_det_{det['det_id']}_{pred_class}_{pred_conf:.2f}.png"
            cv2.imwrite(str(crops_dir / crop_name), crop)

        pred_color = color_canaria if pred_class == "canaria" else color_no_canaria

        draw_box(
            pred_image,
            det["box"],
            f"{pred_class} {pred_conf:.2f}",
            pred_color,
        )

        if match["match_type"] == "known_gt":
            tp_detection_known += 1
            cls_evaluable += 1

            gt = gt_known[match["gt_idx"]]
            gt_class = gt["gt_class"]

            class_ok = pred_class == gt_class

            if class_ok:
                cls_correct += 1
                eval_label = f"OK | {pred_class}"
                eval_color = color_ok
                classification_status = "ok"
            else:
                cls_wrong += 1
                eval_label = f"ERROR | real: {gt_class} | pred: {pred_class}"
                eval_color = color_error
                classification_status = "classification_error"

            draw_box(eval_image, det["box"], eval_label, eval_color)

            detection_status = "tp_known"
            palm_uid = gt["palm_uid"]
            hibrid_de = gt["hibrid_de"]

        elif match["match_type"] == "unknown_gt":
            ignored_unknown += 1

            gt = gt_unknown[match["gt_idx"]]

            draw_box(
                eval_image,
                det["box"],
                f"NO EVALUABLE | {gt['hibrid_de']} | pred: {pred_class}",
                color_unknown,
            )

            detection_status = "ignored_unknown_gt"
            classification_status = "not_evaluable_unknown_class"
            class_ok = None
            gt_class = None
            palm_uid = gt["palm_uid"]
            hibrid_de = gt["hibrid_de"]

        else:
            fp_detection += 1

            draw_box(
                eval_image,
                det["box"],
                f"FP_DETECTOR | pred: {pred_class}",
                color_fp,
            )

            detection_status = "fp"
            classification_status = "not_evaluable_fp"
            class_ok = None
            gt_class = None
            palm_uid = None
            hibrid_de = None

        rows.append({
            "image": image_path.name,
            "det_id": det["det_id"],
            "det_conf": det["det_conf"],
            "det_x1": det["box"][0],
            "det_y1": det["box"][1],
            "det_x2": det["box"][2],
            "det_y2": det["box"][3],
            "match_type": match["match_type"],
            "match_iou": match["iou"],
            "detection_status": detection_status,
            "palm_uid": palm_uid,
            "hibrid_de": hibrid_de,
            "gt_class": gt_class,
            "pred_class": pred_class,
            "pred_class_conf": pred_conf,
            "classification_status": classification_status,
            "classification_correct": class_ok,
        })

    # Palmeras con clase conocida no detectadas
    for gt_idx in unmatched_known:
        gt = gt_known[gt_idx]

        draw_box(
            eval_image,
            gt["box"],
            f"FN_NO_DETECTADA | real: {gt['gt_class']}",
            color_fn,
        )

        rows.append({
            "image": image_path.name,
            "det_id": None,
            "det_conf": None,
            "det_x1": None,
            "det_y1": None,
            "det_x2": None,
            "det_y2": None,
            "match_type": "fn_known_gt",
            "match_iou": None,
            "detection_status": "fn_known",
            "palm_uid": gt["palm_uid"],
            "hibrid_de": gt["hibrid_de"],
            "gt_class": gt["gt_class"],
            "pred_class": None,
            "pred_class_conf": None,
            "classification_status": "not_evaluable_fn",
            "classification_correct": None,
        })

    output_dir.mkdir(parents=True, exist_ok=True)

    pred_path = output_dir / f"{image_path.stem}_pipeline_pred.png"
    eval_path = output_dir / f"{image_path.stem}_pipeline_eval.png"

    cv2.imwrite(str(pred_path), pred_image)
    cv2.imwrite(str(eval_path), eval_image)

    summary = {
        "image": image_path.name,
        "gt_known_total": len(gt_known),
        "gt_unknown_total": len(gt_unknown),
        "detections_total": len(detections),
        "tp_detection_known": tp_detection_known,
        "fp_detection": fp_detection,
        "fn_detection_known": fn_detection_known,
        "ignored_unknown_gt": ignored_unknown,
        "classification_evaluable": cls_evaluable,
        "classification_correct": cls_correct,
        "classification_wrong": cls_wrong,
        "pred_image": str(pred_path),
        "eval_image": str(eval_path),
    }

    return rows, summary


# ============================================================
# SELECCIÓN DE IMÁGENES
# ============================================================

def get_images_to_evaluate():
    images_dir = Path(TEST_IMAGES_DIR)

    if IMAGE_NAMES:
        return [images_dir / name for name in IMAGE_NAMES]

    exts = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]
    image_paths = []

    for ext in exts:
        image_paths.extend(images_dir.glob(ext))

    image_paths = sorted(image_paths)

    return image_paths[:MAX_IMAGES]


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"Dispositivo: {DEVICE}")

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Cargando detector...")
    detector = load_detector()

    print("Cargando clasificador...")
    classifier, idx_to_class = load_classifier()
    transform = get_classifier_transform()

    image_paths = get_images_to_evaluate()

    if not image_paths:
        raise RuntimeError("No se encontraron imágenes para evaluar.")

    all_rows = []
    summaries = []

    for image_path in image_paths:
        print(f"\nProcesando: {image_path.name}")

        rows, summary = evaluate_image(
            image_path=image_path,
            detector=detector,
            classifier=classifier,
            transform=transform,
            idx_to_class=idx_to_class,
            output_dir=output_dir,
        )

        all_rows.extend(rows)
        summaries.append(summary)

    detail_df = pd.DataFrame(all_rows)
    summary_df = pd.DataFrame(summaries)

    detail_csv = output_dir / "pipeline_detail.csv"
    summary_csv = output_dir / "pipeline_summary_by_image.csv"

    detail_df.to_csv(detail_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    total_known = int(summary_df["gt_known_total"].sum())
    total_unknown = int(summary_df["gt_unknown_total"].sum())
    total_det = int(summary_df["detections_total"].sum())

    tp_known = int(summary_df["tp_detection_known"].sum())
    fp = int(summary_df["fp_detection"].sum())
    fn_known = int(summary_df["fn_detection_known"].sum())
    ignored_unknown = int(summary_df["ignored_unknown_gt"].sum())

    cls_eval = int(summary_df["classification_evaluable"].sum())
    cls_correct = int(summary_df["classification_correct"].sum())
    cls_wrong = int(summary_df["classification_wrong"].sum())

    detection_precision_known = tp_known / (tp_known + fp) if (tp_known + fp) > 0 else 0.0
    detection_recall_known = tp_known / (tp_known + fn_known) if (tp_known + fn_known) > 0 else 0.0

    if detection_precision_known + detection_recall_known > 0:
        detection_f1_known = (
            2 * detection_precision_known * detection_recall_known /
            (detection_precision_known + detection_recall_known)
        )
    else:
        detection_f1_known = 0.0

    classification_acc = cls_correct / cls_eval if cls_eval > 0 else 0.0
    pipeline_recall_known = cls_correct / total_known if total_known > 0 else 0.0

    overall = {
        "gt_known_total": total_known,
        "gt_unknown_total": total_unknown,
        "detections_total": total_det,
        "tp_detection_known": tp_known,
        "fp_detection": fp,
        "fn_detection_known": fn_known,
        "ignored_unknown_gt": ignored_unknown,
        "detection_precision_known": detection_precision_known,
        "detection_recall_known": detection_recall_known,
        "detection_f1_known": detection_f1_known,
        "classification_evaluable": cls_eval,
        "classification_correct": cls_correct,
        "classification_wrong": cls_wrong,
        "classification_accuracy": classification_acc,
        "pipeline_recall_known": pipeline_recall_known,
    }

    overall_json = output_dir / "pipeline_overall_summary.json"

    with open(overall_json, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=4, ensure_ascii=False)

    print("\n==============================")
    print("RESUMEN GLOBAL DEL PIPELINE")
    print("==============================")
    print(f"Palmeras con clase conocida: {total_known}")
    print(f"Palmeras sin clase evaluable / nuevas: {total_unknown}")
    print(f"Detecciones totales: {total_det}")
    print(f"TP detección sobre clase conocida: {tp_known}")
    print(f"FP detección: {fp}")
    print(f"FN detección sobre clase conocida: {fn_known}")
    print(f"Detecciones ignoradas por clase desconocida: {ignored_unknown}")
    print(f"Precisión detección sobre GT conocido: {detection_precision_known:.3f}")
    print(f"Recall detección sobre GT conocido: {detection_recall_known:.3f}")
    print(f"F1 detección sobre GT conocido: {detection_f1_known:.3f}")
    print(f"Clasificaciones evaluables: {cls_eval}")
    print(f"Clasificaciones correctas: {cls_correct}")
    print(f"Clasificaciones erróneas: {cls_wrong}")
    print(f"Accuracy clasificación en pipeline: {classification_acc:.3f}")
    print(f"Recall pipeline completo sobre GT conocido: {pipeline_recall_known:.3f}")

    print("\nArchivos guardados:")
    print(detail_csv)
    print(summary_csv)
    print(overall_json)
    print(output_dir)


if __name__ == "__main__":
    main()