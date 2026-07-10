import os
import shutil
from dataclasses import dataclass
from typing import List, Tuple, Optional

import cv2 as cv
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


# ============================================================
# CONFIG GENERAL
# ============================================================

DEFAULT_AUTO_SIDE = 90

DONE_FOLDER = "done"
DISCARD_FOLDER = "descartados"
EXPORT_FOLDER = "export_yolo"

BBOX_X_COL = "bbox_x_norm"
BBOX_Y_COL = "bbox_y_norm"
BBOX_W_COL = "bbox_w_norm"
BBOX_H_COL = "bbox_h_norm"
BBOX_COLS = [BBOX_X_COL, BBOX_Y_COL, BBOX_W_COL, BBOX_H_COL]


# ============================================================
# DATA
# ============================================================

@dataclass
class BoxAnn:
    x1: int
    y1: int
    x2: int
    y2: int
    source: str = "manual"  # manual | auto
    row_idx: Optional[int] = None

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


# ============================================================
# YOLO / BOX HELPERS
# ============================================================

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def normalize_box_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    w: int,
    h: int
) -> Tuple[float, float, float, float]:
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    x1 = clamp(x1, 0, w - 1)
    x2 = clamp(x2, 0, w - 1)
    y1 = clamp(y1, 0, h - 1)
    y2 = clamp(y2, 0, h - 1)

    bw = x2 - x1
    bh = y2 - y1
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0

    return xc / w, yc / h, bw / w, bh / h


def denormalize_yolo(
    xc: float,
    yc: float,
    bw: float,
    bh: float,
    w: int,
    h: int
) -> Tuple[int, int, int, int]:
    xc *= w
    yc *= h
    bw *= w
    bh *= h

    x1 = int(round(xc - bw / 2.0))
    y1 = int(round(yc - bh / 2.0))
    x2 = int(round(xc + bw / 2.0))
    y2 = int(round(yc + bh / 2.0))

    return x1, y1, x2, y2


def box_contains_point(
    box: Tuple[int, int, int, int],
    pt: Tuple[int, int]
) -> bool:
    x1, y1, x2, y2 = box
    px, py = pt

    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    return x1 <= px <= x2 and y1 <= py <= y2


def sort_box(
    box: Tuple[float, float, float, float]
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box

    x1, x2 = sorted((int(round(x1)), int(round(x2))))
    y1, y2 = sorted((int(round(y1)), int(round(y2))))

    return x1, y1, x2, y2


# ============================================================
# AUTO PROPOSAL - VERDE DOMINANTE
# ============================================================

AUTO_CROP_W = 200
AUTO_CROP_H = 200
AUTO_THRESH = 90
AUTO_RATIO_CENTRAL = 0.70
AUTO_UMBRAL = 0.60
AUTO_TOLERANCIA = 4
AUTO_LADO_MIN = 85
AUTO_LADO_MAX = 120


def recortar_alrededor(img_rgb, centro, w=AUTO_CROP_W, h=AUTO_CROP_H):
    px, py = map(int, centro)

    x1 = max(0, px - w // 2)
    y1 = max(0, py - h // 2)
    x2 = min(img_rgb.shape[1], px + w // 2)
    y2 = min(img_rgb.shape[0], py + h // 2)

    recorte = img_rgb[y1:y2, x1:x2].copy()
    return recorte, (x1, y1, x2, y2)


def tecnica_verde_dominante(recorte):
    """
    Genera un mapa de puntuación resaltando zonas oscuras y con predominancia verde.
    La imagen de entrada está en formato RGB.
    """
    r = recorte[:, :, 0].astype(np.float32)
    g = recorte[:, :, 1].astype(np.float32)
    b = recorte[:, :, 2].astype(np.float32)

    intensidad = (r + g + b) / 3.0
    verde_relativo = g - np.maximum(r, b)
    oscuridad = 255.0 - intensidad

    score = 0.7 * oscuridad + 1.3 * verde_relativo
    score = np.clip(score, 0, None)
    score = cv.normalize(score, None, 0, 255, cv.NORM_MINMAX)

    return score.astype(np.uint8)


def limpiar_mascara(mask):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    return mask


def tramo_central_indices(length, ratio=0.70):
    keep = max(1, int(round(length * ratio)))
    start = (length - keep) // 2
    end = start + keep
    return start, end


def porcentaje_blanco_columna(mask, x, ratio_central=0.70):
    h = mask.shape[0]
    y1, y2 = tramo_central_indices(h, ratio=ratio_central)
    col = mask[y1:y2, x]

    if col.size == 0:
        return 0.0

    return np.mean(col > 0)


def porcentaje_blanco_fila(mask, y, ratio_central=0.70):
    w = mask.shape[1]
    x1, x2 = tramo_central_indices(w, ratio=ratio_central)
    row = mask[y, x1:x2]

    if row.size == 0:
        return 0.0

    return np.mean(row > 0)


def buscar_limite_derecha(mask, cx, umbral=0.60, tolerancia=4, ratio_central=0.70):
    ultimo_valido = cx
    fallos = 0

    for x in range(cx, mask.shape[1]):
        p = porcentaje_blanco_columna(mask, x, ratio_central)

        if p >= umbral:
            ultimo_valido = x
            fallos = 0
        else:
            fallos += 1
            if fallos >= tolerancia:
                break

    return ultimo_valido


def buscar_limite_izquierda(mask, cx, umbral=0.60, tolerancia=4, ratio_central=0.70):
    ultimo_valido = cx
    fallos = 0

    for x in range(cx, -1, -1):
        p = porcentaje_blanco_columna(mask, x, ratio_central)

        if p >= umbral:
            ultimo_valido = x
            fallos = 0
        else:
            fallos += 1
            if fallos >= tolerancia:
                break

    return ultimo_valido


def buscar_limite_abajo(mask, cy, umbral=0.60, tolerancia=4, ratio_central=0.70):
    ultimo_valido = cy
    fallos = 0

    for y in range(cy, mask.shape[0]):
        p = porcentaje_blanco_fila(mask, y, ratio_central)

        if p >= umbral:
            ultimo_valido = y
            fallos = 0
        else:
            fallos += 1
            if fallos >= tolerancia:
                break

    return ultimo_valido


def buscar_limite_arriba(mask, cy, umbral=0.60, tolerancia=4, ratio_central=0.70):
    ultimo_valido = cy
    fallos = 0

    for y in range(cy, -1, -1):
        p = porcentaje_blanco_fila(mask, y, ratio_central)

        if p >= umbral:
            ultimo_valido = y
            fallos = 0
        else:
            fallos += 1
            if fallos >= tolerancia:
                break

    return ultimo_valido


def bbox_cuadrada_centrada(
    x1, y1, x2, y2, cx, cy, shape, lado_min=85, lado_max=120
):
    h, w = shape[:2]

    ancho = x2 - x1 + 1
    alto = y2 - y1 + 1

    lado = max(ancho, alto)
    lado = max(lado, lado_min)
    lado = min(lado, lado_max)

    half = lado / 2.0

    bx1 = int(round(cx - half))
    by1 = int(round(cy - half))
    bx2 = int(round(cx + half))
    by2 = int(round(cy + half))

    bx1 = max(0, bx1)
    by1 = max(0, by1)
    bx2 = min(w - 1, bx2)
    by2 = min(h - 1, by2)

    return bx1, by1, bx2, by2


def bbox_local_a_global(bbox_local, bbox_recorte):
    bx1, by1, bx2, by2 = bbox_local
    x1_rec, y1_rec, _, _ = bbox_recorte

    return (
        x1_rec + bx1,
        y1_rec + by1,
        x1_rec + bx2,
        y1_rec + by2
    )


def proponer_bbox_automatica(img_rgb, centro):
    """
    Genera una propuesta automática de bounding box mediabnte la técnica
    de verde dominante. El método parte del punto aproximado de la palmera,
    recorta una región local, genera una máscara y estima la extensión
    de la copa mediante expansión desde el centro.
    """
    recorte, bbox_recorte = recortar_alrededor(
        img_rgb,
        centro,
        w=AUTO_CROP_W,
        h=AUTO_CROP_H
    )

    if recorte.size == 0:
        cx, cy = centro
        side = DEFAULT_AUTO_SIDE
        return sort_box((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2))

    score = tecnica_verde_dominante(recorte)
    _, mask = cv.threshold(score, AUTO_THRESH, 255, cv.THRESH_BINARY)
    mask = limpiar_mascara(mask)

    x1_rec, y1_rec, _, _ = bbox_recorte

    cx = int(centro[0] - x1_rec)
    cy = int(centro[1] - y1_rec)

    cx = int(clamp(cx, 0, mask.shape[1] - 1))
    cy = int(clamp(cy, 0, mask.shape[0] - 1))

    x_der = buscar_limite_derecha(
        mask,
        cx,
        umbral=AUTO_UMBRAL,
        tolerancia=AUTO_TOLERANCIA,
        ratio_central=AUTO_RATIO_CENTRAL
    )

    x_izq = buscar_limite_izquierda(
        mask,
        cx,
        umbral=AUTO_UMBRAL,
        tolerancia=AUTO_TOLERANCIA,
        ratio_central=AUTO_RATIO_CENTRAL
    )

    y_abajo = buscar_limite_abajo(
        mask,
        cy,
        umbral=AUTO_UMBRAL,
        tolerancia=AUTO_TOLERANCIA,
        ratio_central=AUTO_RATIO_CENTRAL
    )

    y_arriba = buscar_limite_arriba(
        mask,
        cy,
        umbral=AUTO_UMBRAL,
        tolerancia=AUTO_TOLERANCIA,
        ratio_central=AUTO_RATIO_CENTRAL
    )

    bbox_local = bbox_cuadrada_centrada(
        x_izq,
        y_arriba,
        x_der,
        y_abajo,
        cx,
        cy,
        shape=mask.shape,
        lado_min=AUTO_LADO_MIN,
        lado_max=AUTO_LADO_MAX
    )

    bbox_global = bbox_local_a_global(bbox_local, bbox_recorte)

    x1, y1, x2, y2 = bbox_global

    x1 = int(clamp(x1, 0, img_rgb.shape[1] - 1))
    x2 = int(clamp(x2, 0, img_rgb.shape[1] - 1))
    y1 = int(clamp(y1, 0, img_rgb.shape[0] - 1))
    y2 = int(clamp(y2, 0, img_rgb.shape[0] - 1))

    return sort_box((x1, y1, x2, y2))


def generate_auto_boxes(
    img_rgb: np.ndarray,
    points: List[Tuple[int, int]]
) -> List[BoxAnn]:
    boxes = []

    for pt in points:
        x1, y1, x2, y2 = proponer_bbox_automatica(img_rgb, pt)

        x1 = int(clamp(x1, 0, img_rgb.shape[1] - 1))
        x2 = int(clamp(x2, 0, img_rgb.shape[1] - 1))
        y1 = int(clamp(y1, 0, img_rgb.shape[0] - 1))
        y2 = int(clamp(y2, 0, img_rgb.shape[0] - 1))

        boxes.append(BoxAnn(*sort_box((x1, y1, x2, y2)), source="auto"))

    return boxes


# ============================================================
# FILE HELPERS
# ============================================================

def read_points_from_csv(csv_path: str) -> List[Tuple[int, int]]:
    if not os.path.exists(csv_path):
        return []

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    if "px" not in df.columns or "py" not in df.columns:
        return []

    points = []

    for _, row in df.iterrows():
        if pd.notna(row["px"]) and pd.notna(row["py"]):
            points.append((int(row["px"]), int(row["py"])))

    return points


def read_boxes_from_txt(
    txt_path: str,
    w: int,
    h: int
) -> List[BoxAnn]:
    boxes = []

    if not os.path.exists(txt_path):
        return boxes

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            _, xc, yc, bw, bh = parts

            x1, y1, x2, y2 = denormalize_yolo(
                float(xc),
                float(yc),
                float(bw),
                float(bh),
                w,
                h
            )

            boxes.append(BoxAnn(*sort_box((x1, y1, x2, y2)), source="manual"))

    return boxes


def save_boxes_yolo(
    txt_path: str,
    boxes: List[BoxAnn],
    w: int,
    h: int
) -> None:
    with open(txt_path, "w", encoding="utf-8") as f:
        for box in boxes:
            xc, yc, bw, bh = normalize_box_xyxy(
                box.x1,
                box.y1,
                box.x2,
                box.y2,
                w,
                h
            )

            f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")


def export_yolo_dataset(folder: str, images: List[str]) -> int:
    export_dir = os.path.join(folder, EXPORT_FOLDER)
    images_dir = os.path.join(export_dir, "images")
    labels_dir = os.path.join(export_dir, "labels")
    preview_dir = os.path.join(export_dir, "preview")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    exported = 0

    for img_path in images:
        txt_path = os.path.splitext(img_path)[0] + ".txt"

        if not os.path.exists(txt_path):
            continue

        base = os.path.basename(img_path)
        label_name = os.path.splitext(base)[0] + ".txt"

        shutil.copy2(img_path, os.path.join(images_dir, base))
        shutil.copy2(txt_path, os.path.join(labels_dir, label_name))

        img_bgr = cv.imread(img_path)

        if img_bgr is not None:
            h, w = img_bgr.shape[:2]
            boxes = read_boxes_from_txt(txt_path, w, h)

            img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)
            preview = Image.fromarray(img_rgb)
            draw = ImageDraw.Draw(preview)

            for box in boxes:
                draw.rectangle(
                    [box.x1, box.y1, box.x2, box.y2],
                    outline=(0, 255, 0),
                    width=2
                )

            preview.save(os.path.join(preview_dir, base))

        exported += 1

    return exported

# ============================================================
# CSV BBOX HELPERS
# ============================================================

def _read_csv(csv_path: str) -> pd.DataFrame:
    """Lee un CSV y normaliza espacios en los nombres de columnas."""
    if not os.path.exists(csv_path):
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df


def _write_csv(csv_path: str, df: pd.DataFrame) -> None:
    df.to_csv(csv_path, index=False, encoding="utf-8")


def ensure_bbox_columns(csv_path: str) -> pd.DataFrame:
    """
    Asegura que el CSV contiene las columnas normalizadas de la caja delimitadora.
    """
    df = _read_csv(csv_path)

    if df.empty and not os.path.exists(csv_path):
        return df

    changed = False

    for col in BBOX_COLS:
        if col not in df.columns:
            df[col] = np.nan
            changed = True

    if changed:
        _write_csv(csv_path, df)

    return df


def _valid_bbox_values(row) -> bool:
    for col in BBOX_COLS:
        if col not in row or pd.isna(row[col]):
            return False

    try:
        bw = float(row[BBOX_W_COL])
        bh = float(row[BBOX_H_COL])
    except Exception:
        return False

    return bw > 0 and bh > 0


def csv_has_boxes(csv_path: str) -> bool:
    """Devuelve True si el CSV contiene al menos una caja delimitadora válida."""
    if not os.path.exists(csv_path):
        return False

    df = ensure_bbox_columns(csv_path)

    if df.empty:
        return False

    return any(_valid_bbox_values(row) for _, row in df.iterrows())


def read_points_with_rows_from_csv(csv_path: str) -> List[Tuple[int, int, int]]:
    """
    Lee los puntos del CSV junto con el índice de fila asociado.
    Devuelve tuplas (row_idx, px, py).
    """
    df = ensure_bbox_columns(csv_path)

    if df.empty or "px" not in df.columns or "py" not in df.columns:
        return []

    points = []

    for row_idx, row in df.iterrows():
        if pd.notna(row["px"]) and pd.notna(row["py"]):
            points.append((int(row_idx), int(row["px"]), int(row["py"])))

    return points


def generate_auto_boxes_from_csv(csv_path: str, img_rgb: np.ndarray) -> List[BoxAnn]:
    """
    Genera propuestas automáticas de cajas para todas las palmeras del CSV.
    Cada caja queda vinculada a su fila mediante row_idx.
    """
    boxes = []

    for row_idx, px, py in read_points_with_rows_from_csv(csv_path):
        x1, y1, x2, y2 = proponer_bbox_automatica(img_rgb, (px, py))
        boxes.append(
            BoxAnn(
                *sort_box((x1, y1, x2, y2)),
                source="auto",
                row_idx=row_idx
            )
        )

    return boxes


def read_boxes_from_csv(
    csv_path: str,
    w: int,
    h: int,
    img_rgb: np.ndarray = None,
    generate_missing: bool = True
) -> Tuple[List[Tuple[int, int]], List[BoxAnn]]:
    """
    Lee puntos y cajas delimitadoras desde el CSV.

    Si faltan columnas de bbox o hay filas sin bbox, puede generar propuestas automáticas
    mediante la técnica de verde dominante y guardarlas en el propio CSV.
    """
    df = ensure_bbox_columns(csv_path)

    if df.empty or "px" not in df.columns or "py" not in df.columns:
        return [], []

    points: List[Tuple[int, int]] = []
    boxes: List[BoxAnn] = []
    changed = False

    for row_idx, row in df.iterrows():
        if pd.isna(row["px"]) or pd.isna(row["py"]):
            continue

        px = int(row["px"])
        py = int(row["py"])
        points.append((px, py))

        if _valid_bbox_values(row):
            x1, y1, x2, y2 = denormalize_yolo(
                float(row[BBOX_X_COL]),
                float(row[BBOX_Y_COL]),
                float(row[BBOX_W_COL]),
                float(row[BBOX_H_COL]),
                w,
                h
            )

            boxes.append(
                BoxAnn(
                    *sort_box((x1, y1, x2, y2)),
                    source="manual",
                    row_idx=int(row_idx)
                )
            )

        elif generate_missing and img_rgb is not None:
            x1, y1, x2, y2 = proponer_bbox_automatica(img_rgb, (px, py))
            x1, y1, x2, y2 = sort_box((x1, y1, x2, y2))

            xc, yc, bw, bh = normalize_box_xyxy(x1, y1, x2, y2, w, h)
            df.loc[row_idx, BBOX_X_COL] = xc
            df.loc[row_idx, BBOX_Y_COL] = yc
            df.loc[row_idx, BBOX_W_COL] = bw
            df.loc[row_idx, BBOX_H_COL] = bh
            changed = True

            boxes.append(
                BoxAnn(
                    x1,
                    y1,
                    x2,
                    y2,
                    source="auto",
                    row_idx=int(row_idx)
                )
            )

    if changed:
        _write_csv(csv_path, df)

    return points, boxes


def save_boxes_to_csv(
    csv_path: str,
    boxes: List[BoxAnn],
    w: int,
    h: int
) -> None:
    """
    Guarda las cajas en el CSV asociado a la imagen.

    Las cajas vinculadas a una fila actualizan esa fila. Las cajas nuevas, creadas
    manualmente sin punto asociado, se añaden como nuevas filas con px y py calculados
    a partir del centro de la caja.
    """
    df = ensure_bbox_columns(csv_path)

    if df.empty and not os.path.exists(csv_path):
        return

    for col in BBOX_COLS:
        if col not in df.columns:
            df[col] = np.nan

    # Se limpian las cajas existentes para reflejar exactamente la edición actual.
    df.loc[:, BBOX_COLS] = np.nan

    for box in boxes:
        xc, yc, bw, bh = normalize_box_xyxy(
            box.x1,
            box.y1,
            box.x2,
            box.y2,
            w,
            h
        )

        if box.row_idx is not None and 0 <= int(box.row_idx) < len(df):
            target_idx = int(box.row_idx)
        else:
            center_x = int(round((box.x1 + box.x2) / 2.0))
            center_y = int(round((box.y1 + box.y2) / 2.0))

            new_row = {col: np.nan for col in df.columns}
            if "px" in df.columns:
                new_row["px"] = center_x
            if "py" in df.columns:
                new_row["py"] = center_y
            if "Hibrid_de" in df.columns:
                new_row["Hibrid_de"] = "Palmera nueva"
            if "Hibrid" in df.columns:
                new_row["Hibrid"] = np.nan

            df.loc[len(df)] = new_row
            target_idx = len(df) - 1
            box.row_idx = target_idx

        df.loc[target_idx, BBOX_X_COL] = xc
        df.loc[target_idx, BBOX_Y_COL] = yc
        df.loc[target_idx, BBOX_W_COL] = bw
        df.loc[target_idx, BBOX_H_COL] = bh

    _write_csv(csv_path, df)


def write_yolo_txt_from_boxes(
    txt_path: str,
    boxes: List[BoxAnn],
    w: int,
    h: int
) -> None:
    with open(txt_path, "w", encoding="utf-8") as f:
        for box in boxes:
            xc, yc, bw, bh = normalize_box_xyxy(
                box.x1,
                box.y1,
                box.x2,
                box.y2,
                w,
                h
            )
            f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")


# Se redefine export_yolo_dataset para que exporte desde los CSV, no desde TXT previos.
def export_yolo_dataset(folder: str, images: List[str]) -> int:
    """
    Exporta únicamente los archivos de etiquetas en formato YOLO.

    No copia las imágenes originales ni genera imágenes de previsualización
    con las cajas dibujadas. Los TXT se crean a partir de las columnas
    bbox_x_norm, bbox_y_norm, bbox_w_norm y bbox_h_norm almacenadas en
    los CSV.
    """
    export_dir = os.path.join(folder, EXPORT_FOLDER)
    labels_dir = os.path.join(export_dir, "labels")

    os.makedirs(labels_dir, exist_ok=True)

    exported = 0

    for img_path in images:
        csv_path = os.path.splitext(img_path)[0] + ".csv"

        if not os.path.exists(csv_path):
            continue

        img_bgr = cv.imread(img_path)

        if img_bgr is None:
            continue

        h, w = img_bgr.shape[:2]
        img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)

        _, boxes = read_boxes_from_csv(
            csv_path,
            w,
            h,
            img_rgb=img_rgb,
            generate_missing=True
        )

        if not boxes:
            continue

        base = os.path.basename(img_path)
        label_name = os.path.splitext(base)[0] + ".txt"
        txt_export_path = os.path.join(labels_dir, label_name)

        write_yolo_txt_from_boxes(txt_export_path, boxes, w, h)
        exported += 1

    return exported
