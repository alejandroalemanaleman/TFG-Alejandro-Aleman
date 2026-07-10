# funciones.py

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image, ImageDraw, ImageFont

from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from ultralytics import YOLO


# ============================================================
# CARGA DEL MODELO DE DETECCIÓN
# ============================================================

def cargar_detector(model_path):
    """
    Carga el modelo YOLO de detección de palmeras.
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo de detección: {model_path}"
        )

    detector = YOLO(str(model_path))

    return detector


# ============================================================
# CREAR MODELO DE CLASIFICACIÓN
# ============================================================

def crear_modelo_clasificacion(arquitectura, num_classes):
    """
    Crea la arquitectura del clasificador.
    """

    arquitectura = arquitectura.lower()

    if arquitectura == "resnet18":
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    elif arquitectura == "resnet34":
        model = models.resnet34(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    elif arquitectura == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    elif arquitectura == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    elif arquitectura == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(
            f"Arquitectura no soportada: {arquitectura}. "
            "Usa resnet18, resnet34, resnet50, "
            "mobilenet_v3_small o mobilenet_v3_large."
        )

    return model


# ============================================================
# LIMPIAR STATE_DICT
# ============================================================

def limpiar_state_dict(state_dict):
    """
    Elimina prefijos habituales como 'module.' si el modelo se entrenó
    con DataParallel.
    """

    nuevo_state_dict = {}

    for k, v in state_dict.items():
        nueva_k = k

        if nueva_k.startswith("module."):
            nueva_k = nueva_k.replace("module.", "", 1)

        nuevo_state_dict[nueva_k] = v

    return nuevo_state_dict


# ============================================================
# CARGA DEL CLASIFICADOR
# ============================================================

def cargar_clasificador(model_path, arquitectura, num_classes, device):
    """
    Carga el clasificador entrenado.

    Soporta:
    - state_dict directo
    - checkpoint con 'model_state_dict'
    - checkpoint con 'state_dict'
    - modelo completo guardado con torch.save(model)
    """

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo de clasificación: {model_path}"
        )

    model = crear_modelo_clasificacion(
        arquitectura=arquitectura,
        num_classes=num_classes
    )

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, nn.Module):
        model = checkpoint

    elif isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

        state_dict = limpiar_state_dict(state_dict)

        model.load_state_dict(state_dict, strict=True)

    else:
        raise ValueError(
            "El formato del archivo del clasificador no es válido."
        )

    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
    transforms.Resize(
        (224, 224),
        interpolation=InterpolationMode.BICUBIC,
        antialias=True
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    ])

    return model, transform


# ============================================================
# DETECCIÓN CON YOLO
# ============================================================

def detectar_palmeras(image, detector, conf_deteccion=0.5, imgsz=1024, iou=0.7):
    """
    Ejecuta el detector sobre una imagen y devuelve las cajas detectadas.
    """

    image_np = np.array(image)

    results = detector.predict(
        source=image_np,
        conf=conf_deteccion,
        iou=iou,
        imgsz=imgsz,
        verbose=False
    )

    if len(results) == 0:
        return []

    result = results[0]

    if result.boxes is None:
        return []

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()

    detecciones = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int)

        detecciones.append({
            "id": i + 1,
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
            "conf_deteccion": float(confs[i])
        })

    return detecciones

# ============================================================
# RECORTE DE DETECCIONES
# ============================================================

def recortar_deteccion(image, deteccion, margen=0):
    """
    Recorta una palmera detectada a partir de su bounding box.

    Parameters
    ----------
    margen : int
        Píxeles extra alrededor de la caja.
        Por defecto 0 para respetar exactamente la detección.
    """

    width, height = image.size

    x1 = max(0, deteccion["x1"] - margen)
    y1 = max(0, deteccion["y1"] - margen)
    x2 = min(width, deteccion["x2"] + margen)
    y2 = min(height, deteccion["y2"] + margen)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image.crop((x1, y1, x2, y2))

    return crop


# ============================================================
# CLASIFICACIÓN DE UN RECORTE
# ============================================================

def clasificar_recorte(crop, clasificador, transform, class_names, device):
    """
    Clasifica un recorte de palmera como canaria o no_canaria.
    """

    input_tensor = transform(crop).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = clasificador(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    pred_idx = int(torch.argmax(probs).item())
    pred_class = class_names[pred_idx]
    pred_conf = float(probs[pred_idx].item())

    return pred_class, pred_conf


# ============================================================
# PIPELINE COMPLETO
# ============================================================

def pipeline_deteccion_clasificacion(
    image,
    detector,
    clasificador,
    transform,
    class_names,
    device,
    conf_deteccion=0.25,
    imgsz=1024,
    iou=0.7
):
    """
    Ejecuta el flujo completo:

    1. Detecta palmeras.
    2. Recorta cada detección.
    3. Clasifica cada recorte.
    4. Dibuja cajas y etiquetas.
    5. Devuelve imagen anotada y resultados.
    """

    detecciones = detectar_palmeras(
        image=image,
        detector=detector,
        conf_deteccion=conf_deteccion,
        imgsz=imgsz,
        iou=iou
    )
    resultados = []

    for deteccion in detecciones:

        crop = recortar_deteccion(
            image=image,
            deteccion=deteccion,
            margen=0
        )

        if crop is None:
            continue

        clase, conf_clasificacion = clasificar_recorte(
            crop=crop,
            clasificador=clasificador,
            transform=transform,
            class_names=class_names,
            device=device
        )

        resultado = {
            "id": len(resultados) + 1,
            "clase": clase,
            "conf_deteccion": deteccion["conf_deteccion"],
            "conf_clasificacion": conf_clasificacion,
            "x1": deteccion["x1"],
            "y1": deteccion["y1"],
            "x2": deteccion["x2"],
            "y2": deteccion["y2"]
        }

        resultados.append(resultado)

    print("Resultados finales:")
    for r in resultados:
        print(r)
    imagen_anotada = dibujar_resultados(image, resultados)

    return imagen_anotada, resultados


# ============================================================
# DIBUJAR RESULTADOS
# ============================================================

def dibujar_resultados(image, resultados):
    """
    Dibuja las cajas y etiquetas sobre la imagen.
    """

    imagen_anotada = image.copy()
    draw = ImageDraw.Draw(imagen_anotada)

    colores = {
        "canaria": (0, 180, 0),
        "no_canaria": (255, 120, 0)
    }

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    for r in resultados:

        x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
        clase = r["clase"]
        conf_cls = r["conf_clasificacion"]

        color = colores.get(clase, (255, 255, 0))

        etiqueta = f"ID {r['id']} | {clase} | det {r['conf_deteccion']:.2f} | cls {conf_cls:.2f}"

        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline=color,
            width=3
        )

        text_bbox = draw.textbbox((x1, y1), etiqueta, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        y_text = max(0, y1 - text_h - 6)

        draw.rectangle(
            [(x1, y_text), (x1 + text_w + 8, y_text + text_h + 6)],
            fill=color
        )

        draw.text(
            (x1 + 4, y_text + 3),
            etiqueta,
            fill=(255, 255, 255),
            font=font
        )

    return imagen_anotada


# ============================================================
# RESULTADOS A DATAFRAME
# ============================================================

def resultados_a_dataframe(resultados):
    """
    Convierte la lista de resultados en un DataFrame.
    """

    if len(resultados) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(resultados)

    df = df[
        [
            "id",
            "clase",
            "conf_deteccion",
            "conf_clasificacion",
            "x1",
            "y1",
            "x2",
            "y2"
        ]
    ]

    df["conf_deteccion"] = df["conf_deteccion"].round(4)
    df["conf_clasificacion"] = df["conf_clasificacion"].round(4)

    return df