import os
import shutil
import random
from collections import defaultdict 


def obtener_ambiente(nombre):
    # Ejemplo: tip_vi_mun_TELDE_...png -> vi
    partes = nombre.split("_")
    return partes[1]


def dividir_dataset(
    ruta_images,
    ruta_labels,
    output_dir,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42
):
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Los ratios deben sumar 1.0")

    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    grupos = defaultdict(list)
    splits = {"train": [], "val": [], "test": []}

    # Solo archivos dentro de la carpeta indicada, no subcarpetas
    for nombre in os.listdir(ruta_images):
        ruta_img = os.path.join(ruta_images, nombre)

        if not os.path.isfile(ruta_img):
            continue

        if not nombre.lower().endswith(".png"):
            continue

        txt = os.path.splitext(nombre)[0] + ".txt"
        ruta_txt = os.path.join(ruta_labels, txt)

        if not os.path.isfile(ruta_txt):
            print(f"[WARNING] No hay label para {nombre}, se omite")
            continue

        amb = obtener_ambiente(nombre)
        grupos[amb].append(nombre)

    print("=== Reparto por tipo de ambiente ===")
    for amb, imgs in grupos.items():
        random.shuffle(imgs)

        n = len(imgs)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        if n_train + n_val > n:
            n_val = max(0, n - n_train)

        n_test = n - n_train - n_val

        splits["train"] += imgs[:n_train]
        splits["val"] += imgs[n_train:n_train + n_val]
        splits["test"] += imgs[n_train + n_val:n_train + n_val + n_test]

        print(f"{amb}: total={n}, train={n_train}, val={n_val}, test={n_test}")

    # Crear carpetas y copiar
    for split, imgs in splits.items():
        img_out = os.path.join(output_dir, split, "images")
        lbl_out = os.path.join(output_dir, split, "labels")

        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for nombre in imgs:
            ruta_img = os.path.join(ruta_images, nombre)
            txt = os.path.splitext(nombre)[0] + ".txt"
            ruta_txt = os.path.join(ruta_labels, txt)

            shutil.copy(ruta_img, os.path.join(img_out, nombre))
            shutil.copy(ruta_txt, os.path.join(lbl_out, txt))

    print("\n=== Totales finales ===")
    print(f"Train: {len(splits['train'])}")
    print(f"Val:   {len(splits['val'])}")
    print(f"Test:  {len(splits['test'])}")
    print(f"Total: {len(splits['train']) + len(splits['val']) + len(splits['test'])}")

    print("\nDataset dividido correctamente")


if __name__ == "__main__":
    dividir_dataset(
        ruta_images="/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/processed/capturas_aereas_palmeras",
        ruta_labels="/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/processed/capturas_aereas_palmeras",
        output_dir="/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/final/capturas_fase1_tip_amb_reducido_revisado_rect",
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )
