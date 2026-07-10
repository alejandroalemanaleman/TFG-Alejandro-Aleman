from pathlib import Path
import random
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from sklearn.model_selection import train_test_split


# Configuración de parámetros globales

CSV_PATH = Path("data/processed/palmeras_seleccionadas.csv")

IMG_DIR = Path("data/capturas_aereas_palmeras")

OUTPUT_DIR = Path("/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/clasification/final/clasificador_binario_prueba")

COL_BASE = "base_name"
COL_CLASS = "final_class"
COL_TIP_AMB = "tipo_amb"
COL_SIZE = "bbox_size_group"
COL_TYPE = "Hibrid_de"
COL_X = "bbox_x_norm"
COL_Y = "bbox_y_norm"
COL_W = "bbox_w_norm"
COL_H = "bbox_h_norm"

IMG_EXT = ".png"

RANDOM_STATE = 42
random.seed(RANDOM_STATE)

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15


# Funciones

def class_name(label):
    return "canaria" if int(label) == 0 else "no_canaria"


def yolo_to_xyxy(row, img_w, img_h):
    x_c = row[COL_X] * img_w
    y_c = row[COL_Y] * img_h
    w = row[COL_W] * img_w
    h = row[COL_H] * img_h

    x1 = int(x_c - w / 2)
    y1 = int(y_c - h / 2)
    x2 = int(x_c + w / 2)
    y2 = int(y_c + h / 2)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)

    return x1, y1, x2, y2


def split_estratificado(df):
    df = df.copy()

    df["stratify_key"] = (
        df[COL_CLASS].astype(str)
        + "_amb_" + df[COL_TIP_AMB].astype(str)
        + "_size_" + df[COL_SIZE].astype(str)
        + "_tipo_" + df[COL_TYPE].astype(str)
    )

    if (df["stratify_key"].value_counts() < 2).any():
        print("[Aviso] Hay grupos pequeños. Se estratifica solo por clase.")
        stratify_col = df[COL_CLASS]
    else:
        stratify_col = df["stratify_key"]

    train_df, temp_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_col
    )

    relative_test_size = TEST_SIZE / (VAL_SIZE + TEST_SIZE)

    if not (temp_df["stratify_key"].value_counts() < 2).any():
        stratify_temp = temp_df["stratify_key"]
    else:
        stratify_temp = temp_df[COL_CLASS]

    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        random_state=RANDOM_STATE,
        stratify=stratify_temp
    )

    return train_df, val_df, test_df


def crear_crop_original(row, split_name, idx):
    base_name = row[COL_BASE]
    img_path = IMG_DIR / f"{base_name}{IMG_EXT}"

    if not img_path.exists():
        print(f"[Aviso] No existe imagen: {img_path}")
        return None, None

    img = Image.open(img_path).convert("RGB")
    img_w, img_h = img.size

    x1, y1, x2, y2 = yolo_to_xyxy(row, img_w, img_h)

    if x2 <= x1 or y2 <= y1:
        print(f"[Aviso] bbox inválido en {base_name}")
        return None, None

    crop = img.crop((x1, y1, x2, y2))

    label = int(row[COL_CLASS])
    cls_name = class_name(label)

    out_dir = OUTPUT_DIR / split_name / cls_name
    out_dir.mkdir(parents=True, exist_ok=True)

    crop_name = f"{base_name}_bbox_{idx}_class_{label}_original.png"
    crop_path = out_dir / crop_name

    crop.save(crop_path)

    return crop_path, crop


def random_rotation(img):
    angle = random.uniform(-15, 15)
    return img.rotate(angle, resample=Image.BICUBIC, expand=False), f"rotation_{angle:.2f}"


def random_brightness_contrast_color(img):
    brightness = random.uniform(0.85, 1.15)
    contrast = random.uniform(0.85, 1.15)
    color = random.uniform(0.85, 1.15)

    img = ImageEnhance.Brightness(img).enhance(brightness)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = ImageEnhance.Color(img).enhance(color)

    return img, f"brightness_{brightness:.2f}_contrast_{contrast:.2f}_color_{color:.2f}"


def soft_crop(img):
    w, h = img.size

    crop_ratio = random.uniform(0.85, 0.95)

    new_w = int(w * crop_ratio)
    new_h = int(h * crop_ratio)

    left = random.randint(0, max(0, w - new_w))
    top = random.randint(0, max(0, h - new_h))

    img = img.crop((left, top, left + new_w, top + new_h))
    img = img.resize((w, h), Image.BICUBIC)

    return img, f"soft_crop_{crop_ratio:.2f}"


def augment_image(img):
    operations = []

    if random.random() < 0.5:
        img = ImageOps.mirror(img)
        operations.append("flip_horizontal")

    if random.random() < 0.7:
        img, op = random_rotation(img)
        operations.append(op)

    if random.random() < 0.8:
        img, op = random_brightness_contrast_color(img)
        operations.append(op)

    if random.random() < 0.6:
        img, op = soft_crop(img)
        operations.append(op)

    if not operations:
        img, op = random_brightness_contrast_color(img)
        operations.append(op)

    return img, "+".join(operations)


def guardar_augmented(crop_img, row, split_name, aug_idx, metadata_rows, source_crop_path):
    label = int(row[COL_CLASS])
    cls_name = class_name(label)

    aug_img, aug_type = augment_image(crop_img.copy())

    out_dir = OUTPUT_DIR / split_name / cls_name
    out_name = f"{Path(source_crop_path).stem}_aug_{aug_idx}.png"
    out_path = out_dir / out_name

    aug_img.save(out_path)

    row_dict = row.to_dict()
    row_dict["split"] = split_name
    row_dict["crop_path"] = str(out_path)
    row_dict["class_name"] = cls_name
    row_dict["is_augmented"] = True
    row_dict["augmentation_type"] = aug_type
    row_dict["source_crop"] = str(source_crop_path)

    metadata_rows.append(row_dict)


# MAIN


def main():

    df = pd.read_csv(CSV_PATH)

    train_df, val_df, test_df = split_estratificado(df)

    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }

    metadata_rows = []
    train_original_crops = {
        "canaria": [],
        "no_canaria": [],
    }

    # 1) Creación de las imágenes de palmeras recortadas
    for split_name, split_df in splits.items():
        print(f"\nCreando crops originales para {split_name}: {len(split_df)} muestras")

        for idx, (_, row) in enumerate(split_df.iterrows()):
            crop_path, crop_img = crear_crop_original(row, split_name, idx) # Se crea cada crop de cada palmera y se almacena en su respectivo directorio

            if crop_path is None:
                continue

            cls_name = class_name(row[COL_CLASS])

            row_dict = row.to_dict()
            row_dict["split"] = split_name
            row_dict["crop_path"] = str(crop_path)
            row_dict["class_name"] = cls_name
            row_dict["is_augmented"] = False
            row_dict["augmentation_type"] = "original"
            row_dict["source_crop"] = ""

            metadata_rows.append(row_dict) # Se almacena información de cada crop para tener mayor control y análisis.

            if split_name == "train":
                train_original_crops[cls_name].append((crop_path, crop_img, row)) # Si la palmera pertenece al conjunto de datos de TRAIN se almacena en dicho dict para posterior data augmentation

    # 2) Aplicación de Data Augmentation al conjunto de datos de TRAIN
    n_canaria = len(train_original_crops["canaria"])
    n_no_canaria = len(train_original_crops["no_canaria"])

    print("\nTrain originales:")
    print(f"Canaria: {n_canaria}")
    print(f"No canaria: {n_no_canaria}")

    # 2.1 Aplicamos a un 20% de los datos de train de la clase CANARIA para aumentar un 20% más de datos.
    n_extra_canaria = int(n_canaria * 0.20)

    for aug_idx in range(n_extra_canaria):
        source_crop_path, crop_img, row = random.choice(train_original_crops["canaria"]) # Elige de forma aleatoria un crop para crear una nueva con técnicas de data augmentation

        guardar_augmented(
            crop_img=crop_img,
            row=row,
            split_name="train",
            aug_idx=aug_idx,
            metadata_rows=metadata_rows,
            source_crop_path=source_crop_path
        )

    # 2.2 Igualar no_canaria al nuevo total de canaria
    total_canaria_train = n_canaria + n_extra_canaria
    needed_no_canaria = max(0, total_canaria_train - n_no_canaria)

    for aug_idx in range(needed_no_canaria):
        source_crop_path, crop_img, row = random.choice(train_original_crops["no_canaria"])

        guardar_augmented(
            crop_img=crop_img,
            row=row,
            split_name="train",
            aug_idx=aug_idx,
            metadata_rows=metadata_rows,
            source_crop_path=source_crop_path
        )

    # 3) Metadata
    metadata_df = pd.DataFrame(metadata_rows)
    metadata_path = OUTPUT_DIR / "dataset_metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)


    print("\nDataset final creado en:")
    print(OUTPUT_DIR)

    print("\nMetadata guardada en:")
    print(metadata_path)

    print("\nResumen por split, clase y augmentation:")
    print(metadata_df.groupby(["split", "class_name", "is_augmented"]).size())


if __name__ == "__main__":
    main()