import pandas as pd
from pathlib import Path


def normalizar_texto(valor):
    if pd.isna(valor):
        return ""
    return str(valor).strip().lower()


def asignar_clase(tipo):
    """
    Clase final:
    0 = canaria
    1 = no_canaria = datilera + híbrida
    None = descartar
    """
    tipo = normalizar_texto(tipo)

    if "nueva" in tipo:
        return None

    if "canaria" in tipo and "hibr" not in tipo:
        return 0

    if "datil" in tipo:
        return 1

    if "hibr" in tipo or "híbr" in tipo:
        return 1

    return None


def asignar_tamano(df):
    """
    Divide las canarias en:
    - s: <= P20
    - m: P20-P80
    - l: >= P80
    """
    p20 = df["bbox_area"].quantile(0.20)
    p80 = df["bbox_area"].quantile(0.80)

    def categoria(area):
        if area <= p20:
            return "s"
        elif area >= p80:
            return "l"
        else:
            return "m"

    df["bbox_size_group"] = df["bbox_area"].apply(categoria)
    return df


def sample_con_limite_por_imagen(df, n, col_image, max_per_image=5, random_state=42):
    """
    Muestrea evitando coger demasiadas palmeras de la misma imagen.
    """
    df = df.sample(frac=1, random_state=random_state).copy()

    seleccionadas = []
    conteo_imagen = {}

    for _, row in df.iterrows():
        img = row[col_image]
        conteo_actual = conteo_imagen.get(img, 0)

        if conteo_actual < max_per_image:
            seleccionadas.append(row)
            conteo_imagen[img] = conteo_actual + 1

        if len(seleccionadas) >= n:
            break

    return pd.DataFrame(seleccionadas)

def obtener_csv_unico(ruta_base_str):

    ruta_base = Path(ruta_base_str)

    dfs = []
    n_csv = 0
    for csv_path in ruta_base.glob("*.csv"):
        n_csv += 1
        base_name = csv_path.stem

        df = pd.read_csv(csv_path)
        df["base_name"] = base_name
        df["tipo_amb"] = base_name.split("_")[1]

        dfs.append(df)

    df_output = pd.concat(dfs, ignore_index=True)

    cols_base = [
        "base_name",
        "tipo_amb",
        "palm_uid",
        "lat",
        "lon",
        "px",
        "py",
        "Hibrid_de",
        "bbox_x_norm",
        "bbox_y_norm",
        "bbox_w_norm",
        "bbox_h_norm",
    ]

    cols_existentes = [c for c in cols_base if c in df_output.columns]
    otras_cols = [c for c in df_output.columns if c not in cols_existentes]
    
    return df_output[cols_existentes + otras_cols]