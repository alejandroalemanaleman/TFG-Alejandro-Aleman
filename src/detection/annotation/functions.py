"""
funciones.py  –  Helpers geoespaciales y de CSV.
"""

import os
import re
import shutil
import uuid
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# CONFIG  (se puede sobreescribir desde el main)
# ─────────────────────────────────────────────
UID_COL       = "palm_uid"
IDPALM_COL    = "Id_palm"
CSV_EPSG      = 4326
XY_EPSG       = 32628
NEW_LABEL_COL = "Hibrid_de"
NEW_LABEL_VALUE = "Palmera nueva"
RADIUS_DRAW   = 5
HIT_RADIUS    = 10
DRAG_THRESHOLD = 3

# ─────────────────────────────────────────────
# CRS HELPERS
# ─────────────────────────────────────────────

def make_transformers(csv_epsg: int):
    if csv_epsg == 4326:
        return None, None
    try:
        from pyproj import Transformer
    except ImportError:
        raise SystemExit("Falta pyproj. Instala con: pip install pyproj")
    to_4326   = Transformer.from_crs(f"EPSG:{csv_epsg}", "EPSG:4326", always_xy=True)
    from_4326 = Transformer.from_crs("EPSG:4326", f"EPSG:{csv_epsg}", always_xy=True)
    return to_4326, from_4326


def get_to_xy_transformer(xy_epsg: int):
    try:
        from pyproj import Transformer
    except ImportError:
        raise SystemExit("Falta pyproj para actualizar x/y. Instala con: pip install pyproj")
    return Transformer.from_crs("EPSG:4326", f"EPSG:{xy_epsg}", always_xy=True)


# ─────────────────────────────────────────────
# FILENAME PARSING
# ─────────────────────────────────────────────

def parse_ul_lr_from_filename(path_img: str):
    """
    Espera algo tipo:
      ..._UL_28.16792_-15.42876_LR_28.16700_-15.42744.png
    Devuelve: (ul_lat, ul_lon, lr_lat, lr_lon)
    """
    name = os.path.basename(path_img)
    m = re.search(r"UL_([-\d.]+)_([-\d.]+)_LR_([-\d.]+)_([-\d.]+)\.png", name, re.IGNORECASE)
    if not m:
        raise ValueError(
            "No se encontró UL/LR en el nombre del fichero. "
            "Revisa el patrón UL_..._LR_...png"
        )
    return float(m[1]), float(m[2]), float(m[3]), float(m[4])


# ─────────────────────────────────────────────
# GEO ↔ PIXEL
# ─────────────────────────────────────────────

def lonlat_to_px(lon, lat, ul_lat, ul_lon, lr_lat, lr_lon, W, H):
    x = (lon - ul_lon) / (lr_lon - ul_lon) * (W - 1)
    y = (ul_lat - lat) / (ul_lat - lr_lat) * (H - 1)
    return int(round(x)), int(round(y))


def px_to_lonlat(x, y, ul_lat, ul_lon, lr_lat, lr_lon, W, H):
    lon = ul_lon + (x / (W - 1)) * (lr_lon - ul_lon)
    lat = ul_lat - (y / (H - 1)) * (ul_lat - lr_lat)
    return lon, lat


def clamp_px(x, y, W, H):
    return int(max(0, min(W - 1, x))), int(max(0, min(H - 1, y)))


# ─────────────────────────────────────────────
# DATAFRAME HELPERS
# ─────────────────────────────────────────────

def ensure_palm_uid(df: pd.DataFrame, uid_col: str = "palm_uid") -> pd.DataFrame:
    if uid_col not in df.columns:
        df[uid_col] = np.nan
    mask = df[uid_col].isna() | (df[uid_col].astype(str).str.strip() == "")
    for i in df.index[mask]:
        df.at[i, uid_col] = uuid.uuid4().hex
    return df


def ensure_px_py_in_csv(df, lon_col, lat_col, ul_lat, ul_lon, lr_lat, lr_lon, W, H):
    changed = False
    for c in ("px", "py"):
        if c not in df.columns:
            df[c] = np.nan
            changed = True
    missing = df["px"].isna() | df["py"].isna()
    if missing.any():
        for idx in df[missing].index:
            lon = df.at[idx, lon_col]
            lat = df.at[idx, lat_col]
            if pd.isna(lon) or pd.isna(lat):
                continue
            x, y = lonlat_to_px(float(lon), float(lat), ul_lat, ul_lon, lr_lat, lr_lon, W, H)
            df.at[idx, "px"] = x
            df.at[idx, "py"] = y
        changed = True
    return df, changed


# ─────────────────────────────────────────────
# CSV SAVE
# ─────────────────────────────────────────────

def save_csv_from_points_uid(
    csv_path, df_original, points_px,
    ul_lat, ul_lon, lr_lat, lr_lon,
    W, H,
    xy_epsg=32628,
    uid_col="palm_uid",
    idpalm_col="Id_palm",
    label_col="Hibrid_de",
    label_value="Palmera nueva",
):
    df = df_original.copy()
    df.columns = df.columns.str.strip().str.replace("\ufeff", "")

    for c in (uid_col, "lat", "lon", "x", "y", "px", "py"):
        if c not in df.columns:
            df[c] = np.nan
    for c in (idpalm_col, label_col):
        if c not in df.columns:
            df[c] = np.nan

    to_xy = get_to_xy_transformer(xy_epsg)

    keep = set(str(k) for k in points_px if not (isinstance(k, int) and k < 0))
    df = df[df[uid_col].astype(str).isin(keep)].copy()

    uid_to_idx = {str(df.at[i, uid_col]): i for i in df.index}

    for key, (px, py) in points_px.items():
        if isinstance(key, int) and key < 0:
            continue
        u = str(key)
        if u not in uid_to_idx:
            continue
        i = uid_to_idx[u]
        lon, lat = px_to_lonlat(px, py, ul_lat, ul_lon, lr_lat, lr_lon, W, H)
        xm, ym = to_xy.transform(lon, lat)
        df.at[i, "lat"] = lat
        df.at[i, "lon"] = lon
        df.at[i, "x"]   = xm
        df.at[i, "y"]   = ym
        df.at[i, "px"]  = int(px)
        df.at[i, "py"]  = int(py)
        df.at[i, idpalm_col] = f"Cx{int(round(xm))}y{int(round(ym))}"

    for key, (px, py) in points_px.items():
        if not (isinstance(key, int) and key < 0):
            continue
        lon, lat = px_to_lonlat(px, py, ul_lat, ul_lon, lr_lat, lr_lon, W, H)
        xm, ym = to_xy.transform(lon, lat)
        row = {c: np.nan for c in df.columns}
        row[uid_col]    = uuid.uuid4().hex
        row["lat"]      = lat
        row["lon"]      = lon
        row["x"]        = xm
        row["y"]        = ym
        row["px"]       = int(px)
        row["py"]       = int(py)
        row[label_col]  = label_value
        row[idpalm_col] = f"Cx{int(round(xm))}y{int(round(ym))}"
        df = pd.concat([df, pd.DataFrame([row], columns=df.columns)], ignore_index=True)

    df.to_csv(csv_path, index=False)
    print(f"[OK] Guardado: {csv_path}")
    return df


# ─────────────────────────────────────────────
# FILE HELPERS
# ─────────────────────────────────────────────

def marcar_como_revisada(img_path):
    base = os.path.splitext(img_path)[0]
    rp = os.path.join(os.path.dirname(base), f".{os.path.basename(base)}.reviewed")
    try:
        #open(rp, "w").close()
        print (f"[OK] Marcado como revisada: {rp}")
    except Exception as e:
        print(f"No se pudo crear archivo reviewed: {e}")


def descartar(img_path):
    carpeta = os.path.dirname(img_path)
    base = os.path.splitext(img_path)[0]
    nombre_base = os.path.basename(base)
    nombre_png  = os.path.basename(img_path)
    disc_dir = os.path.join(carpeta, "descartados")
    os.makedirs(disc_dir, exist_ok=True)
    candidatos = [
        img_path,
        base + ".csv",
        base + ".pgw",
        os.path.join(carpeta, f".{nombre_base}.reviewed"),
        os.path.join(carpeta, f".{nombre_png}.reviewed"),
    ]
    movidos = []
    for src in candidatos:
        if os.path.exists(src):
            dst = os.path.join(disc_dir, os.path.basename(src))
            shutil.move(src, dst)
            movidos.append(os.path.basename(src))
    return movidos


def touch_file(path):
    try:
        os.utime(path, None)
    except Exception as e:
        print(f"No se pudo actualizar timestamp de {path}: {e}")
