import os
import cv2 as cv
import pandas as pd
import sys

from detection.annotation.funciones import *

# -------------------------
# RUTAS
# -------------------------
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--img", required=True)
parser.add_argument("--csv", required=True)

args = parser.parse_args()

IMG_PATH = args.img
CSV_PATH = args.csv
# -------------------------
# CONFIG
# -------------------------


UID_COL = "palm_uid"
IDPALM_COL = "Id_palm"   # derivado Cx..y..
CSV_EPSG = 4326          # lat/lon en EPSG:4326
XY_EPSG = 32628          # x/y en UTM zona 28N (Canarias). Cambia si procede.


NEW_LABEL_COL = "Hibrid_de"     
NEW_LABEL_VALUE = "Palmera nueva"

# Editor UI
RADIUS_DRAW = 5
HIT_RADIUS = 10
DRAG_THRESHOLD = 3
next_new_key = -1  # keys negativos para nuevos puntos, así no colisionan con los existentes del CSV
df = None           # dataframe completo del CSV

img_base = None
img = None

dragging = False
drag_idx = -1
down_pos = None

drag_key = None

box_selecting = False
box_start = None
box_end = None
# -------------------------
# -------------------------


# --- Carga de imagen ---
img_base = cv.imread(IMG_PATH)
if img_base is None:
    raise SystemExit("Error: no se pudo cargar la imagen")

H, W = img_base.shape[:2]
ul_lat, ul_lon, lr_lat, lr_lon = parse_ul_lr_from_filename(IMG_PATH)
IMG_NAME = os.path.basename(IMG_PATH)
WINDOW_NAME = f"Anotador - {IMG_NAME}"

# --- Carga de CSV ---
if not os.path.exists(CSV_PATH):
    print(f"CSV no encontrado, creando uno nuevo: {CSV_PATH}")
    df = pd.DataFrame({"image_name": [], "lat": [], "lon": [], "x": [], "y": []})
    df.to_csv(CSV_PATH, index=False)

# --- Carga de CSV ---
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip().str.replace("\ufeff", "")
df = ensure_palm_uid(df, UID_COL)

lon_col = "lon"
lat_col = "lat"

# 1) Asegura px/py calculándolos si faltan
df, changed = ensure_px_py_in_csv(df, lon_col, lat_col, ul_lat, ul_lon, lr_lat, lr_lon, W, H)

# 2) Si se añadieron/llenaron px/py, guarda (para no recalcular cada vez)
if changed:
    df.to_csv(CSV_PATH, index=False)
    print("[OK] Añadidas/actualizadas columnas px/py en el CSV")


points_px = {}
for _, row in df.iterrows():
    if pd.isna(row["px"]) or pd.isna(row["py"]):
        continue
    px = int(row["px"]); py = int(row["py"])
    if 0 <= px < W and 0 <= py < H:
        points_px[str(row[UID_COL])] = (px, py)

# --- Window & callback ---
cv.namedWindow(WINDOW_NAME, cv.WINDOW_AUTOSIZE)
cv.setMouseCallback(
    WINDOW_NAME,
    on_mouse,
    param={"W": W, "H": H, "img_base": img_base, "points_px": points_px, "window_name": WINDOW_NAME}
)
redraw(img_base, points_px, WINDOW_NAME)
print("Controles: click izq añade / borra, arrastra para mover, click der borra, 's' guarda, 'q' o ESC guarda y sale")

# --- Loop ---
while True:
    key = cv.waitKey(1) & 0xFF

    if key == ord("s"):
        save_csv_from_points_uid(
            CSV_PATH, df, points_px,
            ul_lat, ul_lon, lr_lat, lr_lon, W, H,
            xy_epsg=XY_EPSG,
            label_col=NEW_LABEL_COL,
            label_value=NEW_LABEL_VALUE
        )
        # recarga df en memoria (opcional, para seguir guardando sobre lo último)
        df = pd.read_csv(CSV_PATH)
        df.columns = df.columns.str.strip().str.replace("\ufeff", "")
        marcar_como_revisada(IMG_PATH)

    if key == 27 or key == ord("q"):
        save_csv_from_points_uid(
            CSV_PATH, df, points_px,
            ul_lat, ul_lon, lr_lat, lr_lon, W, H,
            xy_epsg=XY_EPSG,
            label_col=NEW_LABEL_COL,
            label_value=NEW_LABEL_VALUE
        )
        marcar_como_revisada(IMG_PATH)
        break

    if key == ord("n"):
        save_csv_from_points_uid(
            CSV_PATH, df, points_px,
            ul_lat, ul_lon, lr_lat, lr_lon, W, H,
            xy_epsg=XY_EPSG,
            label_col=NEW_LABEL_COL,
            label_value=NEW_LABEL_VALUE
        )
        marcar_como_revisada(IMG_PATH)
        cv.destroyAllWindows()
        sys.exit(2)
    
    if key == ord("d"):
        movidos = descartar(IMG_PATH)
        print("Movidos a descartados:", movidos)

        cv.destroyWindow(WINDOW_NAME)
        cv.waitKey(1)
        cv.destroyAllWindows()
        cv.waitKey(1)
        sys.exit(3)

# --- Cierre robusto ---
cv.destroyWindow(WINDOW_NAME)
cv.waitKey(1)
cv.destroyAllWindows()
cv.waitKey(1)