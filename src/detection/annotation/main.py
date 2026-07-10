"""
main.py  –  Anotador unificado (Tkinter canvas, sin OpenCV)
Controles:
  Click izq en vacío  → añadir punto
  Click izq en punto  → drag para mover
  Click der en punto  → borrar
  Arrastrar en vacío  → rectángulo de selección (borra puntos dentro)
  's'                 → guardar CSV (sin mover)
  'n'                 → guardar + marcar como revisada + siguiente imagen
  'd'                 → descartar (mover a descartados/) + siguiente imagen
  'q' / ESC           → guardar + cerrar app
"""

import os
import sys
import re
import uuid
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import pandas as pd

try:
    from pyproj import Transformer
    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
UID_COL       = "palm_uid"
IDPALM_COL    = "Id_palm"
XY_EPSG       = 32628
NEW_LABEL_COL = "Hibrid_de"
NEW_LABEL_VAL = "Palmera nueva"

RADIUS_DRAW   = 6          
HIT_RADIUS    = 10         
POINT_COLOR   = "#FF3333"
POINT_OUTLINE = "#FFFFFF"
SEL_RECT_CLR  = "#00FF88"
DISC_FOLDER   = "descartados"

# ─────────────────────────────────────────────
# GEO HELPERS
# ─────────────────────────────────────────────

def parse_ul_lr(path_img: str):
    name = os.path.basename(path_img)
    m = re.search(r"UL_([-\d.]+)_([-\d.]+)_LR_([-\d.]+)_([-\d.]+)\.png", name, re.IGNORECASE)
    if not m:
        raise ValueError(f"No se encontró UL/LR en el nombre:\n{name}")
    return float(m[1]), float(m[2]), float(m[3]), float(m[4])


def lonlat_to_px(lon, lat, ul_lat, ul_lon, lr_lat, lr_lon, W, H):
    x = (lon - ul_lon) / (lr_lon - ul_lon) * (W - 1)
    y = (ul_lat - lat) / (ul_lat - lr_lat) * (H - 1)
    return int(round(x)), int(round(y))


def px_to_lonlat(x, y, ul_lat, ul_lon, lr_lat, lr_lon, W, H):
    lon = ul_lon + (x / (W - 1)) * (lr_lon - ul_lon)
    lat = ul_lat - (y / (H - 1)) * (ul_lat - lr_lat)
    return lon, lat


def get_xy_transformer(epsg: int):
    if not HAS_PYPROJ:
        raise SystemExit("Falta pyproj: pip install pyproj")
    return Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)


def ensure_palm_uid(df: pd.DataFrame) -> pd.DataFrame:
    if UID_COL not in df.columns:
        df[UID_COL] = np.nan
    mask = df[UID_COL].isna() | (df[UID_COL].astype(str).str.strip() == "")
    for i in df.index[mask]:
        df.at[i, UID_COL] = uuid.uuid4().hex
    return df


def ensure_px_py(df, lon_col, lat_col, ul_lat, ul_lon, lr_lat, lr_lon, W, H):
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
# FILE HELPERS
# ─────────────────────────────────────────────

def esta_revisada(img_path):
    base = os.path.splitext(img_path)[0]
    return os.path.exists(os.path.join(os.path.dirname(base), f".{os.path.basename(base)}.reviewed"))


def marcar_revisada(img_path):
    base = os.path.splitext(img_path)[0]
    rp = os.path.join(os.path.dirname(base), f".{os.path.basename(base)}.reviewed")
    try:
        open(rp, "w").close()
    except Exception:
        pass


def descartar(img_path):
    carpeta = os.path.dirname(img_path)
    base = os.path.splitext(img_path)[0]
    nombre_base = os.path.basename(base)
    nombre_png  = os.path.basename(img_path)
    disc_dir = os.path.join(carpeta, DISC_FOLDER)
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


# ─────────────────────────────────────────────
# GUARDAR CSV
# ─────────────────────────────────────────────

def save_csv(csv_path, df_original, points_px, ul_lat, ul_lon, lr_lat, lr_lon, W, H):
    df = df_original.copy()
    df.columns = df.columns.str.strip().str.replace("\ufeff", "")

    for c in (UID_COL, "lat", "lon", "x", "y", "px", "py"):
        if c not in df.columns:
            df[c] = np.nan
    for c in (IDPALM_COL, NEW_LABEL_COL):
        if c not in df.columns:
            df[c] = np.nan

    to_xy = get_xy_transformer(XY_EPSG)

    # Quitar filas eliminadas
    keep = set(str(k) for k in points_px if not (isinstance(k, int) and k < 0))
    df = df[df[UID_COL].astype(str).isin(keep)].copy()

    uid_to_idx = {str(df.at[i, UID_COL]): i for i in df.index}

    # Actualizar 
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
        df.at[i, IDPALM_COL] = f"Cx{int(round(xm))}y{int(round(ym))}"

    # Añadir una nueva
    for key, (px, py) in points_px.items():
        if not (isinstance(key, int) and key < 0):
            continue
        lon, lat = px_to_lonlat(px, py, ul_lat, ul_lon, lr_lat, lr_lon, W, H)
        xm, ym = to_xy.transform(lon, lat)
        row = {c: np.nan for c in df.columns}
        row[UID_COL]      = uuid.uuid4().hex
        row["lat"]        = lat
        row["lon"]        = lon
        row["x"]          = xm
        row["y"]          = ym
        row["px"]         = int(px)
        row["py"]         = int(py)
        row[NEW_LABEL_COL] = NEW_LABEL_VAL
        row[IDPALM_COL]   = f"Cx{int(round(xm))}y{int(round(ym))}"
        df = pd.concat([df, pd.DataFrame([row], columns=df.columns)], ignore_index=True)

    df.to_csv(csv_path, index=False)
    print(f"[OK] Guardado: {csv_path}")
    return df


# ─────────────────────────────────────────────
# EDITOR de CANVAS
# ─────────────────────────────────────────────

class AnnotatorCanvas(tk.Frame):
    """
    Embeddable Tk frame that shows an image with annotation points.
    Supports: add (left-click empty), delete (right-click), drag-move,
    and box-select-delete (drag on empty).
    """

    def __init__(self, master, **kw):
        super().__init__(master, bg="#1a1a2e", **kw)

        self.canvas = tk.Canvas(self, bg="#1a1a2e", cursor="crosshair",
                                highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        # estado
        self._img_pil   = None    
        self._img_w     = 1
        self._img_h     = 1
        self._tk_img    = None
        self._scale     = 1.0
        self._offset_x  = 0      
        self._offset_y  = 0

        self.points_px  = {}      # key → (img_x, img_y) 
        self._next_key  = -1

        # estado de interacción
        self._drag_key  = None
        self._drag_start_img = None
        self._down_canvas    = None
        self._box_active     = False
        self._box_start      = None   
        self._rect_id        = None
        self._moved          = False

       
        self._point_items = {}  

        self.canvas.bind("<ButtonPress-1>",   self._on_ldown)
        self.canvas.bind("<B1-Motion>",       self._on_lmove)
        self.canvas.bind("<ButtonRelease-1>", self._on_lup)
        self.canvas.bind("<ButtonPress-2>", self._on_rclick)
        self.canvas.bind("<ButtonPress-3>", self._on_rclick)
        self.canvas.bind("<Control-ButtonPress-1>", self._on_rclick)
        self.canvas.bind("<Configure>",       self._on_resize)

    # ── public ──────────────────────────────

    def load_image(self, pil_img: Image.Image, points_px: dict):
        self._img_pil  = pil_img
        self._img_w, self._img_h = pil_img.size
        self.points_px = points_px
        self._next_key = min((k for k in points_px if isinstance(k, int)), default=0) - 1
        self._fit_image()

    def clear(self):
        self._img_pil  = None
        self._tk_img   = None
        self.points_px = {}
        self.canvas.delete("all")
        self._point_items = {}

    # ── geometry helpers ────────────────────

    def _fit_image(self):
        """Scale image to fit canvas, centered."""
        if self._img_pil is None:
            return
        cw = self.canvas.winfo_width()  or self.winfo_width()  or 800
        ch = self.canvas.winfo_height() or self.winfo_height() or 600
        scale_x = cw / self._img_w
        scale_y = ch / self._img_h
        self._scale    = min(scale_x, scale_y)
        self._offset_x = (cw - self._img_w * self._scale) / 2
        self._offset_y = (ch - self._img_h * self._scale) / 2
        self._redraw()

    def _img_to_canvas(self, ix, iy):
        return ix * self._scale + self._offset_x, iy * self._scale + self._offset_y

    def _canvas_to_img(self, cx, cy):
        return (cx - self._offset_x) / self._scale, (cy - self._offset_y) / self._scale

    # ── drawing ─────────────────────────────

    def _redraw(self, rect=None):
        self.canvas.delete("all")
        self._point_items = {}

        if self._img_pil is None:
            return

        nw = max(1, int(self._img_w * self._scale))
        nh = max(1, int(self._img_h * self._scale))
        resized = self._img_pil.resize((nw, nh), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(resized)
        self.canvas.create_image(self._offset_x, self._offset_y,
                                 anchor="nw", image=self._tk_img)

        for key, (ix, iy) in self.points_px.items():
            self._draw_point(key, ix, iy)

        if rect is not None:
            x1c, y1c, x2c, y2c = rect
            self._rect_id = self.canvas.create_rectangle(
                x1c, y1c, x2c, y2c,
                outline=SEL_RECT_CLR, width=2, dash=(4, 3))

    def _draw_point(self, key, ix, iy):
        cx, cy = self._img_to_canvas(ix, iy)
        r = RADIUS_DRAW
        item = self.canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            fill=POINT_COLOR, outline=POINT_OUTLINE, width=1.5,
            tags=("point",))
        self._point_items[key] = item

    def _update_point_pos(self, key, ix, iy):
        if key not in self._point_items:
            self._draw_point(key, ix, iy)
            return
        cx, cy = self._img_to_canvas(ix, iy)
        r = RADIUS_DRAW
        self.canvas.coords(self._point_items[key],
                           cx - r, cy - r, cx + r, cy + r)

    # ── hit test ────────────────────────────

    def _find_point(self, cx, cy):
        best_key, best_d2 = None, HIT_RADIUS ** 2 + 1
        for key, (ix, iy) in self.points_px.items():
            pcx, pcy = self._img_to_canvas(ix, iy)
            d2 = (pcx - cx) ** 2 + (pcy - cy) ** 2
            if d2 <= HIT_RADIUS ** 2 and d2 < best_d2:
                best_key, best_d2 = key, d2
        return best_key

    # ── eventos de ratón ────────────────────────

    def _on_ldown(self, e):
        self._down_canvas = (e.x, e.y)
        self._moved = False
        hit = self._find_point(e.x, e.y)
        if hit is not None:
            self._drag_key = hit
            ix, iy = self.points_px[hit]
            self._drag_start_img = (ix, iy)
            self._box_active = False
        else:
            self._drag_key  = None
            self._box_active = True
            self._box_start  = (e.x, e.y)

    def _on_lmove(self, e):
        if self._drag_key is not None:
            ix, iy = self._canvas_to_img(e.x, e.y)
            ix = max(0, min(self._img_w - 1, ix))
            iy = max(0, min(self._img_h - 1, iy))
            self.points_px[self._drag_key] = (int(ix), int(iy))
            self._update_point_pos(self._drag_key, int(ix), int(iy))
            self._moved = True

        elif self._box_active and self._box_start:
            self._moved = True
            x1, y1 = self._box_start
            # redibujar rect.
            if self._rect_id:
                self.canvas.delete(self._rect_id)
            self._rect_id = self.canvas.create_rectangle(
                x1, y1, e.x, e.y,
                outline=SEL_RECT_CLR, width=2, dash=(4, 3))

    def _on_lup(self, e):
        MIN_BOX = 8

        if self._drag_key is not None:
            # terminar movimiento
            ix, iy = self._canvas_to_img(e.x, e.y)
            ix = max(0, min(self._img_w - 1, int(ix)))
            iy = max(0, min(self._img_h - 1, int(iy)))
            self.points_px[self._drag_key] = (ix, iy)
            self._update_point_pos(self._drag_key, ix, iy)
            self._drag_key = None
            return

        if self._box_active and self._box_start:
            x1c, y1c = self._box_start
            x2c, y2c = e.x, e.y
            dx, dy = abs(x2c - x1c), abs(y2c - y1c)

            if dx < MIN_BOX and dy < MIN_BOX:
                # Un click simple -> añadir palmera
                ix, iy = self._canvas_to_img(e.x, e.y)
                ix = int(max(0, min(self._img_w - 1, ix)))
                iy = int(max(0, min(self._img_h - 1, iy)))
                key = self._next_key
                self._next_key -= 1
                self.points_px[key] = (ix, iy)
                self._draw_point(key, ix, iy)
            else:
                # eliminar mas de una palmera con el rectagulo que agrupa
                ix1, iy1 = self._canvas_to_img(min(x1c, x2c), min(y1c, y2c))
                ix2, iy2 = self._canvas_to_img(max(x1c, x2c), max(y1c, y2c))
                to_del = [k for k, (px, py) in self.points_px.items()
                          if ix1 <= px <= ix2 and iy1 <= py <= iy2]
                for k in to_del:
                    if k in self._point_items:
                        self.canvas.delete(self._point_items.pop(k))
                    del self.points_px[k]

            if self._rect_id:
                self.canvas.delete(self._rect_id)
                self._rect_id = None

            self._box_active = False
            self._box_start  = None

    def _on_rclick(self, e):
        hit = self._find_point(e.x, e.y)

        if hit is not None:
            if hit in self._point_items:
                self.canvas.delete(self._point_items.pop(hit))

            self.points_px.pop(hit, None)

        return "break"

    def _on_resize(self, e):
        self._fit_image()


# ─────────────────────────────────────────────
# MAIN 
# ─────────────────────────────────────────────

class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Anotador de Palmeras")
        self.root.configure(bg="#0f0f1a")
        self.root.geometry("1280x820")

        # estado
        self._carpeta      = None
        self._imagenes     = []     
        self._current_idx  = -1
        self._df           = None
        self._csv_path     = None
        self._ul_lat = self._ul_lon = self._lr_lat = self._lr_lon = None
        self._img_w = self._img_h = 1

        self._build_ui()
        self.root.after(100, self._elegir_carpeta)

    # ── UI construction ─────────────────────

    def _build_ui(self):
        # ── top bar ──
        topbar = tk.Frame(self.root, bg="#0f0f1a", height=44)
        topbar.pack(fill="x", padx=0, pady=0)
        topbar.pack_propagate(False)

        tk.Button(topbar, text="📁  Carpeta", font=("Courier New", 10, "bold"),
                  bg="#16213e", fg="#e0e0ff", activebackground="#1a1a4a",
                  relief="flat", padx=12, pady=6,
                  command=self._elegir_carpeta).pack(side="left", padx=(8, 4), pady=4)

        self._lbl_file = tk.Label(topbar, text="—", font=("Courier New", 10),
                                  bg="#0f0f1a", fg="#8888bb", anchor="w")
        self._lbl_file.pack(side="left", fill="x", expand=True, padx=6)

        self._lbl_count = tk.Label(topbar, text="", font=("Courier New", 10),
                                   bg="#0f0f1a", fg="#5566aa")
        self._lbl_count.pack(side="right", padx=10)

        # ── main split ──
        main = tk.Frame(self.root, bg="#0f0f1a")
        main.pack(fill="both", expand=True)

        # panel-izq
        sidebar = tk.Frame(main, bg="#13132b", width=220)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="IMÁGENES", font=("Courier New", 8, "bold"),
                 bg="#13132b", fg="#445588").pack(anchor="w", padx=10, pady=(12, 2))

        list_frame = tk.Frame(sidebar, bg="#13132b")
        list_frame.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        sb = tk.Scrollbar(list_frame, bg="#1a1a3a")
        sb.pack(side="right", fill="y")

        self._listbox = tk.Listbox(list_frame, font=("Courier New", 9),
                                   bg="#0d0d22", fg="#aabbdd",
                                   selectbackground="#2244aa", selectforeground="#ffffff",
                                   relief="flat", borderwidth=0,
                                   yscrollcommand=sb.set,
                                   activestyle="none")
        self._listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self._listbox.yview)
        self._listbox.bind("<Double-Button-1>", self._on_list_double)

        guide = [
            ("S", "Guardar CSV"),
            ("N", "Guardar + siguiente"),
            ("D", "Descartar"),
            ("Q / ESC", "Guardar + salir"),
        ]
        tk.Label(sidebar, text="ATAJOS", font=("Courier New", 8, "bold"),
                 bg="#13132b", fg="#445588").pack(anchor="w", padx=10, pady=(8, 2))
        for key, desc in guide:
            row = tk.Frame(sidebar, bg="#13132b")
            row.pack(fill="x", padx=10, pady=1)
            tk.Label(row, text=key, font=("Courier New", 8, "bold"),
                     bg="#1e1e40", fg="#88aaff", width=9, anchor="center").pack(side="left")
            tk.Label(row, text=desc, font=("Courier New", 8),
                     bg="#13132b", fg="#7788aa", anchor="w").pack(side="left", padx=(4, 0))

        self._lbl_pts = tk.Label(sidebar, text="Puntos: 0",
                                 font=("Courier New", 9), bg="#13132b", fg="#6677aa")
        self._lbl_pts.pack(anchor="w", padx=10, pady=(10, 0))

        for txt, cmd, color in [
            ("💾  Guardar",         self._save,           "#1a3a2a"),
            ("✅  Guardar + siguiente", self._save_next,   "#1a2a3a"),
            ("🗑  Descartar",       self._discard_next,   "#3a1a1a"),
        ]:
            tk.Button(sidebar, text=txt, font=("Courier New", 9, "bold"),
                      bg=color, fg="#ccddee", activebackground="#223355",
                      relief="flat", padx=8, pady=5,
                      command=cmd).pack(fill="x", padx=8, pady=3)

        # area de canvas
        canvas_frame = tk.Frame(main, bg="#0f0f1a")
        canvas_frame.pack(side="left", fill="both", expand=True)

        self._annotator = AnnotatorCanvas(canvas_frame)
        self._annotator.pack(fill="both", expand=True, padx=4, pady=4)

        # ── status ──
        statusbar = tk.Frame(self.root, bg="#090916", height=24)
        statusbar.pack(fill="x")
        statusbar.pack_propagate(False)
        self._lbl_status = tk.Label(statusbar, text="Selecciona una carpeta para comenzar.",
                                    font=("Courier New", 8), bg="#090916", fg="#445566",
                                    anchor="w")
        self._lbl_status.pack(side="left", padx=10)

        self.root.bind("<KeyPress-s>", lambda e: self._save())
        self.root.bind("<KeyPress-S>", lambda e: self._save())
        self.root.bind("<KeyPress-n>", lambda e: self._save_next())
        self.root.bind("<KeyPress-N>", lambda e: self._save_next())
        self.root.bind("<KeyPress-d>", lambda e: self._discard_next())
        self.root.bind("<KeyPress-D>", lambda e: self._discard_next())
        self.root.bind("<KeyPress-q>", lambda e: self._quit())
        self.root.bind("<Escape>",     lambda e: self._quit())

        self._annotator.canvas.bind(
            "<ButtonRelease-1>", 
            self._update_pt_count, 
            add="+")
        
        self._annotator.canvas.bind(
            "<ButtonRelease-2>",
            self._update_pt_count,
            add="+"
        )

        self._annotator.canvas.bind(
            "<ButtonRelease-3>",
            self._update_pt_count,
            add="+"
        )

    # ── lista y carpeta ────────────────────────

    def _elegir_carpeta(self):
        carpeta = filedialog.askdirectory(title="Selecciona la carpeta de imágenes")
        if not carpeta:
            if self._carpeta is None:
                self.root.destroy()
            return
        self._carpeta = carpeta
        self._cargar_lista()

    def _cargar_lista(self):
        self._listbox.delete(0, tk.END)
        self._imagenes = []

        imgs = [f for f in os.listdir(self._carpeta) if f.lower().endswith(".png")]
        imgs.sort(key=lambda f: (esta_revisada(os.path.join(self._carpeta, f)), f.lower()))

        for img in imgs:
            path = os.path.join(self._carpeta, img)
            marca = "✔ " if esta_revisada(path) else "  "
            self._listbox.insert(tk.END, f"{marca}{img}")
            self._imagenes.append(path)

        self._lbl_count.config(text=f"{len(imgs)} imágenes")
        self._status(f"Carpeta: {self._carpeta}  ({len(imgs)} imágenes PNG)")

        for i, path in enumerate(self._imagenes):
            if not esta_revisada(path):
                self._open_image(i)
                return
        if self._imagenes:
            self._open_image(0)

    def _on_list_double(self, e):
        sel = self._listbox.curselection()
        if sel:
            self._open_image(sel[0])

    # ── carga de imagen ────────────────────────

    def _open_image(self, idx: int):
        if idx < 0 or idx >= len(self._imagenes):
            self._status("No hay más imágenes.")
            return

        self._current_idx = idx
        img_path = self._imagenes[idx]
        csv_path = os.path.splitext(img_path)[0] + ".csv"

        # highlight list
        self._listbox.selection_clear(0, tk.END)
        self._listbox.selection_set(idx)
        self._listbox.see(idx)

        # cargar coordenadas del nombre base de la imagen
        try:
            ul_lat, ul_lon, lr_lat, lr_lon = parse_ul_lr(img_path)
        except ValueError as ex:
            messagebox.showerror("Error de nombre", str(ex))
            return

        self._ul_lat, self._ul_lon = ul_lat, ul_lon
        self._lr_lat, self._lr_lon = lr_lat, lr_lon
        self._csv_path = csv_path

        # cargar imagen
        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception as ex:
            messagebox.showerror("Error", f"No se pudo abrir la imagen:\n{ex}")
            return

        self._img_w, self._img_h = pil_img.size

        # CSV
        if not os.path.exists(csv_path):
            self._df = pd.DataFrame({"image_name": [], "lat": [], "lon": [], "x": [], "y": []})
            self._df.to_csv(csv_path, index=False)

        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip().str.replace("\ufeff", "")
        df = ensure_palm_uid(df)
        df, changed = ensure_px_py(df, "lon", "lat", ul_lat, ul_lon, lr_lat, lr_lon,
                                   self._img_w, self._img_h)
        if changed:
            df.to_csv(csv_path, index=False)
        self._df = df

        # construir dicicionario de coordenadas de pixeles
        points_px = {}
        for _, row in df.iterrows():
            if pd.isna(row.get("px")) or pd.isna(row.get("py")):
                continue
            px, py = int(row["px"]), int(row["py"])
            if 0 <= px < self._img_w and 0 <= py < self._img_h:
                points_px[str(row[UID_COL])] = (px, py)

        # cargar en el canvas
        self._annotator.load_image(pil_img, points_px)
        self._lbl_file.config(text=os.path.basename(img_path))
        self._update_pt_count()
        self._status(f"Imagen {idx+1}/{len(self._imagenes)}: {os.path.basename(img_path)}")

    # ── actions ──────────────────────────────

    def _save(self):
        if self._df is None or self._csv_path is None:
            return
        self._df = save_csv(
            self._csv_path, self._df, self._annotator.points_px,
            self._ul_lat, self._ul_lon, self._lr_lat, self._lr_lon,
            self._img_w, self._img_h
        )
        marcar_revisada(self._imagenes[self._current_idx])
        self._cargar_lista()           # refrescar ticks
        self._listbox.selection_set(self._current_idx)
        self._status(f"[Guardado] {os.path.basename(self._csv_path)}")

    def _save_next(self):
        """Guarda la imagen actual, la marca como revisada y abre la siguiente pendiente."""
        if self._df is None or self._csv_path is None:
            return

        current_img = self._imagenes[self._current_idx]
        current_name = os.path.basename(current_img)

        self._df = save_csv(
            self._csv_path, self._df, self._annotator.points_px,
            self._ul_lat, self._ul_lon, self._lr_lat, self._lr_lon,
            self._img_w, self._img_h
        )
        marcar_revisada(current_img)

        # La imagen y sus ficheros permanecen en la carpeta original.
        # Al recargar, las imágenes revisadas se ordenan al final con un tick.
        self._cargar_lista_silent()
        self._status(f"[Guardado] {current_name}")

        # Abre automáticamente la primera imagen que todavía no esté revisada.
        self._open_next_pending()

    def _discard_next(self):
        if self._current_idx < 0 or self._current_idx >= len(self._imagenes):
            return
        movidos = descartar(self._imagenes[self._current_idx])
        print(f"[descartados/] {movidos}")
        self._annotator.clear()
        self._lbl_file.config(text="—")

        self._cargar_lista_silent()
        self._open_next_pending()

    def _quit(self):
        if self._df is not None and self._csv_path is not None:
            self._save()
        self.root.destroy()

    # ── helpers ──────────────────────────────

    def _open_next_pending(self):
        for i, path in enumerate(self._imagenes):
            if not esta_revisada(path):
                self._open_image(i)
                return
        self._status("✅  Todas las imágenes revisadas.")
        messagebox.showinfo("Listo", "No quedan más imágenes pendientes.")

    def _cargar_lista_silent(self):

        self._listbox.delete(0, tk.END)
        self._imagenes = []
        if not self._carpeta:
            return
        imgs = [f for f in os.listdir(self._carpeta) if f.lower().endswith(".png")]
        imgs.sort(key=lambda f: (esta_revisada(os.path.join(self._carpeta, f)), f.lower()))
        for img in imgs:
            path = os.path.join(self._carpeta, img)
            marca = "✔ " if esta_revisada(path) else "  "
            self._listbox.insert(tk.END, f"{marca}{img}")
            self._imagenes.append(path)
        self._lbl_count.config(text=f"{len(imgs)} imágenes")

    def _update_pt_count(self, e=None):
        n = len(self._annotator.points_px)
        self._lbl_pts.config(text=f"Puntos: {n}")

    def _status(self, msg: str):
        self._lbl_status.config(text=msg)



if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()