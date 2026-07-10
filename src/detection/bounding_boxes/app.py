import os
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import List, Tuple, Optional

import cv2 as cv
from PIL import Image, ImageTk

from functions import (
    BoxAnn,
    clamp,
    box_contains_point,
    sort_box,
    read_boxes_from_csv,
    save_boxes_to_csv,
    generate_auto_boxes_from_csv,
    csv_has_boxes,
    export_yolo_dataset,
    DISCARD_FOLDER,
    EXPORT_FOLDER,
)


# ============================================================
# CONFIG VISUAL
# ============================================================

POINT_COLOR = "#ff3b30"
POINT_OUTLINE = "#ffffff"
BOX_COLOR = "#00ff88"
BOX_SELECTED = "#ffd60a"
BOX_DIM = "#4d5a66"
POINT_DIM = "#6b7280"
BG = "#10131a"
SIDEBAR_BG = "#161b22"

MIN_BOX_SIZE = 8
HIT_RADIUS = 8
HANDLE_HIT_RADIUS = 10


# ============================================================
# CANVAS
# ============================================================

class BBoxCanvas(tk.Frame):
    def __init__(self, master, on_change=None):
        super().__init__(master, bg=BG)

        self.canvas = tk.Canvas(
            self,
            bg=BG,
            highlightthickness=0,
            cursor="crosshair"
        )
        self.canvas.pack(fill="both", expand=True)

        self.on_change = on_change

        self.img_pil = None
        self.tk_img = None
        self.img_w = 1
        self.img_h = 1

        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.points: List[Tuple[int, int]] = []
        self.boxes: List[BoxAnn] = []
        self.show_points = True

        self.selected_idx: Optional[int] = None
        self.mode = None
        self.start_canvas = None
        self.preview_rect_id = None
        self.drag_anchor_img = None
        self.drag_box_orig = None
        self.resize_handle = None

        self.canvas.bind("<Configure>", self._on_resize)
        self.canvas.bind("<ButtonPress-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<ButtonPress-3>", self._on_right_click)

    # ---------- coord transforms ----------

    def img_to_canvas(self, x, y):
        return x * self.scale + self.offset_x, y * self.scale + self.offset_y

    def canvas_to_img(self, x, y):
        return (x - self.offset_x) / self.scale, (y - self.offset_y) / self.scale

    # ---------- load / draw ----------

    def load(
        self,
        pil_img: Image.Image,
        points: List[Tuple[int, int]],
        boxes: List[BoxAnn]
    ):
        self.img_pil = pil_img
        self.img_w, self.img_h = pil_img.size
        self.points = list(points)
        self.boxes = list(boxes)
        self.selected_idx = None

        self._fit_image()
        self.redraw()

    def _fit_image(self):
        if self.img_pil is None:
            return

        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())

        sx = cw / self.img_w
        sy = ch / self.img_h

        self.scale = min(sx, sy)
        self.offset_x = (cw - self.img_w * self.scale) / 2
        self.offset_y = (ch - self.img_h * self.scale) / 2

    def redraw(self):
        self.canvas.delete("all")

        if self.img_pil is None:
            return

        new_w = max(1, int(self.img_w * self.scale))
        new_h = max(1, int(self.img_h * self.scale))

        resized = self.img_pil.resize((new_w, new_h), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(resized)

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            anchor="nw",
            image=self.tk_img
        )

        focus_box = None

        if (
            self.selected_idx is not None
            and 0 <= self.selected_idx < len(self.boxes)
        ):
            focus_box = self.boxes[self.selected_idx]

        if self.show_points:
            for px, py in self.points:
                if focus_box is not None and not box_contains_point(
                    focus_box.as_tuple(),
                    (px, py)
                ):
                    continue

                cx, cy = self.img_to_canvas(px, py)
                r = 4

                self.canvas.create_oval(
                    cx - r,
                    cy - r,
                    cx + r,
                    cy + r,
                    fill=POINT_COLOR,
                    outline=POINT_OUTLINE,
                    width=1
                )

        for i, box in enumerate(self.boxes):
            if focus_box is not None and i != self.selected_idx:
                continue

            x1, y1 = self.img_to_canvas(box.x1, box.y1)
            x2, y2 = self.img_to_canvas(box.x2, box.y2)

            if i == self.selected_idx:
                color = BOX_SELECTED
                width = 3
            else:
                color = BOX_COLOR
                width = 2

            dash = (4, 2) if box.source == "auto" else None

            self.canvas.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                outline=color,
                width=width,
                dash=dash
            )

        if focus_box is not None:
            hx1, hy1 = self.img_to_canvas(focus_box.x1, focus_box.y1)
            hx2, hy2 = self.img_to_canvas(focus_box.x2, focus_box.y2)

            handles = [
                (hx1, hy1),
                (hx2, hy1),
                (hx1, hy2),
                (hx2, hy2)
            ]

            hs = 5

            for hx, hy in handles:
                self.canvas.create_rectangle(
                    hx - hs,
                    hy - hs,
                    hx + hs,
                    hy + hs,
                    fill=BOX_SELECTED,
                    outline="white",
                    width=1
                )

    def find_box_at(self, canvas_x, canvas_y) -> Optional[int]:
        ix, iy = self.canvas_to_img(canvas_x, canvas_y)

        for idx in reversed(range(len(self.boxes))):
            box = self.boxes[idx]
            x1, y1, x2, y2 = sort_box(box.as_tuple())

            if x1 <= ix <= x2 and y1 <= iy <= y2:
                return idx

        return None

    def find_resize_handle_at(self, canvas_x, canvas_y):
        if self.selected_idx is None:
            return None

        if not (0 <= self.selected_idx < len(self.boxes)):
            return None

        box = self.boxes[self.selected_idx]

        corners = {
            "nw": (box.x1, box.y1),
            "ne": (box.x2, box.y1),
            "sw": (box.x1, box.y2),
            "se": (box.x2, box.y2),
        }

        best = None
        best_d2 = HANDLE_HIT_RADIUS ** 2 + 1

        for name, (ix, iy) in corners.items():
            cx, cy = self.img_to_canvas(ix, iy)
            d2 = (cx - canvas_x) ** 2 + (cy - canvas_y) ** 2

            if d2 <= HANDLE_HIT_RADIUS ** 2 and d2 < best_d2:
                best = name
                best_d2 = d2

        return best

    # ---------- interactions ----------

    def _on_left_down(self, event):
        self.start_canvas = (event.x, event.y)

        handle = self.find_resize_handle_at(event.x, event.y)

        if handle is not None and self.selected_idx is not None:
            self.mode = "resize_box"
            self.resize_handle = handle
            self.drag_box_orig = self.boxes[self.selected_idx].as_tuple()
            return

        hit = self.find_box_at(event.x, event.y)

        if hit is not None:
            self.selected_idx = hit
            self.mode = "move_box"
            self.drag_anchor_img = self.canvas_to_img(event.x, event.y)
            self.drag_box_orig = self.boxes[hit].as_tuple()
            self.redraw()
        else:
            self.selected_idx = None
            self.mode = "draw_box"
            self.redraw()

    def _on_left_move(self, event):
        if self.img_pil is None or self.start_canvas is None:
            return

        if self.mode == "draw_box":
            if self.preview_rect_id:
                self.canvas.delete(self.preview_rect_id)

            x1, y1 = self.start_canvas

            self.preview_rect_id = self.canvas.create_rectangle(
                x1,
                y1,
                event.x,
                event.y,
                outline=BOX_SELECTED,
                width=2,
                dash=(4, 2)
            )

        elif self.mode == "move_box" and self.selected_idx is not None:
            ax, ay = self.drag_anchor_img
            ix, iy = self.canvas_to_img(event.x, event.y)

            dx = ix - ax
            dy = iy - ay

            ox1, oy1, ox2, oy2 = self.drag_box_orig

            x1 = clamp(ox1 + dx, 0, self.img_w - 1)
            y1 = clamp(oy1 + dy, 0, self.img_h - 1)
            x2 = clamp(ox2 + dx, 0, self.img_w - 1)
            y2 = clamp(oy2 + dy, 0, self.img_h - 1)

            old_box = self.boxes[self.selected_idx]
            self.boxes[self.selected_idx] = BoxAnn(
                *sort_box((x1, y1, x2, y2)),
                source="manual",
                row_idx=old_box.row_idx
            )

            self.redraw()

            if self.on_change:
                self.on_change()

        elif (
            self.mode == "resize_box"
            and self.selected_idx is not None
            and self.resize_handle is not None
        ):
            ix, iy = self.canvas_to_img(event.x, event.y)

            ix = clamp(ix, 0, self.img_w - 1)
            iy = clamp(iy, 0, self.img_h - 1)

            ox1, oy1, ox2, oy2 = self.drag_box_orig

            if self.resize_handle == "nw":
                x1, y1, x2, y2 = ix, iy, ox2, oy2
            elif self.resize_handle == "ne":
                x1, y1, x2, y2 = ox1, iy, ix, oy2
            elif self.resize_handle == "sw":
                x1, y1, x2, y2 = ix, oy1, ox2, iy
            else:
                x1, y1, x2, y2 = ox1, oy1, ix, iy

            x1, y1, x2, y2 = sort_box((x1, y1, x2, y2))

            if (x2 - x1) < MIN_BOX_SIZE:
                if self.resize_handle in ("nw", "sw"):
                    x1 = max(0, x2 - MIN_BOX_SIZE)
                else:
                    x2 = min(self.img_w - 1, x1 + MIN_BOX_SIZE)

            if (y2 - y1) < MIN_BOX_SIZE:
                if self.resize_handle in ("nw", "ne"):
                    y1 = max(0, y2 - MIN_BOX_SIZE)
                else:
                    y2 = min(self.img_h - 1, y1 + MIN_BOX_SIZE)

            old_box = self.boxes[self.selected_idx]
            self.boxes[self.selected_idx] = BoxAnn(
                *sort_box((x1, y1, x2, y2)),
                source="manual",
                row_idx=old_box.row_idx
            )

            self.redraw()

            if self.on_change:
                self.on_change()

    def _on_left_up(self, event):
        if self.img_pil is None or self.start_canvas is None:
            return

        if self.mode == "draw_box":
            x1c, y1c = self.start_canvas
            x2c, y2c = event.x, event.y

            if self.preview_rect_id:
                self.canvas.delete(self.preview_rect_id)
                self.preview_rect_id = None

            ix1, iy1 = self.canvas_to_img(x1c, y1c)
            ix2, iy2 = self.canvas_to_img(x2c, y2c)

            x1, y1, x2, y2 = sort_box((ix1, iy1, ix2, iy2))

            if (x2 - x1) >= MIN_BOX_SIZE and (y2 - y1) >= MIN_BOX_SIZE:
                self.boxes.append(BoxAnn(x1, y1, x2, y2, source="manual"))
                self.selected_idx = len(self.boxes) - 1

                if self.on_change:
                    self.on_change()

            self.redraw()

        elif self.mode == "move_box":
            self.redraw()

        self.mode = None
        self.start_canvas = None
        self.drag_anchor_img = None
        self.drag_box_orig = None
        self.resize_handle = None

    def _on_right_click(self, event):
        hit = self.find_box_at(event.x, event.y)

        if hit is not None:
            del self.boxes[hit]
            self.selected_idx = None
            self.redraw()

            if self.on_change:
                self.on_change()

    def _on_resize(self, _event):
        if self.img_pil is not None:
            self._fit_image()
            self.redraw()


# ============================================================
# APP
# ============================================================

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("BBox Annotator - Palmeras")
        self.root.geometry("1440x900")
        self.root.configure(bg=BG)

        self.folder = None
        self.images: List[str] = []
        self.current_idx = -1

        self.current_img_path = None
        self.current_csv_path = None

        self.current_pil = None
        self.current_np = None

        self._build_ui()

        self.root.bind("<KeyPress-s>", lambda e: self.save_current())
        self.root.bind("<KeyPress-n>", lambda e: self.next_image())
        self.root.bind("<KeyPress-p>", lambda e: self.prev_image())
        self.root.bind("<KeyPress-e>", lambda e: self.export_all())
        self.root.bind("<KeyPress-r>", lambda e: self.regenerate_auto())
        self.root.bind("<KeyPress-g>", lambda e: self.toggle_points())
        self.root.bind("<Delete>", lambda e: self.delete_selected())
        self.root.bind("<BackSpace>", lambda e: self.delete_selected())

        self.choose_folder()

    def _build_ui(self):
        top = tk.Frame(self.root, bg=BG, height=46)
        top.pack(fill="x")
        top.pack_propagate(False)

        def btn(parent, text, cmd):
            return tk.Button(
                parent,
                text=text,
                command=cmd,
                relief="flat",
                bg="#243041",
                fg="black",
                activebackground="#32445c"
            )

        btn(top, "📁 Carpeta", self.choose_folder).pack(side="left", padx=6, pady=6)
        btn(top, "💾 Guardar", self.save_current).pack(side="left", padx=6)
        btn(top, "⏮ Guardar + anterior", self.prev_image).pack(side="left", padx=6)
        btn(top, "⏭ Guardar + siguiente", self.next_image).pack(side="left", padx=6)
        btn(top, "♻ Regenerar auto", self.regenerate_auto).pack(side="left", padx=6)

        self.toggle_points_btn = btn(top, "📍 Ocultar puntos", self.toggle_points)
        self.toggle_points_btn.pack(side="left", padx=6)

        btn(top, "📦 Exportar todo", self.export_all).pack(side="left", padx=6)
        btn(top, "Descartar", self.discard_image).pack(side="left", padx=6)

        self.info_label = tk.Label(
            top,
            text="—",
            bg=BG,
            fg="#d0d7de",
            anchor="w"
        )
        self.info_label.pack(side="left", fill="x", expand=True, padx=10)

        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True)

        sidebar = tk.Frame(main, bg=SIDEBAR_BG, width=280)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(
            sidebar,
            text="Imágenes",
            bg=SIDEBAR_BG,
            fg="white",
            font=("Arial", 11, "bold")
        ).pack(anchor="w", padx=10, pady=(10, 6))

        self.listbox = tk.Listbox(
            sidebar,
            bg="#0d1117",
            fg="#c9d1d9",
            selectbackground="#1f6feb",
            relief="flat"
        )
        self.listbox.pack(fill="both", expand=True, padx=10, pady=6)
        self.listbox.bind("<Double-Button-1>", self._on_list_double)

        self.count_label = tk.Label(
            sidebar,
            text="Puntos: 0 | Boxes: 0",
            bg=SIDEBAR_BG,
            fg="#8b949e"
        )
        self.count_label.pack(anchor="w", padx=10, pady=6)

        help_text = (
            "Ratón:\n"
            " - arrastrar en vacío: crear box\n"
            " - arrastrar dentro de una box: moverla\n"
            " - click derecho en box: borrar\n\n"
            "Atajos:\n"
            " s = guardar\n"
            " n = siguiente\n"
            " p = anterior\n"
            " r = regenerar auto\n"
            " e = exportar todo\n"
            " Supr = borrar box seleccionada\n\n"
        )

        tk.Label(
            sidebar,
            text=help_text,
            justify="left",
            bg=SIDEBAR_BG,
            fg="#8b949e"
        ).pack(anchor="w", padx=10, pady=8)

        self.canvas_widget = BBoxCanvas(main, on_change=self.update_counts)
        self.canvas_widget.pack(side="left", fill="both", expand=True)

    # ---------- file management ----------

    def choose_folder(self):
        folder = filedialog.askdirectory(title="Selecciona carpeta con PNG + CSV")

        if not folder:
            return

        self.folder = folder
        self.reload_file_list()

    def reload_file_list(self):
        self.images = []
        self.listbox.delete(0, tk.END)

        for name in sorted(os.listdir(self.folder)):
            if name.lower().endswith(".png"):
                full = os.path.join(self.folder, name)
                self.images.append(full)

                csv_path = os.path.splitext(full)[0] + ".csv"
                mark = "✔ " if csv_has_boxes(csv_path) else "  "

                self.listbox.insert(tk.END, f"{mark}{name}")

        if self.images:
            self.open_image(0)

    def _on_list_double(self, _event):
        sel = self.listbox.curselection()

        if sel:
            self.open_image(sel[0])

    def open_image(self, idx: int):
        if idx < 0 or idx >= len(self.images):
            return

        self.current_idx = idx
        self.current_img_path = self.images[idx]
        self.current_csv_path = os.path.splitext(self.current_img_path)[0] + ".csv"

        img_bgr = cv.imread(self.current_img_path)

        if img_bgr is None:
            messagebox.showerror(
                "Error",
                f"No se pudo abrir:\n{self.current_img_path}"
            )
            return

        img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)

        self.current_np = img_rgb
        self.current_pil = Image.fromarray(img_rgb)

        points, boxes = read_boxes_from_csv(
            self.current_csv_path,
            self.current_pil.width,
            self.current_pil.height,
            img_rgb=img_rgb,
            generate_missing=True
        )

        self.canvas_widget.load(self.current_pil, points, boxes)

        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(idx)
        self.listbox.see(idx)

        self.info_label.config(text=os.path.basename(self.current_img_path))
        self.update_counts()

    # ---------- actions ----------

    def save_current(self):
        if self.current_csv_path is None or self.current_pil is None:
            return

        w, h = self.current_pil.size

        save_boxes_to_csv(
            self.current_csv_path,
            self.canvas_widget.boxes,
            w,
            h
        )

        self.reload_marks_only()

        self.info_label.config(
            text=f"Guardado: {os.path.basename(self.current_csv_path)}"
        )

    def reload_marks_only(self):
        selected = self.current_idx

        self.listbox.delete(0, tk.END)

        for full in self.images:
            csv_path = os.path.splitext(full)[0] + ".csv"
            mark = "✔ " if csv_has_boxes(csv_path) else "  "

            self.listbox.insert(tk.END, f"{mark}{os.path.basename(full)}")

        if selected is not None and 0 <= selected < len(self.images):
            self.listbox.selection_set(selected)
            self.listbox.see(selected)

    def next_image(self):
        self.save_current()

        if self.current_idx + 1 < len(self.images):
            self.open_image(self.current_idx + 1)

    def prev_image(self):
        self.save_current()

        if self.current_idx - 1 >= 0:
            self.open_image(self.current_idx - 1)

    def regenerate_auto(self):
        if self.current_np is None:
            return

        if self.current_csv_path is None:
            return

        if not messagebox.askyesno(
            "Regenerar",
            "Esto sustituirá las cajas actuales por propuestas automáticas para esta imagen."
        ):
            return

        self.canvas_widget.boxes = generate_auto_boxes_from_csv(
            self.current_csv_path,
            self.current_np
        )
        self.canvas_widget.selected_idx = None
        self.canvas_widget.redraw()
        self.update_counts()

    def delete_selected(self):
        idx = self.canvas_widget.selected_idx

        if idx is not None and 0 <= idx < len(self.canvas_widget.boxes):
            del self.canvas_widget.boxes[idx]
            self.canvas_widget.selected_idx = None
            self.canvas_widget.redraw()
            self.update_counts()

    def toggle_points(self):
        self.canvas_widget.show_points = not self.canvas_widget.show_points

        if self.canvas_widget.show_points:
            self.toggle_points_btn.config(text="📍 Ocultar puntos")
        else:
            self.toggle_points_btn.config(text="📍 Mostrar puntos")

        self.canvas_widget.redraw()

    def export_all(self):
        if not self.folder:
            return

        exported = export_yolo_dataset(self.folder, self.images)
        export_dir = os.path.join(self.folder, EXPORT_FOLDER)

        labels_dir = os.path.join(export_dir, "labels")

        messagebox.showinfo(
            "Exportación completa",
            f"Exportados {exported} archivos TXT a:\n{labels_dir}"
        )

    def update_counts(self):
        self.count_label.config(
            text=(
                f"Puntos: {len(self.canvas_widget.points)} | "
                f"Boxes: {len(self.canvas_widget.boxes)}"
            )
        )

    def discard_image(self):
        if self.current_img_path is None:
            return

        if not messagebox.askyesno(
            "Descartar",
            "¿Seguro que quieres descartar esta imagen? Se moverá con sus datos a la carpeta 'descartados'."
        ):
            return

        idx_to_load = self.current_idx

        try:
            discard_dir = os.path.join(self.folder, DISCARD_FOLDER)
            os.makedirs(discard_dir, exist_ok=True)

            filename_ext = os.path.basename(self.current_img_path)
            filename_no_ext = os.path.splitext(filename_ext)[0]

            for file in os.listdir(self.folder):
                if file.startswith(filename_no_ext):
                    full_path = os.path.join(self.folder, file)

                    if os.path.isfile(full_path):
                        target_path = os.path.join(discard_dir, file)

                        if os.path.exists(target_path):
                            os.remove(target_path)

                        shutil.move(full_path, target_path)

            self.images = []

            for name in sorted(os.listdir(self.folder)):
                if name.lower().endswith(".png"):
                    self.images.append(os.path.join(self.folder, name))

            if not self.images:
                self.current_img_path = None
                self.canvas_widget.canvas.delete("all")
                self.listbox.delete(0, tk.END)
                self.info_label.config(text="No quedan imágenes")

                messagebox.showinfo(
                    "Fin",
                    "No quedan más imágenes en la carpeta."
                )
            else:
                if idx_to_load >= len(self.images):
                    idx_to_load = len(self.images) - 1

                self.reload_marks_only()
                self.open_image(idx_to_load)

        except Exception as e:
            messagebox.showerror(
                "Error",
                f"No se pudo descartar el archivo: {e}"
            )