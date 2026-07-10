
import os
import random

# Config
scale = 250
MAX_PER_TIP = 100
MIN_DIST_M = 500

path_output = "/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/QGIS-obtencion_datos/datos/capturas_aereas_palmeras"
os.makedirs(path_output, exist_ok=True)

palm_layer_name = "99_K_Mapapalmerascanarias"
FIELDS_TO_EXPORT = ["Id_palm", "Tip_amb", "Tip_amb_de", "Hibrid", "Hibrid_de", "ISLA", "MUNICIPIO"]
TIP_AMBS = ["na", "ru", "rd", "ud", "uj", "vi", "ot", "?"]
ISLA_OBJ = "GRAN CANARIA"

# Helpers

def feature_to_pointxy(feat):
    """Devuelve un QgsPointXY representativo de la geometría."""
    g = feat.geometry()
    if g is None or g.isEmpty():
        return None

    gt = QgsWkbTypes.geometryType(g.wkbType())

    if gt == QgsWkbTypes.PointGeometry:
        if QgsWkbTypes.isMultiType(g.wkbType()):
            mp = g.asMultiPoint()
            return QgsPointXY(mp[0]) if mp else None
        else:
            return QgsPointXY(g.asPoint())

    p = g.pointOnSurface()
    if p and not p.isEmpty():
        return QgsPointXY(p.asPoint())

    c = g.centroid()
    if c and not c.isEmpty():
        return QgsPointXY(c.asPoint())

    return None

def dist2(a, b):
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy

def safe_str(s):
    return str(s).replace(" ", "_").replace("/", "_")

def palms_in_rect_palm(rect_palm):
    """Devuelve solo las palmeras cuyo punto cae dentro del rectángulo."""
    candidate_ids = palm_index.intersects(rect_palm)
    if not candidate_ids:
        return []

    out = []
    for fid in candidate_ids:
        feat = palm_layer.getFeature(fid)
        if not feat or not feat.hasGeometry():
            continue

        p = feature_to_pointxy(feat)
        if p is None:
            continue

        if rect_palm.contains(p):
            out.append(feat)

    return out

def extent_canvas_to_palm(ext_canvas):
    """Transforma el extent real visible del canvas al CRS de la capa de palmeras."""
    if not need_canvas_to_palm:
        return ext_canvas

    corners = [
        QgsPointXY(ext_canvas.xMinimum(), ext_canvas.yMinimum()),
        QgsPointXY(ext_canvas.xMinimum(), ext_canvas.yMaximum()),
        QgsPointXY(ext_canvas.xMaximum(), ext_canvas.yMinimum()),
        QgsPointXY(ext_canvas.xMaximum(), ext_canvas.yMaximum())
    ]

    tc = [xform_canvas_to_palm.transform(p) for p in corners]
    xs = [p.x() for p in tc]
    ys = [p.y() for p in tc]

    return QgsRectangle(min(xs), min(ys), max(xs), max(ys))

def rect_bbox_4326_from_palm_rect(rect_palm):
    """Devuelve UL/LR del rectángulo en EPSG:4326 para ponerlo en el nombre."""
    ul = QgsPointXY(rect_palm.xMinimum(), rect_palm.yMaximum())
    lr = QgsPointXY(rect_palm.xMaximum(), rect_palm.yMinimum())

    if need_palm_to_4326:
        ul2 = xform_palm_to_4326.transform(ul)
        lr2 = xform_palm_to_4326.transform(lr)
        return (ul2.y(), ul2.x(), lr2.y(), lr2.x())
    else:
        return (ul.y(), ul.x(), lr.y(), lr.x())

# Cargar capa palmeras
palm_layers = QgsProject.instance().mapLayersByName(palm_layer_name)
if not palm_layers:
    raise Exception(f"No se encontró la capa '{palm_layer_name}' en el proyecto.")

palm_layer = palm_layers[0]

print("[Info] Palm layer:", palm_layer.name(), "|", QgsWkbTypes.displayString(palm_layer.wkbType()))
print("[Info] Palm CRS:", palm_layer.crs().authid())

# Ocultar capa de palmeras para que no salga la simbología en las capturas
root = QgsProject.instance().layerTreeRoot()
palm_node = root.findLayer(palm_layer.id())
if palm_node:
    palm_node.setItemVisibilityChecked(False)

# Índice espacial
palm_index = QgsSpatialIndex(palm_layer.getFeatures())

# Canvas y CRS
canvas = iface.mapCanvas()
canvas_crs = canvas.mapSettings().destinationCrs()
palm_crs = palm_layer.crs()

# Transform palmera -> canvas
need_palm_to_canvas = (palm_crs != canvas_crs)
if need_palm_to_canvas:
    xform_palm_to_canvas = QgsCoordinateTransform(palm_crs, canvas_crs, QgsProject.instance())

# Transform canvas -> palmera
need_canvas_to_palm = (canvas_crs != palm_crs)
if need_canvas_to_palm:
    xform_canvas_to_palm = QgsCoordinateTransform(canvas_crs, palm_crs, QgsProject.instance())

# Transform palmera -> 4326
crs_4326 = QgsCoordinateReferenceSystem("EPSG:4326")
need_palm_to_4326 = (palm_crs != crs_4326)
if need_palm_to_4326:
    xform_palm_to_4326 = QgsCoordinateTransform(palm_crs, crs_4326, QgsProject.instance())

# Transform palmera -> UTM 32628 para distancias
crs_utm = QgsCoordinateReferenceSystem("EPSG:32628")
need_palm_to_utm = (palm_crs != crs_utm)
if need_palm_to_utm:
    xform_palm_to_utm = QgsCoordinateTransform(palm_crs, crs_utm, QgsProject.instance())

min_dist2 = MIN_DIST_M * MIN_DIST_M

# -----------------------------
# 1) Filtrar candidatas de Gran Canaria por Tip_amb
# -----------------------------
req = QgsFeatureRequest()
req.setSubsetOfAttributes(FIELDS_TO_EXPORT, palm_layer.fields())
req.setFilterExpression(f"\"ISLA\" = '{ISLA_OBJ}'")

cands = {t: [] for t in TIP_AMBS}
total_seen = 0

for f in palm_layer.getFeatures(req):
    total_seen += 1
    if not f.hasGeometry():
        continue

    t = str(f["Tip_amb"])
    if t in cands:
        cands[t].append(f)

print(f"[Info] total features leídas tras filtro ISLA={ISLA_OBJ}: {total_seen}")
for t in TIP_AMBS:
    print(f"[Info] candidatos Tip_amb={t}: {len(cands[t])}")

# 2) Selección aleatoria por Tip_amb
selected = {t: [] for t in TIP_AMBS}
selected_pts_utm = {t: [] for t in TIP_AMBS}

for t in TIP_AMBS:
    feats = cands[t][:]
    random.shuffle(feats)

    for f in feats:
        if len(selected[t]) >= MAX_PER_TIP:
            break

        pxy = feature_to_pointxy(f)
        if pxy is None:
            continue

        if need_palm_to_utm:
            p_utm = xform_palm_to_utm.transform(pxy)
            ux, uy = p_utm.x(), p_utm.y()
        else:
            ux, uy = pxy.x(), pxy.y()

        ok = True
        for q in selected_pts_utm[t]:
            if dist2((ux, uy), q) < min_dist2:
                ok = False
                break

        if ok:
            selected[t].append(f)
            selected_pts_utm[t].append((ux, uy))

    print(f"[OK] seleccionadas Tip_amb={t}: {len(selected[t])}/{MAX_PER_TIP}")

# 3) Capturas
canvas.zoomScale(scale)
capture_total = 0

for t in TIP_AMBS:
    for f in selected[t]:
        pxy = feature_to_pointxy(f)
        if pxy is None:
            continue

        cx, cy = pxy.x(), pxy.y()

        # Centrar canvas en la palmera
        center = QgsPointXY(cx, cy)
        if need_palm_to_canvas:
            center = xform_palm_to_canvas.transform(center)

        canvas.setCenter(center)
        canvas.zoomScale(scale)
        canvas.refresh()
        canvas.waitWhileRendering()
        QgsApplication.processEvents()

        # Extent REAL visible en pantalla
        ext_canvas = canvas.extent()

        # Transformar extent visible al CRS de palmeras
        rect_palm = extent_canvas_to_palm(ext_canvas)

        # Palmeras realmente visibles
        palms = palms_in_rect_palm(rect_palm)

        # BBox para el nombre
        ul_lat, ul_lon, lr_lat, lr_lon = rect_bbox_4326_from_palm_rect(rect_palm)

        id_palm = safe_str(f["Id_palm"]) if "Id_palm" in f.fields().names() else safe_str(f.id())
        muni = safe_str(f["MUNICIPIO"]) if "MUNICIPIO" in f.fields().names() else "NA"

        base_name = (
            f"tip_{t}_mun_{muni}_"
            f"UL_{ul_lat:.6f}_{ul_lon:.6f}_LR_{lr_lat:.6f}_{lr_lon:.6f}"
        )

        img_path = os.path.join(path_output, base_name + ".png")
        csv_path = os.path.join(path_output, base_name + ".csv")

        # Guardar imagen
        canvas.saveAsImage(img_path)

        # Guardar CSV
        with open(csv_path, "w", encoding="utf-8") as fcsv:
            header = ["palm_fid", "x", "y", "lat", "lon"] + FIELDS_TO_EXPORT
            fcsv.write(",".join(header) + "\n")

            for pf in palms:
                fid = pf.id()
                ppf = feature_to_pointxy(pf)
                if ppf is None:
                    continue

                x0, y0 = ppf.x(), ppf.y()

                if need_palm_to_4326:
                    p4326 = xform_palm_to_4326.transform(QgsPointXY(x0, y0))
                    lon4326, lat4326 = p4326.x(), p4326.y()
                else:
                    lon4326, lat4326 = x0, y0

                row_out = [
                    str(fid),
                    str(x0),
                    str(y0),
                    f"{lat4326:.6f}",
                    f"{lon4326:.6f}",
                ]

                for field in FIELDS_TO_EXPORT:
                    row_out.append(str(pf[field]))

                fcsv.write(",".join(row_out) + "\n")

        capture_total += 1
        print(f"[OK] tip={t} -> {img_path} | palms_in_rect={len(palms)} | csv={csv_path}")


print(f"[Done] capturas totales: {capture_total}")
print("[Done] por tipo:", {t: len(selected[t]) for t in TIP_AMBS})

# Volver a mostrar la capa de palmeras
if palm_node:
    palm_node.setItemVisibilityChecked(True)