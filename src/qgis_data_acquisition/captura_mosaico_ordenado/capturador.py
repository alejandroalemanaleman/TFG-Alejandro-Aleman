import os


# Config

scale = 250
max_captures = 30

path_output = '/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/QGIS-obtencion_datos/datos/imagenes_mosaico'
os.makedirs(path_output, exist_ok=True)

# BBox Gran Canaria en EPSG:4326
min_lat = 27.6781
max_lat = 28.2704
min_lon = -15.9656
max_lon = -15.134

# Capa de municipios (tierra)
mun_name = 'municipios_Canarias'

# Capa de palmeras
palm_layer_name = '99_K_Mapapalmerascanarias'
FIELDS_TO_EXPORT = ["Id_palm", "Tip_amb", "Tip_amb_de", "Hibrid", "Hibrid_de", "ISLA", "MUNICIPIO"]


# Cargar municipios y unir geometrías (tierra)

mun_layers = QgsProject.instance().mapLayersByName(mun_name)
if not mun_layers:
    raise Exception(f"No se encontró la capa '{mun_name}' en el proyecto.")
mun_layer = mun_layers[0]

land_geom = None
for f in mun_layer.getFeatures():
    g = f.geometry()
    if g is None or g.isEmpty():
        continue
    land_geom = g if land_geom is None else land_geom.combine(g)

if land_geom is None:
    raise Exception("No se pudo construir la geometría de tierra (municipios_Canarias vacía o inválida).")


# Cargar palmeras + índice espacial

palm_layers = QgsProject.instance().mapLayersByName(palm_layer_name)
if not palm_layers:
    raise Exception(f"No se encontró la capa '{palm_layer_name}' en el proyecto.")
palm_layer = palm_layers[0]

palm_index = QgsSpatialIndex(palm_layer.getFeatures())

# Comprobaciones de que los CRS del mapa y capa de palmeras sean iguales
# Sino hay que crear un transformador de coordenadas para ajustarse entre ellas.

project_crs = QgsProject.instance().crs()
palm_crs = palm_layer.crs()

need_proj_to_palm = (project_crs != palm_crs)
if need_proj_to_palm:
    xform_proj_to_palm = QgsCoordinateTransform(project_crs, palm_crs, QgsProject.instance())

crs_4326 = QgsCoordinateReferenceSystem("EPSG:4326")
need_palm_to_4326 = (palm_crs != crs_4326)
if need_palm_to_4326:
    xform_palm_to_4326 = QgsCoordinateTransform(palm_crs, crs_4326, QgsProject.instance())

# Se usa solo si los CRS del proyecto y capa palmeras son distintos para asi ajustar el extent capturado al otro CRS.

def extent_project_to_palm(ext):
    """Convierte extent del CRS del proyecto al CRS de la capa de palmeras."""
    if not need_proj_to_palm:
        return ext

    corners = [
        QgsPointXY(ext.xMinimum(), ext.yMinimum()),
        QgsPointXY(ext.xMinimum(), ext.yMaximum()),
        QgsPointXY(ext.xMaximum(), ext.yMinimum()),
        QgsPointXY(ext.xMaximum(), ext.yMaximum())
    ]
    tc = [xform_proj_to_palm.transform(p) for p in corners]
    xs = [p.x() for p in tc]
    ys = [p.y() for p in tc]
    return QgsRectangle(min(xs), min(ys), max(xs), max(ys))

def palms_in_extent(extent_project):
    """Devuelve lista de features de palmeras dentro del extent visible (usando índice espacial)."""
    rect_palm = extent_project_to_palm(extent_project)
    candidate_ids = palm_index.intersects(rect_palm)
    if not candidate_ids:
        return []

    rect_geom = QgsGeometry.fromRect(rect_palm)
    palms = []
    for fid in candidate_ids:
        feat = palm_layer.getFeature(fid)
        if feat and feat.hasGeometry() and rect_geom.contains(feat.geometry()):
            palms.append(feat)
    return palms


# Canvas y tamaño de tesela

canvas = iface.mapCanvas()
canvas.zoomScale(scale)

# Colocar el canvas en el centro para medir tamaño real de una tesela a esa escala
canvas.setCenter(QgsPointXY((min_lon + max_lon) / 2, (min_lat + max_lat) / 2))
canvas.updateCanvasItemPositions()

tile_extent = canvas.extent()
tile_w = tile_extent.xMaximum() - tile_extent.xMinimum()
tile_h = tile_extent.yMaximum() - tile_extent.yMinimum()

print(f"[Info] Tile size @1:{scale} => width={tile_w} deg, height={tile_h} deg")


# Iteración tipo mosaico

capture_count = 0
row = 0

y = max_lat - tile_h / 2  # primera fila (centro)

while y >= (min_lat + tile_h / 2) and capture_count < max_captures:
    row += 1
    col = 0

    x = min_lon + tile_w / 2  # primera columna (centro)

    while x <= (max_lon - tile_w / 2) and capture_count < max_captures:
        col += 1

        center = QgsPointXY(x, y)
        canvas.setCenter(center)
        canvas.zoomScale(scale)
        canvas.updateCanvasItemPositions()

        ext = canvas.extent()
        rect_geom = QgsGeometry.fromRect(ext)

        # Saltar teselas que NO tocan tierra (mar puro)
        if not land_geom.intersects(rect_geom):
            x += tile_w
            continue

        # Esquinas UL/LR 
        ul_lat = ext.yMaximum()
        ul_lon = ext.xMinimum()
        lr_lat = ext.yMinimum()
        lr_lon = ext.xMaximum()

        base_name = (
            f"mosaico_r{row:03d}_c{col:03d}_"
            f"UL_{ul_lat:.5f}_{ul_lon:.5f}_"
            f"LR_{lr_lat:.5f}_{lr_lon:.5f}"
        )

        img_path = os.path.join(path_output, base_name + ".png")
        csv_path = os.path.join(path_output, base_name + ".csv")

        # Buscar palmeras dentro de la tesela (puede devolver 0)
        palms = palms_in_extent(ext)

        # NUEVO: si no hay palmeras, saltar (igual que el mar)
        if len(palms) < 1:
            x += tile_w
            continue

        # Guardar imagen (solo si hay al menos 1 palmera)
        canvas.refreshAllLayers()
        canvas.waitWhileRendering()
        canvas.saveAsImage(img_path)

        # Guardar CSV
        with open(csv_path, "w", encoding="utf-8") as fcsv:
            header = ["palm_fid", "x", "y", "lat", "lon"] + FIELDS_TO_EXPORT
            fcsv.write(",".join(header) + "\n")

            for pf in palms:
                fid = pf.id()
                pt = pf.geometry().asPoint()
                x0, y0 = pt.x(), pt.y()

                if need_palm_to_4326:
                    pt4326 = xform_palm_to_4326.transform(QgsPointXY(x0, y0))
                    lon4326, lat4326 = pt4326.x(), pt4326.y()
                else:
                    lon4326, lat4326 = x0, y0

                row_out = [str(fid),
                    str(x0),
                    str(y0),
                    f"{lat4326:.6f}",
                    f"{lon4326:.6f}",
                ]

                for field in FIELDS_TO_EXPORT:
                    row_out.append(str(pf[field]))

                fcsv.write(",".join(row_out) + "\n")


        capture_count += 1
        print(f"[OK] {capture_count}/{max_captures} -> {img_path} | palmeras={len(palms)} | csv={csv_path}")

        x += tile_w

    y -= tile_h

print(f"[Done] Capturas guardadas: {capture_count}")
