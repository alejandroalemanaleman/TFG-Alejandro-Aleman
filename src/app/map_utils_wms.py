# map_utils_wms.py

from pathlib import Path
from io import BytesIO

import requests
import folium
from PIL import Image
from pyproj import Transformer


# ============================================================
# CREAR MAPA
# ============================================================

def crear_mapa_gran_canaria(wms_url, wms_layer):
    """
    Crea un mapa interactivo centrado en Gran Canaria.

    Parameters
    ----------
    wms_url : str
        URL del servicio WMS.

    wms_layer : str
        Nombre de la capa WMS.

    Returns
    -------
    folium.Map
        Mapa interactivo.
    """

    centro_gc = [27.95, -15.60]

    m = folium.Map(
        location=centro_gc,
        zoom_start=12,
        tiles=None
    )

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/"
              "World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satélite",
        overlay=False,
        control=True
    ).add_to(m)

    folium.raster_layers.WmsTileLayer(
        url=wms_url,
        layers=wms_layer,
        name="Ortofoto WMS IDECanarias",
        fmt="image/jpeg",
        transparent=False,
        version="1.1.1",
        attr="GRAFCAN / IDECanarias",
        overlay=True,
        control=True
    ).add_to(m)

    folium.LayerControl().add_to(m)
    m.add_child(folium.LatLngPopup())

    return m


# ============================================================
#RECORTE WMS
# ============================================================

def pedir_recorte_wms(
    wms_url,
    layer,
    lat,
    lon,
    ancho_m,
    alto_m,
    width,
    height,
    output_dir,
    crs="EPSG:32628"
):
    """
    Solicita al WMS una imagen rectangular alrededor de un punto.

    El punto se recibe en latitud/longitud EPSG:4326.
    Después se transforma a EPSG:32628 para crear un BBOX en metros.

    Parameters
    ----------
    wms_url : str
        URL del servicio WMS.

    layer : str
        Nombre de la capa WMS.

    lat : float
        Latitud del punto seleccionado.

    lon : float
        Longitud del punto seleccionado.

    ancho_m : float
        Ancho real del recorte en metros.

    alto_m : float
        Alto real del recorte en metros.

    width : int
        Anchura de la imagen de salida en píxeles.

    height : int
        Altura de la imagen de salida en píxeles.

    output_dir : str or Path
        Carpeta de salida.

    crs : str
        CRS usado para el BBOX WMS.

    Returns
    -------
    image : PIL.Image
        Imagen devuelta por el WMS.

    info : dict
        Información técnica del recorte.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        crs,
        always_xy=True
    )

    x, y = transformer.transform(lon, lat)

    mitad_ancho = ancho_m / 2
    mitad_alto = alto_m / 2

    minx = x - mitad_ancho
    maxx = x + mitad_ancho
    miny = y - mitad_alto
    maxy = y + mitad_alto

    bbox = f"{minx},{miny},{maxx},{maxy}"

    params = {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": layer,
        "STYLES": "",
        "SRS": crs,
        "BBOX": bbox,
        "WIDTH": width,
        "HEIGHT": height,
        "FORMAT": "image/jpeg"
    }

    response = requests.get(
        wms_url,
        params=params,
        timeout=30
    )

    content_type = response.headers.get("Content-Type", "")

    if response.status_code != 200:
        raise RuntimeError(
            f"Error HTTP {response.status_code} al pedir el WMS.\n"
            f"URL solicitada:\n{response.url}"
        )

    if "image" not in content_type.lower():
        texto = response.text[:1000]

        raise RuntimeError(
            "El servidor no devolvió una imagen.\n\n"
            f"Content-Type: {content_type}\n"
            f"Respuesta del servidor:\n{texto}\n\n"
            f"URL solicitada:\n{response.url}"
        )

    image = Image.open(BytesIO(response.content)).convert("RGB")

    output_path = output_dir / "recorte_wms_horizontal.jpg"
    image.save(output_path)

    info = {
        "lat": lat,
        "lon": lon,
        "crs": crs,
        "x_utm": x,
        "y_utm": y,
        "ancho_m": ancho_m,
        "alto_m": alto_m,
        "bbox": bbox,
        "width_px": width,
        "height_px": height,
        "layer": layer,
        "wms_url": wms_url,
        "request_url": response.url,
        "output_path": str(output_path)
    }

    return image, info