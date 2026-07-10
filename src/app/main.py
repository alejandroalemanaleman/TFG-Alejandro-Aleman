# main.py

from pathlib import Path

import streamlit as st
import torch
from streamlit_folium import st_folium

from map_utils_wms import (
    crear_mapa_gran_canaria,
    pedir_recorte_wms
)

from detection_classification_utils import (
    cargar_detector,
    cargar_clasificador,
    pipeline_deteccion_clasificacion,
    resultados_a_dataframe
)


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

OUTPUT_DIR = Path("outputs")

# ----------------------------
# Servicio WMS
# ----------------------------
WMS_URL = "https://idecan1.grafcan.es/ServicioWMS/OrtoExpress?"
WMS_LAYER = "ortoexpress"

# ----------------------------
# Modelos
# ----------------------------
DETECTOR_PATH = "/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/detection/results/training/RT-DETR/tfg_deteccion_palmeras_x/weights/best.pt"
CLASIFICADOR_PATH = "/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/clasification/results/RN34_finetuning_all_layers/best_model.pth"

ARQUITECTURA_CLASIFICADOR = "resnet34"

# MUY IMPORTANTE:
# Este orden debe coincidir con el class_to_idx usado al entrenar.
# En tu caso habías usado:
# {'canaria': 0, 'no_canaria': 1}
CLASS_NAMES = ["canaria", "no_canaria"]

# ----------------------------
# Recorte del mapa
# ----------------------------
ANCHO_RECORTE_M = 75
ALTO_RECORTE_M = 50
WIDTH_PX = 1200

# ----------------------------
# Parámetros de detección
# ----------------------------
CONF_DETECCION = 0.68468
NMS_IOU = 0.7
IMGSZ_YOLO = 800


# ============================================================
# DISPOSITIVO
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return "cuda"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"

    return "cpu"


DEVICE = get_device()


# ============================================================
# CARGA DE MODELOS CON CACHE
# ============================================================

@st.cache_resource
def cargar_modelos():
    detector = cargar_detector(DETECTOR_PATH)

    clasificador, transform = cargar_clasificador(
        model_path=CLASIFICADOR_PATH,
        arquitectura=ARQUITECTURA_CLASIFICADOR,
        num_classes=len(CLASS_NAMES),
        device=DEVICE
    )

    return detector, clasificador, transform


# ============================================================
# INTERFAZ
# ============================================================

st.set_page_config(
    page_title="Detección y clasificación de palmeras",
    layout="wide"
)

st.title("Detección y clasificación de palmeras en imágenes aéreas")

st.markdown(
    """
    Selecciona un punto sobre el mapa de Gran Canaria.  
    La aplicación generará un recorte aéreo alrededor del punto seleccionado,
    detectará las palmeras presentes y las clasificará como **canaria** o **no canaria**.
    """
)


st.sidebar.header("Configuración fija")

ancho_recorte_m = ANCHO_RECORTE_M
alto_recorte_m = ALTO_RECORTE_M
width_px = WIDTH_PX
height_px = int(width_px * alto_recorte_m / ancho_recorte_m)
conf_deteccion = CONF_DETECCION

st.sidebar.write(f"Dispositivo usado: **{DEVICE}**")
st.sidebar.write(f"Recorte: **{ancho_recorte_m} m × {alto_recorte_m} m**")
st.sidebar.write(f"Imagen WMS: **{width_px} × {height_px} px**")
st.sidebar.write(f"Confianza mínima de detección: **{conf_deteccion:.3f}**")
st.sidebar.write(f"IoU NMS: **{NMS_IOU:.2f}**")
st.sidebar.write(f"imgsz detector: **{IMGSZ_YOLO}**")
st.set_page_config(
    page_title="Detección y clasificación de palmeras",
    page_icon="🌴",  
    layout="wide"
)

# ============================================================
# MAPA Y RESULTADOS
# ============================================================

col_mapa, col_panel = st.columns([2, 1])

with col_mapa:
    st.subheader("Mapa de selección")

    mapa = crear_mapa_gran_canaria(
        wms_url=WMS_URL,
        wms_layer=WMS_LAYER
    )

    map_data = st_folium(
        mapa,
        width=950,
        height=650,
        returned_objects=["last_clicked"]
    )


with col_panel:
    st.subheader("Zona seleccionada")

    last_clicked = map_data.get("last_clicked")

    if last_clicked is None:
        st.info("Haz clic en un punto del mapa para seleccionar una zona.")
    else:
        lat = last_clicked["lat"]
        lon = last_clicked["lng"]

        st.write("Punto seleccionado:")
        st.write(f"**Latitud:** {lat:.6f}")
        st.write(f"**Longitud:** {lon:.6f}")

        analizar = st.button("Analizar zona seleccionada")

        if analizar:
            try:
                with st.spinner("Cargando modelos..."):
                    detector, clasificador, transform = cargar_modelos()

                with st.spinner("Solicitando recorte WMS..."):
                    recorte_img, info_recorte = pedir_recorte_wms(
                        wms_url=WMS_URL,
                        layer=WMS_LAYER,
                        lat=lat,
                        lon=lon,
                        ancho_m=ancho_recorte_m,
                        alto_m=alto_recorte_m,
                        width=width_px,
                        height=height_px,
                        output_dir=OUTPUT_DIR
                    )

                st.image(
                    recorte_img,
                    caption="Recorte obtenido del WMS",
                    use_container_width=True
                )

                with st.spinner("Detectando y clasificando palmeras..."):
                    imagen_anotada, resultados = pipeline_deteccion_clasificacion(
                        image=recorte_img,
                        detector=detector,
                        clasificador=clasificador,
                        transform=transform,
                        class_names=CLASS_NAMES,
                        device=DEVICE,
                        conf_deteccion=conf_deteccion,
                        imgsz=IMGSZ_YOLO,
                        iou=NMS_IOU
                    )

                st.session_state["imagen_anotada"] = imagen_anotada
                st.session_state["resultados"] = resultados
                st.session_state["info_recorte"] = info_recorte

                st.success("Análisis completado correctamente.")

            except Exception as e:
                st.error("Se produjo un error durante el análisis.")
                st.exception(e)


# ============================================================
# VISUALIZACIÓN DE RESULTADOS
# ============================================================

if "imagen_anotada" in st.session_state:

    st.divider()

    st.subheader("Resultado de detección y clasificación")

    imagen_anotada = st.session_state["imagen_anotada"]
    resultados = st.session_state["resultados"]

    total_palmeras = len(resultados)
    total_canarias = sum(1 for r in resultados if r["clase"] == "canaria")
    total_no_canarias = sum(1 for r in resultados if r["clase"] == "no_canaria")

    col_img, col_resumen = st.columns([3, 1])

    with col_img:
        st.image(
            imagen_anotada,
            caption="Imagen anotada con detecciones y clasificación",
            use_container_width=True
        )

    with col_resumen:
        st.metric("Palmeras detectadas", total_palmeras)
        st.metric("Palmeras canarias", total_canarias)
        st.metric("Palmeras no canarias", total_no_canarias)

    st.subheader("Tabla de resultados")

    df_resultados = resultados_a_dataframe(resultados)

    if len(df_resultados) > 0:
        st.dataframe(df_resultados, use_container_width=True)

        csv = df_resultados.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Descargar resultados CSV",
            data=csv,
            file_name="resultados_palmeras.csv",
            mime="text/csv"
        )
    else:
        st.warning("No se detectaron palmeras en la zona seleccionada.")

    with st.expander("Información técnica del recorte"):
        st.json(st.session_state["info_recorte"])