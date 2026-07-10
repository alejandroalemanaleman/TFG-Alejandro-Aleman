En este repositorio se incluye principalmente el código desarrollado y utilizado durante la realización del trabajo.

**Nota sobre los datos de prueba:**

Aunque no se requiere explícitamente la inclusión de los datos, se han añadido algunas capturas aéreas junto con sus correspondientes archivos `.csv` y anotaciones `.txt` en formato YOLO. Estos datos permiten disponer de una referencia y probar tanto el funcionamiento del pipeline completo, el anotador o el programa de ajuste de cajas delimitadoras (bounding boxes).

## Ejecución de la aplicación final

La aplicación final requiere Python y las siguientes dependencias:

- Streamlit
- streamlit-folium
- PyTorch
- torchvision
- Ultralytics
- NumPy
- pandas
- Pillow
- Requests
- Folium
- pyproj

Las dependencias pueden instalarse mediante el siguiente comando:

```bash
python -m pip install streamlit streamlit-folium torch torchvision ultralytics numpy pandas Pillow requests folium pyproj
```

Una vez instaladas, la aplicación debe ejecutarse desde el directorio que contiene el archivo `main.py`:

```bash
streamlit run main.py
```