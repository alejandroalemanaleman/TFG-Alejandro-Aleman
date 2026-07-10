from pathlib import Path
import pandas as pd
from clasification.seleccion_palmeras.funciones import *

# =========================
# CONFIGURACIÓN
# =========================


OUTPUT_DIR = Path("/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/clasification/processed")
OUTPUT_CSV = OUTPUT_DIR / "palmeras_seleccionadas.csv"

N_CANARIAS = 300
RANDOM_STATE = 42

MAX_PER_IMAGE = 5

COL_IMAGE = "base_name"
COL_TIPO = "Hibrid_de"        # tipo de palmera
COL_TIP_AMB = "tipo_amb"      
COL_BBOX_W = "bbox_w_norm"
COL_BBOX_H = "bbox_h_norm"



# =========================
# main
# =========================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pasamos de un csv por imagen a csv unico
    df = obtener_csv_unico("/Users/alejandroalemanaleman/Downloads/Universidad_local/TFG/QGIS/data/clasification/intermediate/capturas_aereas_palmeras")
    
    # Crear área del bbox
    df["bbox_area"] = df[COL_BBOX_W] * df[COL_BBOX_H]

    # Asignar clase final
    df["final_class"] = df[COL_TIPO].apply(asignar_clase)

    # Eliminar palmeras nuevas, clases desconocidas o sin clase
    df = df[df["final_class"].notna()].copy()
    df["final_class"] = df["final_class"].astype(int)

    # Separar clases
    df_canarias = df[df["final_class"] == 0].copy()
    df_no_canarias = df[df["final_class"] == 1].copy()

    print(f"Total canarias disponibles: {len(df_canarias)}")
    print(f"Total no canarias disponibles: {len(df_no_canarias)}")

    # Clasificar tamaño solo sobre canarias
    df_canarias = asignar_tamano(df_canarias)

    objetivos_tam = {
        "s": int(N_CANARIAS * 0.4),
        "m": int(N_CANARIAS * 0.4),
        "l": int(N_CANARIAS * 0.2)
    }

    muestras = []

    for size_group, n_objetivo in objetivos_tam.items():
        subset = df_canarias[df_canarias["bbox_size_group"] == size_group].copy()

        if len(subset) == 0:
            print(f"[Aviso] No hay canarias en grupo {size_group}")
            continue

        # Muestreo intentando equilibrar por tipo de ambiente
        sampled_parts = []

        tipos_amb = subset[COL_TIP_AMB].dropna().unique()
        n_por_amb = max(1, n_objetivo // len(tipos_amb))

        for amb in tipos_amb:
            subset_amb = subset[subset[COL_TIP_AMB] == amb]
            n_sample = min(n_por_amb, len(subset_amb))

            sampled = sample_con_limite_por_imagen(
                subset_amb,
                n_sample,
                col_image=COL_IMAGE,
                max_per_image=MAX_PER_IMAGE,
                random_state=RANDOM_STATE
            )

            sampled_parts.append(sampled)

        sampled_group = pd.concat(sampled_parts, ignore_index=True)

        # Si faltan muestras, completar desde el grupo completo
        if len(sampled_group) < n_objetivo:
            faltan = n_objetivo - len(sampled_group)
            restantes = subset.drop(sampled_group.index, errors="ignore")

            extra = sample_con_limite_por_imagen(
                restantes,
                faltan,
                col_image=COL_IMAGE,
                max_per_image=MAX_PER_IMAGE,
                random_state=RANDOM_STATE
            )

            sampled_group = pd.concat([sampled_group, extra], ignore_index=True)

        sampled_group = sampled_group.head(n_objetivo)
        muestras.append(sampled_group)

        print(f"{size_group}: seleccionadas {len(sampled_group)} / {n_objetivo}")

    df_canarias_sample = pd.concat(muestras, ignore_index=True)

    # Si por límites faltan canarias, completar hasta 300
    if len(df_canarias_sample) < N_CANARIAS:
        faltan = N_CANARIAS - len(df_canarias_sample)

        restantes = df_canarias.drop(df_canarias_sample.index, errors="ignore")

        extra = sample_con_limite_por_imagen(
            restantes,
            faltan,
            col_image=COL_IMAGE,
            max_per_image=MAX_PER_IMAGE,
            random_state=RANDOM_STATE
        )

        df_canarias_sample = pd.concat([df_canarias_sample, extra], ignore_index=True)

    df_canarias_sample = df_canarias_sample.head(N_CANARIAS)

    # Añadir columna de origen de selección
    df_canarias_sample["selection_type"] = "sampled_canaria"
    df_no_canarias["bbox_size_group"] = "no_aplica"
    df_no_canarias["selection_type"] = "all_no_canaria"

    # Dataset final seleccionado
    df_selected = pd.concat([df_canarias_sample, df_no_canarias], ignore_index=True)

    # Barajar filas
    df_selected = df_selected.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    df_selected.to_csv(OUTPUT_CSV, index=False)

    print("\nDataset seleccionado guardado en:")
    print(OUTPUT_CSV)

    print("\nResumen final:")
    print(df_selected["final_class"].value_counts())

    print("\nDistribución canarias por tamaño:")
    print(df_canarias_sample["bbox_size_group"].value_counts())

    print("\nDistribución canarias por tipo de ambiente:")
    print(df_canarias_sample[COL_TIP_AMB].value_counts())


if __name__ == "__main__":
    main()