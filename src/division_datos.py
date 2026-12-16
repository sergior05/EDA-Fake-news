
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Rutas del proyecto
RUTA_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_DATOS = (
    RUTA_PROYECTO
    / "data"
    / "procesado"
    / "noticias_limpias.csv"
)

RUTA_ENTRENAMIENTO = RUTA_PROYECTO / "data" / "entrenamiento"
RUTA_TEST = RUTA_PROYECTO / "data" / "test"


def dividir_datos():
    # Cargar los datos limpios
    datos = pd.read_csv(RUTA_DATOS)

    print("Total de noticias:", len(datos))

    # Seleccionar el texto y la etiqueta
    X = datos["texto_limpio"]
    y = datos["etiqueta"]

    # Dividir 80% para entrenamiento y 20% para pruebas
    X_entrenamiento, X_test, y_entrenamiento, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Crear los DataFrames
    entrenamiento = pd.DataFrame({
        "texto_limpio": X_entrenamiento,
        "etiqueta": y_entrenamiento
    })

    prueba = pd.DataFrame({
        "texto_limpio": X_test,
        "etiqueta": y_test
    })

    # Crear las carpetas si no existen
    RUTA_ENTRENAMIENTO.mkdir(parents=True, exist_ok=True)
    RUTA_TEST.mkdir(parents=True, exist_ok=True)

    # Guardar los archivos
    entrenamiento.to_csv(
        RUTA_ENTRENAMIENTO / "datos_entrenamiento.csv",
        index=False,
        encoding="utf-8"
    )

    prueba.to_csv(
        RUTA_TEST / "datos_test.csv",
        index=False,
        encoding="utf-8"
    )

    print("\n===== DIVISIÓN FINALIZADA =====")
    print("Datos de entrenamiento:", len(entrenamiento))
    print("Datos de prueba:", len(prueba))

    print("\nDistribución de entrenamiento:")
    print(entrenamiento["etiqueta"].value_counts().sort_index())

    print("\nDistribución de prueba:")
    print(prueba["etiqueta"].value_counts().sort_index())

    print("\nArchivos guardados correctamente.")


if __name__ == "__main__":
    dividir_datos()
