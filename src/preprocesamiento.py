
import pandas as pd
import re
from pathlib import Path


# Rutas del proyecto
RUTA_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_FALSAS = RUTA_PROYECTO / "data" / "raw" / "fake.csv"
RUTA_VERDADERAS = RUTA_PROYECTO / "data" / "raw" / "True.csv"

RUTA_PROCESADOS = RUTA_PROYECTO / "data" / "procesado"


def cargar_datos():
    """Carga y une las noticias falsas y verdaderas."""

    datos_fake = pd.read_csv(RUTA_FALSAS)
    datos_true = pd.read_csv(RUTA_VERDADERAS)

    # Corregir el nombre incorrecto de la columna
    datos_true = datos_true.rename(
        columns={"ls -lh 1_Data/Raw/title": "title"}
    )

    # Asignar etiquetas
    datos_fake["etiqueta"] = 0
    datos_true["etiqueta"] = 1

    # Unir los dos archivos
    datos = pd.concat(
        [datos_fake, datos_true],
        ignore_index=True
    )

    print("Archivos cargados correctamente.")
    print("Noticias falsas:", len(datos_fake))
    print("Noticias verdaderas:", len(datos_true))
    print("Total de noticias:", len(datos))

    return datos


def limpiar_texto(texto):
    """Limpia el contenido textual de cada noticia."""

    if pd.isna(texto):
        return ""

    texto = str(texto).lower()

    # Eliminar direcciones web
    texto = re.sub(r"http\S+|www\S+", " ", texto)

    # Eliminar etiquetas HTML
    texto = re.sub(r"<.*?>", " ", texto)

    # Conservar letras, números y espacios
    texto = re.sub(r"[^a-záéíóúüñ0-9\s]", " ", texto)

    # Eliminar espacios repetidos
    texto = re.sub(r"\s+", " ", texto)

    return texto.strip()


def preparar_textos(datos):
    """Combina el título y el contenido y limpia el texto."""

    datos = datos.copy()

    if "title" not in datos.columns or "text" not in datos.columns:
        raise ValueError(
            "Los archivos deben contener las columnas 'title' y 'text'."
        )

    datos["title"] = datos["title"].fillna("")
    datos["text"] = datos["text"].fillna("")

    # Combinar título y contenido
    datos["texto_completo"] = (
        datos["title"].astype(str) + " " +
        datos["text"].astype(str)
    )

    # Aplicar limpieza
    datos["texto_limpio"] = datos["texto_completo"].apply(
        limpiar_texto
    )

    # Eliminar noticias sin contenido
    datos = datos[datos["texto_limpio"] != ""].copy()

    return datos


def eliminar_duplicados(datos):
    """Elimina noticias con contenido repetido."""

    cantidad_anterior = len(datos)

    datos = datos.drop_duplicates(
        subset=["texto_limpio"]
    ).copy()

    eliminados = cantidad_anterior - len(datos)

    print("Duplicados eliminados:", eliminados)
    print("Registros restantes:", len(datos))

    return datos


def guardar_datos(datos):
    """Guarda el conjunto de datos procesado."""

    RUTA_PROCESADOS.mkdir(parents=True, exist_ok=True)

    ruta_salida = RUTA_PROCESADOS / "noticias_limpias.csv"

    datos.to_csv(
        ruta_salida,
        index=False,
        encoding="utf-8"
    )

    print("Archivo guardado en:", ruta_salida)


def ejecutar_preprocesamiento():
    """Ejecuta todo el proceso de preparación."""

    datos = cargar_datos()

    datos = preparar_textos(datos)

    datos = eliminar_duplicados(datos)

    guardar_datos(datos)

    print("\nPreprocesamiento finalizado.")

    return datos


if __name__ == "__main__":
    ejecutar_preprocesamiento()
