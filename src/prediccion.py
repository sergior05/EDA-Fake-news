
import pickle
import numpy as np
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.preprocesamiento import limpiar_texto


# RUTAS DEL PROYECTO
RUTA_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_MODELO = RUTA_PROYECTO / "models" / "lstm_fake_news.keras"

RUTA_TOKENIZADOR = RUTA_PROYECTO / "models" / "tokenizador.pkl"


# CONFIGURACIÓN
LONGITUD_MAXIMA = 300


def cargar_recursos():

    print("Cargando modelo LSTM...")

    modelo = tf.keras.models.load_model(RUTA_MODELO)

    print("Cargando tokenizador...")

    with open(RUTA_TOKENIZADOR, "rb") as archivo:
        tokenizador = pickle.load(archivo)

    print("Modelo y tokenizador cargados correctamente.")

    return modelo, tokenizador


def predecir_noticia(titulo, contenido):

    modelo, tokenizador = cargar_recursos()

    # Combinar título y contenido
    texto_completo = str(titulo) + " " + str(contenido)

    # Utilizar la misma limpieza del entrenamiento
    texto_limpio = limpiar_texto(texto_completo)

    if not texto_limpio:
        print("Error: debes ingresar una noticia con texto.")
        return

    # Convertir texto en secuencia
    secuencia = tokenizador.texts_to_sequences([texto_limpio])

    # Ajustar longitud a 300 posiciones
    secuencia = pad_sequences(
    secuencia,
        maxlen=LONGITUD_MAXIMA,
        padding="post",
        truncating="post"
    )

    # Realizar predicción
    resultado = modelo.predict(secuencia, verbose=0)[0][0]

    # Interpretar resultado
    if resultado >= 0.5:

        clasificacion = "NOTICIA VERDADERA"
        confianza = resultado * 100

    else:

        clasificacion = "NOTICIA FALSA"
        confianza = (1 - resultado) * 100

    print("\n===== RESULTADO DE LA PREDICCIÓN =====")
    print("Título:", titulo)
    print("Clasificación:", clasificacion)
    print(f"Puntuación estimada: {confianza:.2f}%")

    print("\nNota: esta puntuación es una estimación del modelo.")
    print("No representa una verificación de los hechos.")

    return clasificacion, confianza


if __name__ == "__main__":

    print("====================================")
    print("       DETECTOR DE FAKE NEWS")
    print("====================================")

    titulo = input("\nEscribe el título de la noticia: ")

    contenido = input("\nEscribe el contenido de la noticia: ")

    predecir_noticia(titulo, contenido)
