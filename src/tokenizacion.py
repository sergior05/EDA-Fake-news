
import pandas as pd
import numpy as np
import pickle

from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Rutas del proyecto
RUTA_ENTRENAMIENTO = Path("data/entrenamiento/datos_entrenamiento.csv")
RUTA_TEST = Path("data/test/datos_test.csv")

RUTA_SALIDA = Path("data/entrenamiento/datos_lstm.npz")
RUTA_TOKENIZADOR = Path("models/tokenizador.pkl")


# Configuración
MAX_PALABRAS = 30000
LONGITUD_MAXIMA = 300


def tokenizar_datos():

    print("Cargando datos...")

    entrenamiento = pd.read_csv(RUTA_ENTRENAMIENTO)
    prueba = pd.read_csv(RUTA_TEST)

    textos = entrenamiento["texto_limpio"].astype(str)
    etiquetas = entrenamiento["etiqueta"].astype("int32")

    textos_test = prueba["texto_limpio"].astype(str)
    etiquetas_test = prueba["etiqueta"].astype("int32")

    print("Separando entrenamiento y validación...")

    textos_train, textos_val, y_train, y_val = train_test_split(
        textos,
        etiquetas,
        test_size=0.10,
        random_state=42,
        stratify=etiquetas
    )

    print("Creando tokenizador...")

    tokenizador = Tokenizer(
        num_words=MAX_PALABRAS,
        oov_token="<OOV>"
    )

    # El tokenizador aprende únicamente del entrenamiento
    tokenizador.fit_on_texts(textos_train)

    print("Palabras encontradas:", len(tokenizador.word_index))

    print("Convirtiendo textos en secuencias...")

    X_train = tokenizador.texts_to_sequences(textos_train)
    X_val = tokenizador.texts_to_sequences(textos_val)
    X_test = tokenizador.texts_to_sequences(textos_test)

    X_train = pad_sequences(
        X_train,
        maxlen=LONGITUD_MAXIMA,
        padding="post",
        truncating="post"
    )

    X_val = pad_sequences(
        X_val,
        maxlen=LONGITUD_MAXIMA,
        padding="post",
        truncating="post"
    )

    X_test = pad_sequences(
        X_test,
        maxlen=LONGITUD_MAXIMA,
        padding="post",
        truncating="post"
    )

    print("Guardando tokenizador...")

    with open(RUTA_TOKENIZADOR, "wb") as archivo:
        pickle.dump(tokenizador, archivo)

    print("Guardando secuencias...")

    np.savez_compressed(
        RUTA_SALIDA,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train.to_numpy(),
        y_val=y_val.to_numpy(),
        y_test=etiquetas_test.to_numpy()
    )

    print("\n===== TOKENIZACIÓN FINALIZADA =====")
    print("Entrenamiento:", X_train.shape)
    print("Validación:", X_val.shape)
    print("Prueba:", X_test.shape)
    print("Tokenizador guardado en:", RUTA_TOKENIZADOR)
    print("Datos guardados en:", RUTA_SALIDA)


if __name__ == "__main__":
    tokenizar_datos()
