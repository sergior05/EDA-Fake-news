
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

MAX_PALABRAS = 30000
RUTA_DATOS = Path("data/entrenamiento/datos_lstm.npz")
RUTA_MODELO = Path("models/lstm_fake_news.keras")

RUTA_GRAFICAS = Path("reports/graficas")
RUTA_METRICAS = Path("reports/metricas")


def entrenar_modelo():

    RUTA_GRAFICAS.mkdir(parents=True, exist_ok=True)
    RUTA_METRICAS.mkdir(parents=True, exist_ok=True)

    print("Cargando datos preparados...")

    datos = np.load(RUTA_DATOS)

    X_train = datos["X_train"]
    X_val = datos["X_val"]
    y_train = datos["y_train"]
    y_val = datos["y_val"]

    print("Datos cargados correctamente.")
    print("Entrenamiento:", X_train.shape)
    print("Validación:", X_val.shape)

    print("\nConstruyendo modelo LSTM...")

    modelo = Sequential([
        Embedding(
            input_dim=MAX_PALABRAS,
            output_dim=128,
            mask_zero=True
        ),
        LSTM(64),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])

    modelo.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    modelo.summary()

    detener = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    guardar = ModelCheckpoint(
        filepath=RUTA_MODELO,
        monitor="val_loss",
        save_best_only=True
    )

    print("\nIniciando entrenamiento...")

    historial = modelo.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=64,
        callbacks=[detener, guardar],
        verbose=1
    )

    modelo.save(RUTA_MODELO)

    # Guardar historial de entrenamiento
    resultados = pd.DataFrame(historial.history)
    resultados.to_csv(
        RUTA_METRICAS / "historial_entrenamiento.csv",
        index=False
    )

    # Gráfica de precisión
    plt.figure(figsize=(8, 5))
    plt.plot(historial.history["accuracy"], label="Entrenamiento")
    plt.plot(historial.history["val_accuracy"], label="Validación")
    plt.title("Precisión del modelo LSTM")
    plt.xlabel("Épocas")
    plt.ylabel("Precisión")
    plt.legend()
    plt.grid(True)
    plt.savefig(RUTA_GRAFICAS / "precision_lstm.png")
    plt.close()

    # Gráfica de pérdida
    plt.figure(figsize=(8, 5))
    plt.plot(historial.history["loss"], label="Entrenamiento")
    plt.plot(historial.history["val_loss"], label="Validación")
    plt.title("Pérdida del modelo LSTM")
    plt.xlabel("Épocas")
    plt.ylabel("Pérdida")
    plt.legend()
    plt.grid(True)
    plt.savefig(RUTA_GRAFICAS / "perdida_lstm.png")
    plt.close()

    print("\n===== ENTRENAMIENTO FINALIZADO =====")
    print("Modelo guardado en:", RUTA_MODELO)
    print("Historial guardado en:", RUTA_METRICAS)
    print("Gráficas guardadas en:", RUTA_GRAFICAS)

    return historial


if __name__ == "__main__":
    entrenar_modelo()
