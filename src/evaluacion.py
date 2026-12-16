
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

RUTA_PROYECTO = Path(__file__).resolve().parent.parent

RUTA_DATOS = RUTA_PROYECTO / "data" / "procesado" / "noticias_limpias.csv"

RUTA_SECUENCIAS = RUTA_PROYECTO / "data" / "entrenamiento" / "datos_lstm.npz"

RUTA_MODELO = RUTA_PROYECTO / "models" / "lstm_fake_news.keras"

RUTA_GRAFICAS = RUTA_PROYECTO / "reports" / "graficas"

RUTA_METRICAS = RUTA_PROYECTO / "reports" / "metricas"


def revisar_datos():
    datos = pd.read_csv(RUTA_DATOS)

    print("\n===== RESUMEN DEL DATASET =====")
    print("Total de noticias:", len(datos))

    print("\n===== DISTRIBUCIÓN DE ETIQUETAS =====")
    print(datos["etiqueta"].value_counts().sort_index())

    print("\n===== PORCENTAJES =====")
    print(
        (datos["etiqueta"].value_counts(normalize=True) * 100)
        .round(2)
    )

    print("\n===== VALORES NULOS =====")
    print(datos.isnull().sum())

    print("\n===== ETIQUETAS EN CONFLICTO =====")
    conflictos = datos.groupby("texto_limpio")["etiqueta"].nunique()
    print("Textos con etiquetas diferentes:", (conflictos > 1).sum())


def inspeccionar_columnas():
    datos = pd.read_csv(RUTA_DATOS)

    print("\n===== NOMBRES DE LAS COLUMNAS =====")
    for columna in datos.columns:
        print(repr(columna))

    print("\n===== PRIMEROS 5 REGISTROS =====")
    print(datos.head().to_string())

    print("\n===== VALORES NULOS POR COLUMNA =====")
    print(datos.isnull().sum())


def evaluar_modelo():

    RUTA_GRAFICAS.mkdir(parents=True, exist_ok=True)
    RUTA_METRICAS.mkdir(parents=True, exist_ok=True)

    print("\n===== EVALUACIÓN DEL MODELO LSTM =====")

    print("Cargando datos de prueba...")

    datos = np.load(RUTA_SECUENCIAS)

    X_test = datos["X_test"]
    y_test = datos["y_test"]

    print("Noticias para evaluar:", len(X_test))

    print("\nCargando modelo entrenado...")

    modelo = tf.keras.models.load_model(RUTA_MODELO)

    print("Modelo cargado correctamente.")

    print("\nRealizando predicciones...")

    probabilidades = modelo.predict(X_test, verbose=1)

    predicciones = (probabilidades >= 0.5).astype(int).flatten()

    precision = accuracy_score(y_test, predicciones)

    print("\n===== RESULTADOS =====")
    print(f"Precisión del modelo: {precision * 100:.2f}%")

    # MATRIZ DE CONFUSIÓN
    print("\n===== MATRIZ DE CONFUSIÓN =====")

    matriz = confusion_matrix(y_test, predicciones)
    print(matriz)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Falsa", "Verdadera"],
        yticklabels=["Falsa", "Verdadera"]
    )

    plt.title("Matriz de confusión - Modelo LSTM")
    plt.xlabel("Predicción del modelo")
    plt.ylabel("Valor real")
    plt.tight_layout()

    plt.savefig(
        RUTA_GRAFICAS / "matriz_confusion_lstm.png",
        dpi=300
    )

    plt.close()

    # INFORME DE CLASIFICACIÓN
    print("\n===== INFORME DE CLASIFICACIÓN =====")

    reporte = classification_report(
        y_test,
        predicciones,
        target_names=["Falsa", "Verdadera"],
        output_dict=True,
        zero_division=0
    )

    print(
        classification_report(
            y_test,
            predicciones,
            target_names=["Falsa", "Verdadera"],
            zero_division=0
        )
    )

    # GUARDAR MÉTRICAS EN CSV
    metricas = pd.DataFrame(reporte).transpose()

    metricas.to_csv(
        RUTA_METRICAS / "metricas_evaluacion.csv"
    )

    # GRÁFICA DE MÉTRICAS
    metricas_clases = metricas.loc[
        ["Falsa", "Verdadera"],
        ["precision", "recall", "f1-score"]
    ]

    metricas_clases.plot(
        kind="bar",
        figsize=(9, 5),
        ylim=(0, 1.05)
    )

    plt.title("Métricas de clasificación - Modelo LSTM")
    plt.xlabel("Categoría de noticia")
    plt.ylabel("Resultado")
    plt.xticks(rotation=0)
    plt.legend(title="Métricas")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RUTA_GRAFICAS / "metricas_clasificacion_lstm.png",
        dpi=300
    )

    plt.close()

    print("\n===== EVALUACIÓN FINALIZADA =====")
    print("Gráficas guardadas en:", RUTA_GRAFICAS)
    print("Métricas guardadas en:", RUTA_METRICAS)


if __name__ == "__main__":
    revisar_datos()
    inspeccionar_columnas()
    evaluar_modelo()
