# Clasificador de noticias falsas

Proyecto para preparar datos de noticias y desarrollar un modelo que clasifique noticias como falsas (0) o verdaderas (1), usando el conjunto de datos Fake and Real News.

## Estructura

- `app/`: interfaz de usuario.
- `src/`: lógica de preprocesamiento, entrenamiento, predicción y evaluación.
- `data/original/`: CSV originales (`fake.csv` y `True.csv`).
- `data/procesado/`: datos limpios y preparados.
- `data/entrenamiento/`: datos destinados al entrenamiento.
- `data/test/`: datos destinados a prueba.
- `models/`: modelos entrenados.
- `reports/graficas/`: gráficas generadas.
- `reports/metricas/`: métricas y reportes de evaluación.
- `notebooks/referencia/`: cuadernillos originales usados como referencia.
- `main.py`: punto de entrada del proyecto.

## Preparación

1. Copia `fake.csv` y `True.csv` en `data/original/`.
2. Crea un entorno virtual: `python -m venv .venv`.
3. Actívalo en PowerShell: `.\.venv\Scripts\Activate.ps1`.
4. Instala dependencias: `pip install -r requirements.txt`.
5. Ejecuta `python main.py`.

> Los archivos CSV no se incluyen en este paquete. Son los datos originales del usuario y deben copiarse en `data/original/`. No se recomienda subirlos directamente a GitHub por su tamaño; se pueden mantener localmente o gestionar con Git LFS.

## Estado

Estructura inicial creada. La implementación de los módulos de procesamiento, entrenamiento, predicción, evaluación e interfaz se desarrollará en los siguientes pasos.
