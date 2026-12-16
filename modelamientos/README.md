# Modelamientos - Fake News

Esta carpeta reúne los cuadernillos que documentan el flujo de trabajo del proyecto. Los módulos ejecutables principales permanecen en `src/`; los notebooks llaman a esos módulos para evitar mantener dos versiones distintas de la lógica.

## Orden recomendado
1. `01_Analisis_Exploratorio.ipynb`
2. `02_Preprocesamiento.ipynb`
3. `03_Division_Datos.ipynb`
4. `04_Tokenizacion.ipynb`
5. `05_Arquitectura_LSTM.ipynb`
6. `06_Entrenamiento_LSTM.ipynb`
7. `07_Evaluacion_Modelo.ipynb`
8. `08_Predicciones_y_Resultados.ipynb`

Abre Jupyter desde la carpeta raíz `EDA-Fake-news` y activa el entorno virtual antes de ejecutar. Los notebooks requieren los archivos y módulos existentes del proyecto. No contienen copias del dataset ni del modelo entrenado.
