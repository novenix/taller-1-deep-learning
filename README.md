# Taller 1 DL: Clasificación de Género en Twitter usando Redes Neuronales

## Resumen

Este taller aborda una database que presenta un desafio de clasificación binaria para predecir el género de usuarios de Twitter (`male` vs. `female`) basándose en metadatos de sus perfiles. 

El objetivo principal es construir, entrenar y evaluar diferentes arquitecturas de redes neuronales Feed-Forward (FFNN / MLP) para esta tarea.

Implementamos un pipeline de Deep Learning completamente modular y configurable, permitiendo una fácil experimentación con diferentes modelos e hiperparámetros. El proceso completo abarca desde el análisis exploratorio de datos (EDA), pasando por la limpieza y preprocesamiento de datos, hasta el entrenamiento de modelos, evaluación y la implementación de mejoras basadas en una hipótesis informada por los resultados iniciales.

El proyecto nos ayuda a demuestrar la importancia crítica del preprocesamiento de datos, específicamente el escalado de características, para el entrenamiento exitoso de redes neuronales.


## Estructura del Proyecto

El repositorio está organizado en un formato modular para garantizar la claridad, reutilización y facilidad de entendimiento.

dl/taller1/
|
├── configs/
│ ├── almacenamiento en .txt de los modelos usados
|
├── datos/
│ ├── originales/ (Dataset original de Kaggle)
│ ├── procesado/ (Dataset después de la limpieza)
│ └── dividido/ (Conjuntos de entrenamiento, validación y prueba)
|
├── ejecutables/
│ ├── exploracion/
│ │ └── explorar_datos.py
│ ├── limpieza/
│ │ └── limpiar_datos.py
│ └── entrenamiento/
│ └── entrenar_modelos.py
|
├── recursos/
│ ├── divisor/
│ │ └── dividir_dataset.py
│ ├── modelos/
│ │ └── arquitecturas.py
│ └── evaluacion/
│ └── evaluar_modelos.py
|
├── modelos/
│ ├── salidas.joblib de los modelos realizados siguiendo el taller
|
├── outputs/
│ ├── graficos de resultados
|
├── main.py # Orquestador principal del pipeline
├── requirements.txt # Dependencias del proyecto
└── README.md # Documentación del proyecto


## Modo de Uso

Para replicar los resultados y ejecutar el pipeline, siga los siguientes pasos desde una terminal.


# Instalar las dependencias requeridas:
El archivo requirements.txt contiene todas las bibliotecas necesarias para ejecutar el proyecto.

pip install -r requirements.txt


# Configuración de Experimentos, carpeta configs

El entrenamiento de modelos se controla a través de archivos de configuración de texto plano (.txt) ubicados en el directorio configs/. Cada archivo .txt define un modelo a ser entrenado.

Para añadir un nuevo experimento o modificar uno existente, por favor cree o edite un archivo en esta carpeta. 

Ejemplo de configuración para un modelo (configs/Mi_Nuevo_Modelo.txt):

    # tipo: Define el tipo de modelo a usar.
    #       Valores posibles: perceptron, red_neuronal
    tipo: red_neuronal

    # capas_ocultas: El número de capas ocultas en la red.
    capas_ocultas: 2

    # neuronas_X: Número de neuronas para la capa X (donde X es 1, 2, ...).
    #             Puede ser un número entero o los placeholders:
    #             <NUM_ENTRADAS> -> Se reemplaza por el número total de características.
    #             <NUM_ENTRADAS_HALF> -> Se reemplaza por la mitad del número de características.
    neuronas_1: <NUM_ENTRADAS_HALF>
    neuronas_2: 16

    # activacion_X: Función de activación para la capa oculta X.
    #               Valores comunes: relu, tanh, sigmoid
    activacion_1: relu
    activacion_2: relu

    # activacion_salida: Función de activación para la capa de salida.
    #                    Para clasificación binaria, 'sigmoid' es el estándar.
    activacion_salida: sigmoid

    # optimizer: Algoritmo de optimización para el entrenamiento.
    #            Valores comunes: sgd, adam, rmsprop
    optimizer: adam

    # epochs: Número de veces que el modelo verá el dataset de entrenamiento completo.
    epochs: 25

    # batch_size: Número de muestras a procesar antes de actualizar los pesos del modelo.
    #             Valores comunes son potencias de 2: 32, 64, 128
    batch_size: 32

    # tag: Una etiqueta o nota para identificar el experimento. Se añade al nombre del archivo del modelo guardado.
    #      Usar "Escalado" en el tag si el modelo debe ser entrenado con datos escalados.
    tag: Mi_Experimento_Escalado

Nota: Los placeholders <NUM_ENTRADAS> y <NUM_ENTRADAS_HALF> son reemplazados dinámicamente por el script principal.


# Configuración del Pipeline en main.py

Antes de ejecutar, puedes ajustar los parámetros principales del pipeline directamente en el archivo main.py.

Rutas de Archivos:
    file_path_original: Ruta al dataset de Kaggle.
    output_path_plots: Directorio donde se guardan las gráficas y matrices de confusión.
    output_path_datos_procesados: Directorio para el CSV limpio.
    output_path_datos_divididos: Directorio para los archivos train_data.csv, val_data.csv y test_data.csv.
    config_path: Carpeta donde el script buscará los archivos de configuración .txt de los modelos.

Proporciones de División del Dataset:
    train_size: Proporción del dataset para entrenamiento (ej. 0.7 para 70%).
    val_size: Proporción para validación (ej. 0.15 para 15%).
    test_size: Proporción para pruebas (ej. 0.15 para 15%).

Importante: La suma de estas tres variables debe ser exactamente 1.0.


# Ejecución del Pipeline Completo

El archivo main.py actúa como el orquestador central que ejecuta todos los pasos en secuencia:
Análisis Exploratorio de Datos: Genera visualizaciones sobre el dataset original.
Limpieza de Datos: Procesa el dataset original y guarda una versión limpia.
División de Datos: Particiona el dataset limpio en conjuntos de entrenamiento, validación y prueba.
Entrenamiento: Carga todas las configuraciones de la carpeta configs/ y entrena un modelo para cada una. Los modelos entrenados se guardan en la carpeta modelos/.
Evaluación: Carga los modelos entrenados, realiza predicciones sobre el conjunto de prueba y genera informes de métricas y matrices de confusión en outputs/.

# Para ejecutar el pipeline, ejecute el siguiente comando desde el directorio raíz (dl/taller1/):

python main.py

