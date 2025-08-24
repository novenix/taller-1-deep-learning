import pandas as pd
import os

import ejecutables.exploracion.explorar_datos as ejeex
import ejecutables.limpieza.limpiar_datos as ejelim
import recursos.divisor.dividir_dataset as recdiv
import ejecutables.entrenamiento.entrenar_modelos as ejeent
import recursos.evaluacion.evaluar_modelos as receval


# Función para limpiar la consola según el sistema operativo
def clear_console():
    os.system('cls' if os.name == 'nt' else 'clear')
clear_console()


def cargar_configs_desde_txt(config_path, num_entradas):
    """
    Lee todos los archivos .txt en el directorio indicado
    y genera un diccionario con la configuración de entrenamiento
    de cada modelo.
    """
    config_entrenamiento = {}

    try:
        txt_files = [f for f in os.listdir(config_path) if f.endswith('.txt')]
        print(f"Se encontraron {len(txt_files)} archivos de configuración en '{config_path}'")
    except FileNotFoundError:
        print(f"Error: No se encontró la carpeta de configuraciones '{config_path}'.")
        return {}

    for file_name in txt_files:
        file_path = os.path.join(config_path, file_name)
        with open(file_path, 'r') as f:
            lines = f.readlines()

            raw_config = {}
            for line in lines:
                if ':' in line:
                    key, value = line.strip().split(':', 1)
                    raw_config[key.strip()] = value.strip()

            # Estructuramos la configuración en un formato consistente
            structured_config = {
                'tipo': raw_config.get('tipo'),
                'tag': raw_config.get('tag', '')
            }

            # Configuración especial si el modelo es una red neuronal
            if raw_config.get('tipo') == 'red_neuronal':
                num_capas_ocultas = int(raw_config.get('capas_ocultas', 0))
                capas = []
                for i in range(1, num_capas_ocultas + 1):
                    neuronas_str = raw_config.get(f'neuronas_{i}', '0') \
                        .replace('<NUM_ENTRADAS>', str(num_entradas)) \
                        .replace('<NUM_ENTRADAS_HALF>', str(num_entradas // 2))
                    capas.append({
                        'neuronas': int(neuronas_str),
                        'activacion': raw_config.get(f'activacion_{i}')
                    })

                structured_config['arquitectura'] = {
                    'capas_ocultas': capas,
                    'activacion_salida': raw_config.get('activacion_salida')
                }
                structured_config['hyperparams'] = {
                    'optimizer': raw_config.get('optimizer'),
                    'epochs': int(raw_config.get('epochs')),
                    'batch_size': int(raw_config.get('batch_size'))
                }

            # El nombre del archivo (sin extensión) será la clave
            config_name = os.path.splitext(file_name)[0]
            config_entrenamiento[config_name] = structured_config

    return config_entrenamiento


# Rutas y parámetros de trabajo
file_path_original = "datos/originales/gender-classifier-DFE-791531.csv"
output_path_plots = "outputs/"
output_path_datos_procesados = "datos/procesado/"
output_path_datos_divididos = "datos/dividido/"
config_path = "configs/"
train_size, val_size, test_size = 0.7, 0.15, 0.15


# Ejecución del pipeline completo
try:
    print("--- PASO 1: Exploración de Datos ---")
    ejeex.explorar_datos(file_path_original, output_path_plots)

    print("\n--- PASO 2: Limpieza de Datos ---")
    filepath_cleaned_url = ejelim.limpiar_datos(file_path_original, output_path_datos_procesados)
    if not filepath_cleaned_url:
        raise Exception("No se pudo limpiar el dataset.")

    print("\n--- PASO 3: División del Dataset ---")
    train_filepath, val_filepath, test_filepath = recdiv.dividir_dataset(
        filepath_cleaned_url, output_path_datos_divididos, train_size, val_size, test_size
    )
    if not all([train_filepath, val_filepath, test_filepath]):
        raise Exception("No se pudo dividir el dataset.")

    print("\n--- PASO 4: Cargando configuraciones de modelos ---")
    df_train_temp = pd.read_csv(train_filepath)
    num_entradas_reales = len(df_train_temp.columns) - 4
    print(f"Número de características detectadas: {num_entradas_reales}")

    CONFIG_ENTRENAMIENTO = cargar_configs_desde_txt(config_path, num_entradas_reales)

    print("\nModelos detectados:")
    for name in CONFIG_ENTRENAMIENTO.keys():
        print(f"  - {name}")

    print("\n--- PASO 5: Entrenamiento de Modelos ---")
    ejeent.orquestar_entrenamientos(train_filepath, val_filepath, CONFIG_ENTRENAMIENTO)

    print("\n--- PASO 6: Evaluación de Modelos ---")
    receval.analizar_resultados("modelos/", test_filepath, output_path_plots)

except Exception as e:
    print("\n****** ERROR EN EL PIPELINE ******")
    print(f"Detalle: {e}")
    exit()

print("\n¡Proceso completado con éxito!")
