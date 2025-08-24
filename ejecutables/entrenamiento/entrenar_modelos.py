import pandas as pd
import os
import joblib
from tensorflow.keras.optimizers import Adam, SGD
from sklearn.preprocessing import StandardScaler

# Importamos funciones para construir arquitecturas personalizadas
from recursos.modelos.arquitecturas import crear_perceptron, crear_red_neuronal_dinamica


def preparar_y_escalar_datos(train_path, val_path):
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    # Filtrar solo observaciones binarias (descartando 'brand' y 'unknown')
    train_df = train_df[(train_df['gender_brand'] == 0) & (train_df['gender_unknown'] == 0)]
    val_df = val_df[(val_df['gender_brand'] == 0) & (val_df['gender_unknown'] == 0)]
    
    # Variables objetivo
    y_train = train_df['gender_female']
    y_val = val_df['gender_female']
    
    # Variables predictoras
    columnas_genero = ['gender_female', 'gender_male', 'gender_brand', 'gender_unknown']
    X_train = train_df.drop(columns=columnas_genero)
    X_val = val_df.drop(columns=columnas_genero)

    # Escalado de variables numéricas
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Guardar el escalador
    os.makedirs('modelos', exist_ok=True)
    joblib.dump(scaler, 'modelos/scaler.joblib')
    print("Escalador guardado en 'modelos/scaler.joblib'.")

    return X_train_scaled, y_train, X_val_scaled, y_val, X_train, X_val


def generar_nombre_modelo(config):
    tag = config.get("tag", "")
    nombre_base = ""

    if config['tipo'] == 'perceptron':
        nombre_base = "Perceptron_Unicapa"

    elif config['tipo'] == 'red_neuronal':
        num_capas = len(config['arquitectura']['capas_ocultas'])
        neuronas_desc = "-".join(str(c['neuronas']) for c in config['arquitectura']['capas_ocultas'])
        activ_ocultas_desc = "-".join(c['activacion'] for c in config['arquitectura']['capas_ocultas'])
        activ_salida_desc = config['arquitectura']['activacion_salida']
        optimizer = config['hyperparams']['optimizer']
        epochs = config['hyperparams']['epochs']
        nombre_base = f"RN_{num_capas}c_{neuronas_desc}n_{activ_ocultas_desc}_{activ_salida_desc}_{optimizer}_{epochs}e"
    
    return f"{nombre_base}_{tag}" if tag else nombre_base


def entrenar_modelo_configurado(X_train, y_train, X_val, y_val, config):
    model_name = generar_nombre_modelo(config)
    print(f"\n--- Entrenando modelo: {model_name} ---")
    
    if config['tipo'] == 'perceptron':
        # Perceptrón simple
        model = crear_perceptron()
        model.fit(X_train, y_train)
        
        model_path = f'modelos/{model_name}.joblib'
        joblib.dump(model, model_path)
        print(f"Modelo guardado en {model_path}")

    elif config['tipo'] == 'red_neuronal':
        # Red neuronal personalizada
        num_entradas = X_train.shape[1]
        model = crear_red_neuronal_dinamica(
            num_entradas=num_entradas,
            config_capas=config['arquitectura']['capas_ocultas'],
            activacion_salida=config['arquitectura']['activacion_salida']
        )
        
        optimizer = config['hyperparams']['optimizer']
        model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
        
        model.fit(
            X_train, y_train,
            epochs=config['hyperparams']['epochs'],
            batch_size=config['hyperparams']['batch_size'],
            validation_data=(X_val, y_val),
            verbose=2
        )
        
        model_path = f'modelos/{model_name}.keras'
        model.save(model_path)
        print(f"Modelo guardado en {model_path}")

    else:
        print(f"Tipo de modelo no reconocido: '{config['tipo']}'.")


def orquestar_entrenamientos(train_filepath, val_filepath, config_entrenamiento):
    print("--- Preparando datos ---")
    X_train_scaled, y_train, X_val_scaled, y_val, X_train_no_scaled, X_val_no_scaled = preparar_y_escalar_datos(
        train_filepath, val_filepath
    )
    
    for config in config_entrenamiento.values():
        # Selección de datos según si el modelo requiere escalado
        if "Escalado" in config.get("tag", ""):
            X_train_actual = X_train_scaled
            X_val_actual = X_val_scaled
        else:
            X_train_actual = X_train_no_scaled
            X_val_actual = X_val_no_scaled

        entrenar_modelo_configurado(X_train_actual, y_train, X_val_actual, y_val, config)
