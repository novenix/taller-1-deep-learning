import pandas as pd
import os
import joblib
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt


def preparar_datos_test(test_path):
    test_df = pd.read_csv(test_path)

    # Filtrar registros no deseados
    test_df = test_df[(test_df['gender_brand'] == 0) & (test_df['gender_unknown'] == 0)]

    # Etiquetas
    y_test = test_df['gender_female']

    # Variables predictoras
    columnas_genero = ['gender_female', 'gender_male', 'gender_brand', 'gender_unknown']
    X_test = test_df.drop(columns=columnas_genero)

    return X_test, y_test


def visualizar_matriz_confusion(cm, model_name, output_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='g', cmap='Blues',
        xticklabels=['Male', 'Female'],
        yticklabels=['Male', 'Female']
    )
    plt.xlabel('Predicción')
    plt.ylabel('Valor Real')
    plt.title(f'Matriz de Confusión - {model_name}')

    os.makedirs(output_path, exist_ok=True)
    plot_path = os.path.join(output_path, f"matriz_confusion_{model_name}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"→ Matriz de confusión guardada en: {plot_path}")


def analizar_resultados(modelos_dir, test_data_path, output_plots_path):
    print("--- Preparando datos de prueba ---")
    X_test_no_scaled, y_test = preparar_datos_test(test_data_path)

    # Intentar cargar el escalador
    scaler_path = os.path.join(modelos_dir, 'scaler.joblib')
    try:
        scaler = joblib.load(scaler_path)
        X_test_scaled = scaler.transform(X_test_no_scaled)
        print("✓ Escalador cargado. Modelos con escalado serán evaluados correctamente.")
    except FileNotFoundError:
        scaler = None
        X_test_scaled = None
        print("Advertencia: No se encontró 'scaler.joblib'. Modelos que requieran escalado no podrán evaluarse.")

    # Iterar sobre cada modelo en el directorio
    for model_filename in os.listdir(modelos_dir):
        if model_filename == 'scaler.joblib':
            continue

        model_path = os.path.join(modelos_dir, model_filename)
        model_name = os.path.splitext(model_filename)[0]

        # Seleccionar tipo de datos de prueba según el modelo
        if "Escalado" in model_name:
            if X_test_scaled is None:
                print(f"⏭ Saltando '{model_name}' (requiere datos escalados).")
                continue
            X_test_a_usar = X_test_scaled
        else:
            X_test_a_usar = X_test_no_scaled

        print(f"\n--- Evaluando Modelo: {model_name} ---")
        print(f"Datos utilizados: {'Escalados' if 'Escalado' in model_name else 'No escalados'}")

        try:
            # Cargar y predecir según el tipo de modelo
            if model_filename.endswith(".joblib"):
                model = joblib.load(model_path)
                y_pred = model.predict(X_test_a_usar)

            elif model_filename.endswith(".keras"):
                model = tf.keras.models.load_model(model_path)
                predictions_prob = model.predict(X_test_a_usar)
                y_pred = (predictions_prob > 0.5).astype(int).flatten()
            else:
                print(f"Formato de modelo desconocido: {model_filename}")
                continue

            # Reporte de métricas
            print("\nInforme de Clasificación:")
            report = classification_report(y_test, y_pred, target_names=['Male', 'Female'])
            print(report)

            # Matriz de confusión
            cm = confusion_matrix(y_test, y_pred)
            visualizar_matriz_confusion(cm, model_name, output_plots_path)

        except Exception as e:
            print(f"Error al evaluar el modelo '{model_name}': {e}")
