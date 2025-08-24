import pandas as pd
import os

def limpiar_datos(file_path, output_path):
    try:
        data = pd.read_csv(file_path, encoding='latin1')
        print("Datos cargados correctamente para limpieza.")
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en {file_path}.")
        return None
    except Exception as e:
        print(f"Error al leer el archivo: {e}")
        return None

    # --- 1. Manejo de valores nulos ---
    data['description'] = data['description'].fillna('')
    data['text'] = data['text'].fillna('')
    data['gender'] = data['gender'].fillna('unknown')

    # --- 2. Normalización básica de texto ---
    def limpiar_texto(texto):
        texto = str(texto).lower()
        texto_limpio = ''.join(c for c in texto if c.isalnum() or c.isspace())
        return texto_limpio

    data['description'] = data['description'].apply(limpiar_texto)
    data['text'] = data['text'].apply(limpiar_texto)
    print("Texto convertido a minúsculas y caracteres especiales eliminados.")

    # Eliminación de stopwords sencillas
    stopwords = ['de', 'la', 'en', 'el', 'y', 'a', 'los', 'del']
    def remover_stopwords(texto):
        palabras = texto.split()
        return ' '.join(p for p in palabras if p not in stopwords)

    data['text'] = data['text'].apply(remover_stopwords)
    data['description'] = data['description'].apply(remover_stopwords)
    print("Stopwords eliminadas.")

    # --- 3. One-hot encoding para 'gender' ---
    gender_dummies = pd.get_dummies(data['gender'], prefix='gender')
    data = pd.concat([data, gender_dummies], axis=1)

    # --- 4A. One-hot encoding para 'profile_yn' ---
    data['profile_yn'] = data['profile_yn'].fillna('unknown')
    profile_yn_dummies = pd.get_dummies(data['profile_yn'], prefix='profile_yn')
    data = pd.concat([data, profile_yn_dummies], axis=1)

    # --- 4B. One-hot encoding para '_unit_state' ---
    data['_unit_state'] = data['_unit_state'].fillna('unknown')
    unit_state_dummies = pd.get_dummies(data['_unit_state'], prefix='_unit_state')
    data = pd.concat([data, unit_state_dummies], axis=1)

    # Asegurar que todas las columnas esperadas existan
    columnas_esperadas = [
        'profile_yn_no', 'profile_yn_yes', 'profile_yn_unknown',
        '_unit_state_finalized', '_unit_state_golden', '_unit_state_new', '_unit_state_unknown'
    ]
    for columna in columnas_esperadas:
        if columna not in data.columns:
            data[columna] = 0

    # --- 5. Selección de columnas finales ---
    columnas_a_usar = [
        'fav_number', 'retweet_count', 'tweet_count',
        'gender:confidence', '_trusted_judgments',
        'gender_female', 'gender_male', 'gender_brand', 'gender_unknown',
        'profile_yn_no', 'profile_yn_yes', 'profile_yn_unknown',
        '_unit_state_finalized', '_unit_state_golden', '_unit_state_new', '_unit_state_unknown'
    ]

    for col in columnas_a_usar:
        if col not in data.columns:
            print(f"Advertencia: La columna '{col}' no existe en el DataFrame.")

    try:
        data = data[columnas_a_usar]
    except KeyError as e:
        print(f"Error al seleccionar columnas: {e}")
        return None

    print("Selección de columnas completada.")

    # --- 6. Guardar datos limpios ---
    try:
        filepath = os.path.join("datos", "procesado", 'cleaned_data.csv')
        data.to_csv(filepath, index=False)
        print(f"Datos limpios guardados en {filepath}")
    except Exception as e:
        print(f"Error al guardar los datos limpios: {e}")
        return None

    return filepath

if __name__ == "__main__":
    pass
