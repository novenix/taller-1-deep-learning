import pandas as pd
from sklearn.model_selection import train_test_split
import os

def dividir_dataset(file_path, output_path, train_size, val_size, test_size, random_state=74):
    
    # Validaciones iniciales
    if sum([train_size, val_size, test_size]) != 1.0:
        raise ValueError("La suma de train_size, val_size y test_size debe ser igual a 1.0")
    if train_size < 0 or val_size < 0 or test_size < 0:
        raise ValueError("Los valores de train_size, val_size y test_size deben ser mayores a cero.")

    # Carga del dataset
    try:
        data = pd.read_csv(file_path, encoding='latin1')
        print("Datos cargados correctamente para división.")
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en {file_path}.")
        return None
    except Exception as e:
        print(f"Error al leer el archivo: {e}")
        return None

    # División principal: train y conjunto temporal (val + test)
    train_data, temp_data = train_test_split(data, train_size=train_size, random_state=random_state)

    # División del conjunto temporal en validación y prueba
    remaining_size = 1 - train_size
    val_data, test_data = train_test_split(
        temp_data,
        test_size=test_size / remaining_size,
        random_state=random_state
    )

    # Crear carpeta de salida si no existe
    os.makedirs(output_path, exist_ok=True)

    # Función auxiliar para guardar datasets
    def guardar_datos(df, nombre_archivo, output_path):
        filepath = os.path.join(output_path, nombre_archivo)
        df.to_csv(filepath, index=False)
        print(f"Archivo guardado: {filepath}")
        return filepath

    # Guardar datasets divididos
    train_filepath = guardar_datos(train_data, "train_data.csv", output_path)
    val_filepath = guardar_datos(val_data, "val_data.csv", output_path)
    test_filepath = guardar_datos(test_data, "test_data.csv", output_path)

    # Retornar las rutas generadas
    return train_filepath, val_filepath, test_filepath


if __name__ == "__main__":
    # Ejemplo de uso directo
    file_path = "../../datos/originales/gender-classifier-DFE-791531.csv"
    output_path = "../../datos/dividido/"
    train_size, val_size, test_size = 0.7, 0.15, 0.15

    train_filepath, val_filepath, test_filepath = dividir_dataset(
        file_path, output_path, train_size, val_size, test_size
    )

    if all([train_filepath, val_filepath, test_filepath]):
        print("Los datasets fueron divididos y guardados correctamente.")
    else:
        print("Error en la división del dataset. Revisa los mensajes anteriores.")
