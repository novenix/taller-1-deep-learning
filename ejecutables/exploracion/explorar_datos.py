import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def explorar_datos(file_path, output_path):
    try:
        data = pd.read_csv(file_path, encoding='latin1')
        print("Datos cargados correctamente.")

        # Mostrar las columnas disponibles para inspección
        print("\nColumnas disponibles en el dataset:")
        print(data.columns)

    except FileNotFoundError:
        print(f"Error: No se encontró el archivo en {file_path}.")
        return
    except Exception as e:
        print(f"Error al leer el archivo: {e}")
        return

    print("\nPrimeras filas del dataset:")
    print(data.head())

    print("\nInformación general del dataset:")
    print(data.info())

    print("\nEstadísticas descriptivas:")
    print(data.describe())

    print("\nDistribución de la variable 'gender':")
    print(data['gender'].value_counts(dropna=False))

    # --- Visualizaciones ---
    # Distribución de la variable 'gender'
    plt.figure(figsize=(8, 6))
    sns.countplot(x='gender', data=data)
    plt.title('Distribución de la variable gender')
    plt.xlabel('Género')
    plt.ylabel('Cantidad')
    plt.savefig(os.path.join(output_path, 'gender_distribution.png'))
    plt.close()

    # Distribución de la confianza en el género
    plt.figure(figsize=(8, 6))
    sns.histplot(data['gender:confidence'], bins=20, kde=True)
    plt.title('Distribución de la confianza en el género')
    plt.xlabel('Confianza')
    plt.ylabel('Frecuencia')
    plt.savefig(os.path.join(output_path, 'gender_confidence_distribution.png'))
    plt.close()

    # Relación entre género y nivel de confianza
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='gender', y='gender:confidence', data=data)
    plt.title('Relación entre género y confianza')
    plt.xlabel('Género')
    plt.ylabel('Confianza')
    plt.savefig(os.path.join(output_path, 'gender_vs_confidence.png'))
    plt.close()

    # Matriz de correlación para las columnas numéricas
    numeric_data = data.select_dtypes(include=['number'])
    correlation_matrix = numeric_data.corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
    plt.title('Matriz de Correlación')
    plt.savefig(os.path.join(output_path, 'correlation_matrix.png'))
    plt.close()

    # Distribución de la longitud de los textos
    data['tweet_length'] = data['text'].str.len()
    plt.figure(figsize=(8, 6))
    sns.histplot(data['tweet_length'], bins=30, kde=True)
    plt.title('Distribución de la longitud del texto del tweet')
    plt.xlabel('Longitud del tweet')
    plt.ylabel('Frecuencia')
    plt.savefig(os.path.join(output_path, 'tweet_length_distribution.png'))
    plt.close()

    # Distribución del número de trusted judgments
    plt.figure(figsize=(8, 6))
    sns.countplot(x='_trusted_judgments', data=data)
    plt.title('Distribución del número de Trusted Judgments')
    plt.xlabel('Número de Trusted Judgments')
    plt.ylabel('Cantidad')
    plt.savefig(os.path.join(output_path, 'trusted_judgments_distribution.png'))
    plt.close()

    print("Análisis exploratorio completado. Las gráficas están en la carpeta de salida.")

if __name__ == "__main__":
    pass
