from sklearn.linear_model import Perceptron
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

def crear_perceptron():
    """Define y devuelve un modelo Perceptrón de Scikit-learn sin entrenar."""
    model = Perceptron(tol=1e-3, random_state=74, max_iter=1000)
    return model

def crear_red_neuronal_dinamica(num_entradas, config_capas, activacion_salida):
    # Construcción dinámica de la red neuronal
    model = Sequential()
    model.add(Input(shape=(num_entradas,))) # Capa de entrada
    for capa_config in config_capas:
        model.add(Dense(units=capa_config['neuronas'], activation=capa_config['activacion']))
    model.add(Dense(1, activation=activacion_salida)) # Capa de salida
    print(f"--- Arquitectura Creada: {len(config_capas)} capas ocultas ---")
    model.summary() # Imprime un resumen de la arquitectura creada
    
    return model