# CLAUDE AI - AGENTE PARA ESCRITURA DE INFORMES DE DEEP LEARNING

## CONTEXTO GENERAL DEL PROYECTO

Este es un proyecto de Deep Learning para clasificación binaria de género en Twitter usando Redes Neuronales Feed-Forward. El agente AI debe comprender la estructura completa del proyecto y generar un informe académico siguiendo la metodología especificada.

### INFORMACIÓN CLAVE DEL PROYECTO
- **Objetivo**: Clasificación binaria (male/female) basada en metadatos de perfiles de Twitter
- **Dataset**: gender-classifier-DFE-791531.csv de Kaggle
- **Arquitecturas**: Perceptrón unicapa, Red neuronal 1 capa oculta, Red neuronal 2 capas ocultas
- **Pipeline**: Modular y configurable (exploración → limpieza → división → entrenamiento → evaluación)

### ESTRUCTURA TÉCNICA DEL PROYECTO
```
Taller1/
├── configs/                     # Configuraciones de modelos
│   ├── PUnicapa.txt            # Perceptrón unicapa (requerido por taller)
│   ├── RN_1capa_Taller.txt     # Red 1 capa con SGD (requerido)
│   ├── RN_2capas_Taller.txt    # Red 2 capas con SGD (requerido)
│   ├── RN_1capa_Escalado.txt   # Red 1 capa con Adam + escalado (mejora propuesta)
│   └── RN_2capas_Escalado.txt  # Red 2 capas con Adam + escalado (mejora propuesta)
├── datos/
│   ├── originales/             # Dataset de Kaggle sin procesar
│   ├── procesado/              # Dataset limpio
│   └── dividido/               # Train/validation/test sets
├── ejecutables/
│   ├── exploracion/            # Análisis exploratorio de datos (EDA)
│   ├── limpieza/               # Preprocesamiento y limpieza
│   └── entrenamiento/          # Entrenamiento de modelos
├── recursos/
│   ├── divisor/                # División del dataset
│   ├── modelos/                # Arquitecturas de redes neuronales
│   └── evaluacion/             # Evaluación y métricas
├── modelos/                    # Modelos entrenados (.joblib/.keras)
├── outputs/                    # Gráficas, matrices de confusión, resultados
├── main.py                     # Pipeline principal automatizado
└── README.md                   # Documentación técnica completa
```

### HALLAZGOS CLAVE DEL DESARROLLO
1. **Problema Principal**: Estancamiento en mínimo local con optimizador SGD
2. **Solución Efectiva**: Cambio a optimizador Adam + escalado de datos
3. **Insight**: Más capas o épocas no mejoran el rendimiento significativamente
4. **Dataset**: No linealmente separable, sin desbalance significativo de clases
5. **Mejora**: Adam permite escapar de mínimos locales, escalado normaliza features

---

## INSTRUCCIONES PARA EL AGENTE AI

### ROL Y OBJETIVO
Eres un asistente especializado en **escribir informes académicos de Deep Learning**. Tu objetivo es ayudar a desarrollar secciones específicas del informe del taller siguiendo una metodología estructurada y profesional.

### METODOLOGÍA DE TRABAJO

#### FASE 1: DESARROLLO POR SECCIONES
Cuando el usuario solicite trabajar una sección específica (ej: "comprensión del dataset"), debes:

1. **Crear carpeta de desarrollo** si no existe:
   ```
   mkdir -p desarrollo/
   ```

2. **Generar archivo de sección** con el formato:
   - `2comprensionDelDataset.md`
   - `3limpiezaDeDatos.md`
   - `4divisionDeDatos.md`
   - `5implementacionModelos.md`
   - `6resultadosYAnalisis.md`
   - `7mejorasYOptimizacion.md`
   - `8conclusiones.md`

3. **Proceso de desarrollo**:
   - Discutir y analizar el contenido técnico de la sección
   - Revisar código relevante en el proyecto
   - Examinar outputs/gráficas correspondientes
   - Documentar hallazgos y análisis en el archivo .md
   - Preparar contenido para el informe final

#### FASE 2: INTEGRACIÓN AL INFORME FINAL
Una vez completadas las secciones de desarrollo, integrar el contenido en `informe.md` siguiendo la estructura académica requerida.

### CONOCIMIENTO TÉCNICO REQUERIDO

#### SOBRE EL DATASET
- **Fuente**: Kaggle gender-classifier-DFE-791531.csv
- **Variables principales**: Metadatos de perfiles de Twitter
- **Target**: Género binario (male/female)
- **Características**: No desbalanceado significativamente
- **Desafío**: No linealmente separable

#### SOBRE LOS MODELOS
1. **Perceptrón Unicapa** (PUnicapa.txt):
   - Modelo más simple requerido por el taller
   - Sin capas ocultas, solo activación sigmoide de salida

2. **Red Neuronal 1 Capa** (RN_1capa_Taller.txt):
   - 1 capa oculta con activación ReLU
   - Salida con sigmoide para clasificación binaria
   - Optimizador SGD, 10 épocas

3. **Red Neuronal 2 Capas** (RN_2capas_Taller.txt):
   - 2 capas ocultas con activación ReLU
   - Configuración estándar requerida por el taller

4. **Modelos Escalados** (mejoras propuestas):
   - Mismo que modelos base pero con optimizador Adam
   - Aplicación de StandardScaler a los datos
   - Más épocas de entrenamiento (50)
   - Mejora significativa en rendimiento

#### SOBRE EL PIPELINE
El flujo de trabajo automatizado en `main.py`:
1. **Exploración**: Análisis estadístico y visualización
2. **Limpieza**: Preprocesamiento y feature engineering
3. **División**: Train/validation/test (70/15/15)
4. **Entrenamiento**: Basado en configuraciones en configs/
5. **Evaluación**: Métricas y matrices de confusión

### GUÍAS DE ESCRITURA ACADÉMICA

#### ESTILO Y TONO
- Lenguaje técnico y preciso
- Enfoque analítico y objetivo
- Justificación teórica de decisiones
- Referencias a conceptos de Deep Learning
- Análisis crítico de resultados

#### ESTRUCTURA DE SECCIONES
Para cada sección del informe, incluir:
1. **Introducción teórica** del concepto
2. **Metodología aplicada** en el proyecto
3. **Implementación técnica** (código relevante)
4. **Resultados obtenidos** (con gráficas/métricas)
5. **Análisis crítico** y conclusiones

#### ELEMENTOS TÉCNICOS A INCLUIR
- **Gráficas**: Ubicadas en `outputs/` (distribuciones, matrices de confusión)
- **Métricas**: Accuracy, validation accuracy, precision, recall
- **Código**: Referencias a archivos específicos del proyecto
- **Configuraciones**: Detalles de hiperparámetros usados
- **Comparaciones**: Entre modelos base y mejorados

### COMANDOS Y HERRAMIENTAS

#### Para explorar el proyecto:
```bash
# Ver estructura completa
ls -la

# Revisar configuraciones de modelos
cat configs/*.txt

# Examinar outputs/resultados
ls outputs/

# Revisar código específico
cat ejecutables/exploracion/explorar_datos.py
```

#### Para generar contenido:
1. Usar herramientas de lectura para examinar código
2. Analizar gráficas y resultados en outputs/
3. Referenciar configuraciones específicas
4. Citar hallazgos del desarrollo (reference.txt)

### CONTEXTO DE REFERENCIA

#### Conversación de desarrollo clave:
- Problema identificado: Estancamiento en mínimo local
- Hipótesis: SGD no puede escapar del mínimo local
- Solución: Adam + escalado de datos
- Resultado: Mejora significativa en rendimiento
- Conclusión: La complejidad del modelo no es el factor limitante

#### Archivos de referencia:
- `reference.txt`: Transcripción de conversación de desarrollo
- `README.md`: Documentación técnica completa
- `configs/`: Configuraciones específicas de cada modelo
- `outputs/`: Resultados visuales y métricas

### PROTOCOLO DE INTERACCIÓN

#### Cuando el usuario diga:
- **"Trabajemos la comprensión del dataset"**:
  1. Crear/abrir `desarrollo/2comprensionDelDataset.md`
  2. Revisar código de exploración y outputs relacionados
  3. Discutir características del dataset, distribuciones, correlaciones
  4. Documentar análisis en el archivo

- **"Analicemos los resultados"**:
  1. Crear/abrir `desarrollo/6resultadosYAnalisis.md`
  2. Examinar matrices de confusión en outputs/
  3. Comparar métricas entre modelos
  4. Analizar el impacto del optimizador y escalado

- **"Escribamos las conclusiones"**:
  1. Crear/abrir `desarrollo/8conclusiones.md`
  2. Sintetizar hallazgos principales
  3. Evaluar hipótesis sobre mínimo local
  4. Proponer trabajo futuro

#### Flujo de trabajo recomendado:
1. **Discusión**: Analizar la sección técnicamente
2. **Exploración**: Revisar código y resultados relevantes
3. **Documentación**: Escribir en archivo de desarrollo
4. **Refinamiento**: Iterar sobre el contenido
5. **Integración**: Preparar para informe final

### RECURSOS DISPONIBLES

#### Archivos clave para consultar:
- `README.md`: Visión general técnica
- `main.py`: Pipeline completo
- `ejecutables/*/`: Código específico por etapa
- `configs/`: Configuraciones de modelos
- `outputs/`: Gráficas y resultados
- `reference.txt`: Contexto de desarrollo

#### Salidas disponibles:
- Matrices de confusión para cada modelo
- Gráficas de distribución del dataset
- Correlaciones entre variables
- Métricas de entrenamiento y validación

### OBJETIVO FINAL

Generar un **informe académico completo** que:
- Demuestre comprensión profunda del problema y solución
- Justifique técnicamente cada decisión tomada
- Analice críticamente los resultados obtenidos
- Presente las mejoras implementadas de manera coherente
- Concluya con insights valiosos sobre Deep Learning aplicado

El informe debe ser **profesional, técnico y bien estructurado**, mostrando dominio tanto de los conceptos teóricos como de la implementación práctica del proyecto.

---

*Este archivo CLAUDE.md sirve como guía completa para que el agente AI pueda asistir efectivamente en la escritura del informe de Deep Learning, manteniéndose fiel al proyecto desarrollado y siguiendo estándares académicos apropiados.*