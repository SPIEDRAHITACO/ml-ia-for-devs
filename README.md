# ML System for Classification & Regression

Un sistema completo de Machine Learning en Python con soporte para **clasificación** y **regresión**.

Incluye:
- **Múltiples modelos**: Logistic Regression, Random Forest, SVM, KNN, Ridge, SVR
- **Preprocesamiento automático**: Detección de tipos de datos, manejo de nulos, escalado y codificación one-hot
- **Evaluación completa**: Métricas, matrices de confusión, curvas ROC, gráficos de predicción
- **Reportes**: JSON, CSV y Markdown con métricas y top features
- **CLI intuitiva**: Interfaz línea de comandos con Typer

---

## Instalación

### 1. Clonar el repositorio

```bash
git clone <repo_url>
cd ml-ia-for-devs
```

### 2. Crear un entorno virtual (opcional pero recomendado)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

## Uso

### Ver ayuda

```bash
python -m src.main --help
python -m src.main run --help
```

### Ejemplo 1: Clasificación (Random Forest)

```bash
python -m src.main run \
  --data datos.csv \
  --target clase \
  --task clasificacion \
  --model random_forest \
  --n-estimators 200 \
  --max-depth 10
```

### Ejemplo 2: Regresión (Ridge)

```bash
python -m src.main run \
  --data datos.csv \
  --target precio \
  --task regresion \
  --model ridge \
  --alpha 0.5
```

### Parámetros disponibles

**Obligatorios:**
- `--data <ruta.csv>` – Archivo CSV con datos
- `--target <col>` – Nombre de la columna objetivo
- `--task <clasificacion|regresion>` – Tipo de tarea
- `--model <nombre>` – Modelo a usar

**Opcionales:**
- `--test-size <float>` – Tamaño del conjunto de prueba (default: 0.2)
- `--random-state <int>` – Semilla aleatoria (default: 42)
- `--output-dir <ruta>` – Directorio de salida (default: reports/<timestamp>/)

**Hiperparámetros:**
- `--n-estimators <int>` – Número de árboles (RandomForest, default: 100)
- `--max-depth <int>` – Profundidad máxima (RandomForest, default: None)
- `--C <float>` – Regularización (LogisticRegression, SVM, default: 1.0)
- `--alpha <float>` – Regularización (Ridge, default: 1.0)
- `--k <int>` – Número de vecinos (KNN, default: 5)
- `--kernel <str>` – Kernel (SVM, SVR, default: 'rbf')

### Listar modelos disponibles

```bash
python -m src.main list-models --task clasificacion
python -m src.main list-models --task regresion
```

---

## Salidas

Después de ejecutar el comando, se genera una carpeta en `reports/<run_id>/` con:

```
reports/20240528_143022/
├── metrics.json          # Métricas de rendimiento
├── predictions.csv       # Predicciones y valores reales
├── summary.md            # Resumen en Markdown
└── plots/
    ├── confusion_matrix.png        # (Clasificación)
    ├── roc_curve.png               # (Clasificación binaria)
    ├── y_true_vs_y_pred.png        # (Regresión)
    └── residuals_hist.png          # (Regresión)
```

### Métricas incluidas

**Clasificación:**
- Accuracy, Precision, Recall, F1-Score (weighted)
- ROC-AUC (si es binaria)
- Matriz de confusión

**Regresión:**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

---

## Estructura del Proyecto

```
ml-ia-for-devs/
├── src/
│   ├── __init__.py
│   ├── main.py           # CLI principal (Typer)
│   ├── data.py           # Carga de datos
│   ├── preprocess.py     # Preprocesamiento (ColumnTransformer)
│   ├── models.py         # Factory de modelos
│   ├── train.py          # Entrenamiento
│   ├── evaluate.py       # Métricas y análisis
│   ├── report.py         # Generación de reportes
│   └── utils.py          # Funciones auxiliares
├── reports/              # Salida de reportes (creado dinámicamente)
├── requirements.txt      # Dependencias
├── .gitignore            # Archivos ignorados
└── README.md             # Este archivo
```

---

## Preprocesamiento

El sistema detecta automáticamente:
- **Columnas numéricas**: Imputación (mediana) + Escalado (StandardScaler)
- **Columnas categóricas**: Imputación (frecuencia más común) + OneHotEncoder

Maneja:
- Valores nulos (NaN)
- Booleanos
- Objetos/strings
- Categorías
- Sin leakage (split antes de fit)

---

## Modelos disponibles

### Clasificación
- `logistic_regression` – Regresión logística
- `random_forest` – Bosque aleatorio
- `svm` – Máquinas de soporte vectorial (SVC)
- `knn` – K-Vecinos más cercanos

### Regresión
- `ridge` – Regresión Ridge
- `random_forest` – Bosque aleatorio para regresión
- `svr` – SVM para regresión
- `knn` – K-Vecinos más cercanos para regresión

---

## Características principales

- **Pipeline automático**: Preprocesamiento → Split → Entrenamiento → Evaluación
- **Interpretabilidad**: Top 10 features (importances/coeficientes)
- **Visualizaciones**: Matriz de confusión, ROC curve, scatter plots, histogramas
- **Manejo robusto**: Detección de tipos, valores faltantes, conversión de tipos
- **Rápido**: Basado en scikit-learn, escalable
- **Reportes legibles**: JSON, CSV, Markdown y gráficos PNG

---

## Ejemplo completo

1. **Crear datos de ejemplo:**

```python
import pandas as pd
import numpy as np

np.random.seed(42)
df = pd.DataFrame({
    'edad': np.random.randint(18, 70, 200),
    'ingreso': np.random.randint(20000, 150000, 200),
    'ciudad': np.random.choice(['Madrid', 'Barcelona', 'Valencia'], 200),
    'resultado': np.random.choice([0, 1], 200)
})
df.to_csv('datos.csv', index=False)
```

2. **Ejecutar el modelo:**

```bash
python -m src.main run \
  --data datos.csv \
  --target resultado \
  --task clasificacion \
  --model random_forest
```

3. **Ver los resultados:**

Los reportes estarán en `reports/TIMESTAMP/` con todos los análisis.

---

## Troubleshooting

**Error: "No module named 'src'"**
- Ejecuta desde la raíz del proyecto
- Asegúrate de que `src/__init__.py` existe

**Error: "Target column not found"**
- Verifica el nombre exacto de la columna (case-sensitive)

**Gráficos no se generan**
- Asegúrate de tener matplotlib instalado: `pip install matplotlib`

---

## Licencia

MIT

---

**Autor**: ML System v0.1.0  
**Última actualización**: 2024
