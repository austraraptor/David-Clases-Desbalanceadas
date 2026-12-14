
from pathlib import Path

import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Rutas
PROYECTO = Path(__file__).resolve().parent.parent
RUTA_DATOS = PROYECTO / "data" / "bank-full.csv"

# Cargar datos
datos = pd.read_csv(RUTA_DATOS, sep=";")
datos = datos.drop(columns=["duration"])

X = datos.drop(columns=["y"])
y = datos["y"]

# División estratificada
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Aplicar submuestreo solamente al entrenamiento
undersampler = RandomUnderSampler(random_state=42)
X_train_bal, y_train_bal = undersampler.fit_resample(
    X_train, y_train
)

print("Distribución original del entrenamiento:")
print(y_train.value_counts())

print("\nDistribución después del submuestreo:")
print(y_train_bal.value_counts())

# Identificar variables
numericas = X.select_dtypes(include=["int64", "float64"]).columns
categoricas = X.select_dtypes(include=["object"]).columns

# Preprocesamiento
preprocesamiento = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numericas),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
    ]
)

# Modelo
modelo = Pipeline(steps=[
    ("preprocesamiento", preprocesamiento),
    (
        "clasificador",
        LogisticRegression(max_iter=1000, random_state=42),
    ),
])

# Entrenamiento
modelo.fit(X_train_bal, y_train_bal)

# Predicciones sobre el conjunto de prueba original
predicciones = modelo.predict(X_test)
probabilidades = modelo.predict_proba(X_test)[:, 1]

# Evaluación
print("\n" + "=" * 55)
print("RESULTADOS: RANDOM UNDER-SAMPLING")
print("=" * 55)

print("\nMatriz de confusion:")
print(confusion_matrix(y_test, predicciones, labels=["no", "yes"]))

print("\nReporte de clasificacion:")
print(classification_report(y_test, predicciones, zero_division=0))

print("Balanced Accuracy:", round(
    balanced_accuracy_score(y_test, predicciones), 4
))

print("PR-AUC (Average Precision):", round(
    average_precision_score(y_test, probabilidades, pos_label="yes"), 4
))
