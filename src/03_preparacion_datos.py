
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Rutas
PROYECTO = Path(__file__).resolve().parent.parent
RUTA_DATOS = PROYECTO / "data" / "bank-full.csv"

# Cargar datos
datos = pd.read_csv(RUTA_DATOS, sep=";")

# Eliminar duration para evitar fuga de información
datos = datos.drop(columns=["duration"])

# Separar predictores y variable objetivo
X = datos.drop(columns=["y"])
y = datos["y"]

# Dividir datos: 80 % entrenamiento y 20 % prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Mostrar resultados
print("=" * 55)
print("PREPARACION DE DATOS COMPLETADA")
print("=" * 55)

print("\nDimensiones:")
print("X entrenamiento:", X_train.shape)
print("X prueba:", X_test.shape)

print("\nDistribucion de clases en entrenamiento:")
print(y_train.value_counts())
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\nDistribucion de clases en prueba:")
print(y_test.value_counts())
print((y_test.value_counts(normalize=True) * 100).round(2))
