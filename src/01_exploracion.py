
# ============================================================
# PROYECTO: CLASES DESBALANCEADAS
# Autor: David Leon Callohuanca Condori
# Dataset: Bank Marketing - UCI
# Objetivo: Analizar el desbalance de clases
# ============================================================

import pandas as pd
from pathlib import Path

# 1. Definir las rutas del proyecto
PROYECTO = Path(__file__).resolve().parent.parent
RUTA_DATOS = PROYECTO / "data" / "bank-full.csv"

# 2. Cargar el dataset
datos = pd.read_csv(RUTA_DATOS, sep=";")

print("\n" + "=" * 55)
print("1. INFORMACION GENERAL DEL DATASET")
print("=" * 55)

print("Dimensiones:", datos.shape)
print("Número de filas:", datos.shape[0])
print("Número de columnas:", datos.shape[1])

# 3. Revisar las variables
print("\n" + "=" * 55)
print("2. VARIABLES DEL DATASET")
print("=" * 55)

print(datos.columns.tolist())

# 4. Mostrar primeras observaciones
print("\n" + "=" * 55)
print("3. PRIMERAS CINCO OBSERVACIONES")
print("=" * 55)

print(datos.head())

# 5. Revisar valores faltantes
print("\n" + "=" * 55)
print("4. VALORES FALTANTES")
print("=" * 55)

print(datos.isnull().sum())

# 6. Distribución de la variable objetivo
print("\n" + "=" * 55)
print("5. DISTRIBUCION DE LA VARIABLE OBJETIVO")
print("=" * 55)

conteo = datos["y"].value_counts()

print(conteo)

# 7. Porcentajes de las clases
print("\n" + "=" * 55)
print("6. PORCENTAJE DE CADA CLASE")
print("=" * 55)

porcentajes = datos["y"].value_counts(normalize=True) * 100

print(porcentajes.round(2))

# 8. Razón de desbalance
print("\n" + "=" * 55)
print("7. RAZON DE DESBALANCE")
print("=" * 55)

razon = conteo.max() / conteo.min()

print(f"Razón mayoritaria/minoritaria: {razon:.2f}:1")

# 9. Tipos de variables
print("\n" + "=" * 55)
print("8. TIPOS DE VARIABLES")
print("=" * 55)

print(datos.dtypes)

# 10. Verificar categorías de la variable objetivo
print("\n" + "=" * 55)
print("9. CATEGORIAS DE LA VARIABLE OBJETIVO")
print("=" * 55)

print(datos["y"].unique())

print("\nANALISIS EXPLORATORIO INICIAL COMPLETADO")
