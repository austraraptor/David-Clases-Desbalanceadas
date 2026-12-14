
# ============================================================
# PROYECTO: CLASES DESBALANCEADAS
# Autor: David Leon Callohuanca Condori
# Archivo: 02_visualizacion_desbalance.py
# Objetivo: Visualizar el desbalance de clases
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# 1. Definir rutas
PROYECTO = Path(__file__).resolve().parent.parent
RUTA_DATOS = PROYECTO / "data" / "bank-full.csv"
RUTA_RESULTADOS = PROYECTO / "resultados"

RUTA_RESULTADOS.mkdir(exist_ok=True)

# 2. Cargar los datos
datos = pd.read_csv(RUTA_DATOS, sep=";")

# 3. Calcular frecuencias y porcentajes
conteo = datos["y"].value_counts().reindex(["no", "yes"])
porcentaje = datos["y"].value_counts(
    normalize=True
).reindex(["no", "yes"]) * 100

# 4. Crear gráfico
fig, ax = plt.subplots(figsize=(9, 6))

barras = ax.bar(
    ["No acepta (no)", "Acepta (yes)"],
    conteo.values
)

ax.set_title(
    "Distribución de clases - Bank Marketing",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Clase de suscripción")
ax.set_ylabel("Número de clientes")

# 5. Añadir cantidades y porcentajes
for barra, cantidad, pct in zip(
    barras, conteo.values, porcentaje.values
):
    ax.text(
        barra.get_x() + barra.get_width() / 2,
        barra.get_height(),
        f"{cantidad:,}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=11
    )

ax.set_ylim(0, conteo.max() * 1.18)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

# 6. Guardar gráfico
ruta_grafico = (
    RUTA_RESULTADOS / "G01_distribucion_clases.png"
)

plt.savefig(
    ruta_grafico,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\n" + "=" * 50)
print("VISUALIZACION COMPLETADA")
print("=" * 50)
print("Gráfico guardado en:", ruta_grafico)
