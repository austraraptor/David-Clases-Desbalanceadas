
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# =====================================================
# 1. RUTAS
# =====================================================

PROYECTO = Path(__file__).resolve().parent.parent
RUTA_RESULTADOS = PROYECTO / "resultados"
RUTA_CSV = RUTA_RESULTADOS / "G02_validacion_cruzada.csv"

RUTA_RESULTADOS.mkdir(exist_ok=True)

# =====================================================
# 2. CARGAR RESULTADOS
# =====================================================

datos = pd.read_csv(RUTA_CSV)

metricas = {
    "precision_media": "Precision",
    "recall_media": "Recall",
    "f1_media": "F1-score",
    "balanced_accuracy_media": "Balanced Accuracy",
    "pr_auc_media": "PR-AUC",
}

print("=" * 60)
print("COMPARACION DE MODELOS")
print("=" * 60)

print(datos[["Modelo", *metricas.keys()]].round(4).to_string(index=False))

# =====================================================
# 3. GRAFICO GENERAL DE METRICAS
# =====================================================

ax = datos.set_index("Modelo")[list(metricas)].rename(
    columns=metricas
).plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8,
)

ax.set_title("Comparacion de modelos - Validacion cruzada")
ax.set_xlabel("Modelos")
ax.set_ylabel("Valor de la metrica")
ax.set_ylim(0, 1)
ax.legend(title="Metricas", bbox_to_anchor=(1.02, 1), loc="upper left")
ax.tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(
    RUTA_RESULTADOS / "G03_comparacion_metricas.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close()

# =====================================================
# 4. GRAFICO F1-SCORE
# =====================================================

plt.figure(figsize=(10, 6))

plt.bar(
    datos["Modelo"],
    datos["f1_media"],
)

plt.title("Comparacion del F1-score")
plt.xlabel("Modelos")
plt.ylabel("F1-score")
plt.ylim(0, 0.5)
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig(
    RUTA_RESULTADOS / "G04_comparacion_f1.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close()

# =====================================================
# 5. GRAFICO BALANCED ACCURACY
# =====================================================

plt.figure(figsize=(10, 6))

plt.bar(
    datos["Modelo"],
    datos["balanced_accuracy_media"],
)

plt.title("Comparacion de Balanced Accuracy")
plt.xlabel("Modelos")
plt.ylabel("Balanced Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=20)

plt.tight_layout()
plt.savefig(
    RUTA_RESULTADOS / "G05_comparacion_balanced_accuracy.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
plt.close()

# =====================================================
# 6. FINALIZACION
# =====================================================

print("\nGRAFICOS GENERADOS CORRECTAMENTE")

for archivo in [
    "G03_comparacion_metricas.png",
    "G04_comparacion_f1.png",
    "G05_comparacion_balanced_accuracy.png",
]:
    print(RUTA_RESULTADOS / archivo)

print("\nCOMPARACION COMPLETADA")
