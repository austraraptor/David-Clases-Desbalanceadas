
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =====================================================
# 1. CARGAR Y PREPARAR LOS DATOS
# =====================================================

PROYECTO = Path(__file__).resolve().parent.parent
RUTA_DATOS = PROYECTO / "data" / "bank-full.csv"

datos = pd.read_csv(RUTA_DATOS, sep=";")

# Evitar fuga de informacion
datos = datos.drop(columns=["duration"])

X = datos.drop(columns=["y"])
y = datos["y"]

numericas = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categoricas = X.select_dtypes(include=["object"]).columns.tolist()

# Separacion del 80% para desarrollo y 20% para prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("=" * 60)
print("VALIDACION CRUZADA ESTRATIFICADA")
print("=" * 60)

print("\nDatos destinados a validacion cruzada:")
print("Registros:", len(X_train))
print(y_train.value_counts())

# =====================================================
# 2. DEFINIR EL PREPROCESAMIENTO
# =====================================================

def crear_preprocesamiento():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numericas),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categoricas,
            ),
        ]
    )

# =====================================================
# 3. CONSTRUIR LOS MODELOS
# =====================================================

def crear_modelo(tipo):
    pasos = []

    if tipo == "Pesos balanceados":
        pasos.append(
            ("preprocesamiento", crear_preprocesamiento())
        )
        pasos.append(
            (
                "clasificador",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                    class_weight="balanced",
                ),
            )
        )

    else:
        if tipo == "Under-Sampling":
            balanceo = RandomUnderSampler(random_state=42)

        elif tipo == "Over-Sampling":
            balanceo = RandomOverSampler(random_state=42)

        elif tipo == "SMOTENC":
            balanceo = SMOTENC(
                categorical_features=categoricas,
                random_state=42,
            )

        else:
            balanceo = None

        if balanceo is not None:
            pasos.append(("balanceo", balanceo))

        pasos.append(
            ("preprocesamiento", crear_preprocesamiento())
        )

        pasos.append(
            (
                "clasificador",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            )
        )

    return Pipeline(steps=pasos)

# =====================================================
# 4. DEFINIR VALIDACION CRUZADA ESTRATIFICADA
# =====================================================

validacion = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

metricas = {
    "precision": make_scorer(
        precision_score,
        pos_label="yes",
        zero_division=0,
    ),
    "recall": make_scorer(
        recall_score,
        pos_label="yes",
        zero_division=0,
    ),
    "f1": make_scorer(
        f1_score,
        pos_label="yes",
        zero_division=0,
    ),
    "balanced_accuracy": make_scorer(
        balanced_accuracy_score,
    ),
    "pr_auc": make_scorer(
        average_precision_score,
        response_method="predict_proba",
        pos_label="yes",
    ),
}

# =====================================================
# 5. EVALUAR LOS CINCO MODELOS
# =====================================================

modelos = [
    "Base",
    "Pesos balanceados",
    "Under-Sampling",
    "Over-Sampling",
    "SMOTENC",
]

resultados = []

for nombre in modelos:

    print("\n" + "-" * 60)
    print("Evaluando:", nombre)
    print("-" * 60)

    modelo = crear_modelo(nombre)

    evaluacion = cross_validate(
        modelo,
        X_train,
        y_train,
        cv=validacion,
        scoring=metricas,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    fila = {"Modelo": nombre}

    for metrica in metricas:
        valores = evaluacion[f"test_{metrica}"]

        fila[f"{metrica}_media"] = valores.mean()
        fila[f"{metrica}_desviacion"] = valores.std()

        print(
            f"{metrica}: "
            f"{valores.mean():.4f} "
            f"+/- {valores.std():.4f}"
        )

    resultados.append(fila)

# =====================================================
# 6. GUARDAR RESULTADOS
# =====================================================

tabla = pd.DataFrame(resultados)

carpeta_resultados = PROYECTO / "resultados"
carpeta_resultados.mkdir(exist_ok=True)

ruta_salida = carpeta_resultados / "G02_validacion_cruzada.csv"

tabla.to_csv(ruta_salida, index=False, encoding="utf-8-sig")

print("\n" + "=" * 60)
print("RESUMEN DE VALIDACION CRUZADA")
print("=" * 60)

print(
    tabla[
        [
            "Modelo",
            "precision_media",
            "recall_media",
            "f1_media",
            "balanced_accuracy_media",
            "pr_auc_media",
        ]
    ].round(4).to_string(index=False)
)

print("\nArchivo guardado en:")
print(ruta_salida)

print("\nVALIDACION CRUZADA COMPLETADA")
