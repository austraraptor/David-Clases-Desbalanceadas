# Análisis de técnicas para el tratamiento de clases desbalanceadas

**Autor:** David León Callohuanca Condori  
**Código:** 230928  
**Curso:** Aprendizaje Supervisado  
**Año:** 2026

## 1. Descripción del proyecto

Este proyecto analiza el problema de las clases desbalanceadas mediante un conjunto de datos real de marketing bancario. Se implementan y comparan diferentes estrategias de aprendizaje supervisado para mejorar la identificación de la clase minoritaria.

## 2. Objetivo

Evaluar el desempeño de diferentes técnicas para tratar el desbalance de clases y determinar cuál ofrece mejores resultados en la clasificación de clientes que aceptan una oferta de depósito bancario.

## 3. Conjunto de datos

Se utiliza el conjunto de datos **Bank Marketing** del repositorio UCI Machine Learning Repository.

- Registros: 45 211.
- Variables originales: 17.
- Variable objetivo: `y`.
- Clase mayoritaria (`no`): 39 922 (88.3 %).
- Clase minoritaria (`yes`): 5 289 (11.7 %).
- Proporción aproximada: 7.55:1.

**Fuente:** https://archive.ics.uci.edu/dataset/222/bankmarketing

Se excluyó la variable `duration` para evitar utilizar información que solo se conoce después de realizar la llamada telefónica.

## 4. Metodología

Se desarrollaron los siguientes modelos:

1. Regresión logística base.
2. Regresión logística con pesos balanceados (`class_weight="balanced"`).
3. Random Under-Sampling.
4. Random Over-Sampling.
5. SMOTENC.

Se realizó una separación estratificada de entrenamiento y prueba, conservando el 20 % de los registros para la evaluación final.

Posteriormente, se aplicó validación cruzada estratificada de cinco particiones. Las técnicas de remuestreo se ejecutaron únicamente dentro de las particiones de entrenamiento para evitar fuga de información.

## 5. Métricas de evaluación

Se utilizaron las siguientes métricas:

- Precision.
- Recall.
- F1-score.
- Balanced Accuracy.
- PR-AUC (Average Precision).

## 6. Resultados de validación cruzada

| Modelo | Precision | Recall | F1-score | Balanced Accuracy | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Base | 0.6446 | 0.1749 | 0.2749 | 0.5810 | 0.4021 |
| Pesos balanceados | 0.2660 | 0.6218 | 0.3726 | 0.6972 | 0.3985 |
| Under-Sampling | 0.2629 | 0.6275 | 0.3705 | 0.6971 | 0.3928 |
| Over-Sampling | 0.2665 | 0.6230 | 0.3733 | 0.6979 | 0.3986 |
| SMOTENC | 0.2352 | 0.5831 | 0.3352 | 0.6659 | 0.3592 |

## 7. Conclusiones

- El conjunto de datos presenta un desbalance importante entre las clases.
- El modelo base obtiene una precisión elevada, pero presenta un recall bajo para la clase minoritaria.
- Las técnicas de balanceo mejoran considerablemente la detección de la clase minoritaria.
- Over-Sampling obtiene el mayor F1-score (0.3733) y Balanced Accuracy (0.6979).
- Under-Sampling obtiene el mayor recall (0.6275).
- SMOTENC no supera a las demás estrategias en los resultados obtenidos.

Los resultados muestran que el tratamiento del desbalance modifica el comportamiento del clasificador y que la selección de una técnica depende de la métrica prioritaria.

## 8. Estructura del proyecto

```text
David_Clases_Desbalanceadas/
├── data/
│   └── bank-full.csv
├── resultados/
│   ├── G01_distribucion_clases.png
│   ├── G02_validacion_cruzada.csv
│   ├── G03_comparacion_metricas.png
│   ├── G04_comparacion_f1.png
│   └── G05_comparacion_balanced_accuracy.png
├── src/
│   ├── 01_exploracion.py
│   ├── 02_visualizacion_desbalance.py
│   ├── 03_preparacion_datos.py
│   ├── 04_modelo_base.py
│   ├── 05_modelo_pesos.py
│   ├── 06_modelo_undersampling.py
│   ├── 07_modelo_oversampling.py
│   ├── 08_modelo_smotenc.py
│   ├── 09_validacion_cruzada.py
│   └── 10_comparacion_resultados.py
├── requirements.txt
└── README.md
```

## 9. Instalación y ejecución

Clonar el repositorio:

```bash
git clone URL_DEL_REPOSITORIO
```

Instalar las dependencias:

```bash
py -m pip install -r requirements.txt
```

Ejecutar los scripts desde la carpeta principal:

```bash
py src/01_exploracion.py
```

Los demás scripts se ejecutan siguiendo su numeración.

## 10. Autor

**David León Callohuanca Condori**  
Proyecto académico de Aprendizaje Supervisado – 2026.