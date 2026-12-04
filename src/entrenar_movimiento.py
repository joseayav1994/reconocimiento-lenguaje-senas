"""
Entrena un clasificador para las señas CON MOVIMIENTO (J, Ñ, S, X, Z)
usando ~/datos/movimientos.csv y guarda el modelo en ~/modelo_movimiento.joblib.
No modifica tu modelo de señas estáticas (~/modelo_senas.joblib).

Uso (con el entorno activo):
    python src/entrenar_movimiento.py
"""
import os
import csv
from collections import Counter

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS = os.path.join(BASE_DIR, "data", "movimientos.csv")
SALIDA = os.path.join(BASE_DIR, "models", "modelo_movimiento.joblib")
NUM_VALORES = 204

if not os.path.exists(DATOS):
    raise SystemExit(
        f"No se encontró {DATOS}. Captura primero con captura_movimiento.py."
    )

etiquetas = []
filas = []
with open(DATOS, newline="", encoding="utf-8") as f:
    lector = csv.reader(f)
    next(lector, None)  # encabezado
    for fila in lector:
        if len(fila) != NUM_VALORES + 1:
            continue
        etiquetas.append(fila[0])
        filas.append([float(v) for v in fila[1:]])

X = np.array(filas, dtype=np.float32)
y = np.array(etiquetas)

conteo = Counter(etiquetas)
print("Repeticiones por seña con movimiento:")
for clase in sorted(conteo):
    print(f"  {clase}: {conteo[clase]}")

if len(conteo) < 2:
    raise SystemExit("Necesitas al menos 2 señas con movimiento distintas para entrenar.")
if min(conteo.values()) < 8:
    raise SystemExit("Alguna seña tiene menos de 8 repeticiones. Captura más (ideal: 25).")

X_ent, X_prueba, y_ent, y_prueba = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

modelo = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2)
modelo.fit(X_ent, y_ent)

prediccion = modelo.predict(X_prueba)
precision = float((prediccion == y_prueba).mean())

print(f"\nPrecisión en las repeticiones de prueba: {precision * 100:.1f} %\n")
print(classification_report(y_prueba, prediccion, zero_division=0))

clases = sorted(conteo)
print("Matriz de confusión (filas = real, columnas = predicho):")
print("      " + "  ".join(f"{c:>3}" for c in clases))
matriz = confusion_matrix(y_prueba, prediccion, labels=clases)
for clase, fila in zip(clases, matriz):
    print(f"{clase:>4}  " + "  ".join(f"{v:>3}" for v in fila))

# Reentrena con todos los datos para el modelo final
modelo.fit(X, y)
joblib.dump({"modelo": modelo, "clases": list(modelo.classes_)}, SALIDA)
print(f"\nModelo de movimiento guardado en {SALIDA}")
