"""
Entrena un clasificador con las muestras de ~/datos/senas.csv
y guarda el modelo en ~/modelo_senas.joblib

Uso (con el entorno activo):
    python src/entrenar.py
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
DATOS = os.path.join(BASE_DIR, "data", "senas.csv")
SALIDA = os.path.join(BASE_DIR, "models", "modelo_senas.joblib")

if not os.path.exists(DATOS):
    raise SystemExit(f"No se encontró {DATOS}. Captura datos primero.")

etiquetas = []
filas = []
with open(DATOS, newline="") as f:
    lector = csv.reader(f)
    next(lector)  # encabezado
    for fila in lector:
        if len(fila) != 64:
            continue  # ignora líneas dañadas
        etiquetas.append(fila[0])
        filas.append([float(v) for v in fila[1:]])

X = np.array(filas, dtype=np.float32)
y = np.array(etiquetas)

conteo = Counter(etiquetas)
print("Muestras por seña:")
for clase in sorted(conteo):
    print(f"  {clase}: {conteo[clase]}")

if len(conteo) < 2:
    raise SystemExit("Necesitas al menos 2 señas distintas para entrenar.")
if min(conteo.values()) < 10:
    raise SystemExit("Alguna seña tiene menos de 10 muestras. Captura más.")

# Separa 80 % para entrenar y 20 % para probar
X_ent, X_prueba, y_ent, y_prueba = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

modelo = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2)
modelo.fit(X_ent, y_ent)

prediccion = modelo.predict(X_prueba)
precision = float((prediccion == y_prueba).mean())

print(f"\nPrecisión en las muestras de prueba: {precision * 100:.1f} %\n")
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
print(f"\nModelo guardado en {SALIDA}")
print(
    "Nota: las muestras de un mismo video son muy parecidas entre sí, así que "
    "esta precisión es optimista. La prueba real es el reconocimiento en vivo."
)
