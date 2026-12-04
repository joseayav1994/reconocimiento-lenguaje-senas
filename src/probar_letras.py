"""
Diagnóstico: muestra en la terminal qué letra detecta el modelo, en vivo.

Uso (con el entorno activo):
    python src/probar_letras.py          -> muestra la letra detectada y las
                                          probabilidades de todas las señas
    python src/probar_letras.py C        -> igual, pero además mide cuántos
                                          fotogramas acertaron la letra C

Haz la seña frente a la cámara y mírala en la terminal. Ctrl + C para terminar:
imprime un resumen con los fotogramas detectados por cada letra (y el
porcentaje de acierto si indicaste la letra esperada).
"""
import os
import sys
import time
from collections import Counter

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO_MANOS = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
MODELO_SENAS = os.path.join(BASE_DIR, "models", "modelo_senas.joblib")

# Confianza mínima (0 a 1) para considerar válida una predicción
CONFIANZA_MIN = 0.70


def normalizar(mano):
    """Misma normalización que en captura_datos.py (63 valores)."""
    base = mano[0]  # muñeca
    puntos = [(p.x - base.x, p.y - base.y, p.z - base.z) for p in mano]
    escala = max(max(abs(x), abs(y)) for x, y, _ in puntos) or 1.0
    valores = []
    for x, y, z in puntos:
        valores.extend([x / escala, y / escala, z / escala])
    return valores


if not os.path.exists(MODELO_MANOS):
    raise SystemExit(f"No se encontró el modelo de manos: {MODELO_MANOS}")
if not os.path.exists(MODELO_SENAS):
    raise SystemExit(f"No se encontró {MODELO_SENAS}. Ejecuta entrenar.py primero.")

paquete = joblib.load(MODELO_SENAS)
clasificador = paquete["modelo"]
clases = [str(c) for c in clasificador.classes_]

esperada = sys.argv[1] if len(sys.argv) > 1 else None
if esperada is not None and esperada not in clases:
    raise SystemExit(
        f"La seña '{esperada}' no está en el modelo. Señas conocidas: {', '.join(clases)}.\n"
        "Si la acabas de capturar, ejecuta entrenar.py de nuevo."
    )

print("Señas conocidas:", ", ".join(clases))
if esperada:
    print(f"Midiendo aciertos para la seña: {esperada}")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise SystemExit("No se pudo abrir la cámara")

opciones = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODELO_MANOS),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)

print("Muestra la mano frente a la cámara. Ctrl + C para terminar.\n")

conteo = Counter()   # fotogramas por letra detectada (con confianza suficiente)
con_mano = 0         # fotogramas en los que se vio la mano
dudosos = 0          # con mano pero con confianza menor al mínimo
aciertos = 0
inicio = time.time()
fallos = 0

try:
    with vision.HandLandmarker.create_from_options(opciones) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                fallos += 1
                if fallos > 30:
                    print("\nSe perdió la imagen de la cámara")
                    break
                time.sleep(0.05)
                continue
            fallos = 0

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            resultado = detector.detect_for_video(
                imagen, int((time.time() - inicio) * 1000)
            )

            if resultado.hand_landmarks:
                con_mano += 1
                valores = np.array(
                    [normalizar(resultado.hand_landmarks[0])], dtype=np.float32
                )
                prob = clasificador.predict_proba(valores)[0]
                mejor = int(np.argmax(prob))
                confianza = float(prob[mejor])
                letra = clases[mejor]

                if confianza >= CONFIANZA_MIN:
                    conteo[letra] += 1
                    if esperada and letra == esperada:
                        aciertos += 1
                    principal = f"{letra} {confianza * 100:3.0f}%"
                else:
                    dudosos += 1
                    principal = f"? {confianza * 100:3.0f}%"

                detalle = " ".join(
                    f"{c}:{p * 100:02.0f}" for c, p in zip(clases, prob)
                )
                linea = f"Detecta: {principal} | {detalle}"
            else:
                linea = "Detecta: sin mano"

            sys.stdout.write("\r\x1b[K" + linea)
            sys.stdout.flush()
except KeyboardInterrupt:
    pass
finally:
    cap.release()

print("\n\n--- Resumen ---")
print(f"Fotogramas con mano: {con_mano}")
if con_mano:
    for letra in clases:
        if conteo[letra]:
            print(f"  {letra}: {conteo[letra]} ({conteo[letra] / con_mano * 100:.0f} %)")
    if dudosos:
        print(f"  Dudosos (confianza < {CONFIANZA_MIN * 100:.0f} %): {dudosos} "
              f"({dudosos / con_mano * 100:.0f} %)")
    if esperada:
        print(f"\nAcierto de '{esperada}': {aciertos / con_mano * 100:.0f} % de los fotogramas")
