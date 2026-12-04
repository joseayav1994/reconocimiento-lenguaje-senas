"""
Reconoce señas estáticas en vivo con la webcam usando ~/modelo_senas.joblib

Uso (con el entorno activo):
    python src/senas_reconocer.py

Ctrl + C para salir.
"""
import os
import time
import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO_MANOS = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
MODELO_SENAS = os.path.join(BASE_DIR, "models", "modelo_senas.joblib")

# Fotogramas seguidos iguales antes de anunciar un cambio de seña
ESTABLE = 5
# Confianza mínima para aceptar una predicción (0 a 1)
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
print("Señas conocidas:", ", ".join(paquete["clases"]))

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

actual = None      # seña anunciada actualmente
candidata = None   # seña que se está confirmando
repeticiones = 0
inicio = time.time()
frames = 0

print("Reconociendo. Muestra la mano. Ctrl + C para salir.")

try:
    with vision.HandLandmarker.create_from_options(opciones) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Se perdió la imagen de la cámara")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            marca_ms = int((time.time() - inicio) * 1000)
            resultado = detector.detect_for_video(imagen, marca_ms)

            confianza = 0.0
            if resultado.hand_landmarks:
                valores = np.array(
                    [normalizar(resultado.hand_landmarks[0])], dtype=np.float32
                )
                probabilidades = clasificador.predict_proba(valores)[0]
                mejor = int(np.argmax(probabilidades))
                confianza = float(probabilidades[mejor])
                if confianza >= CONFIANZA_MIN:
                    lectura = str(clasificador.classes_[mejor])
                else:
                    lectura = "?"
            else:
                lectura = "sin mano"

            # Confirma el cambio solo si se repite varios fotogramas seguidos
            if lectura == candidata:
                repeticiones += 1
            else:
                candidata = lectura
                repeticiones = 1

            if repeticiones == ESTABLE and lectura != actual:
                actual = lectura
                detalle = f" ({confianza * 100:.0f} %)" if lectura not in ("?", "sin mano") else ""
                print(f"[{time.strftime('%H:%M:%S')}] Seña: {actual}{detalle}")

            frames += 1
            if frames % 60 == 0:
                fps = frames / (time.time() - inicio)
                print(f"   ({fps:.1f} FPS)")
except KeyboardInterrupt:
    print("\nFin.")
finally:
    cap.release()
