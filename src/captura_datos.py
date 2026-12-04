"""
Captura muestras de una seña estática y las guarda en ~/datos/senas.csv
Además guarda 3 fotos de vista previa (inicio, mitad y final) con los puntos
de la mano dibujados, en ~/datos/previas/

Uso (con el entorno activo):
    python src/captura_datos.py A          -> 150 muestras de la seña "A"
    python src/captura_datos.py A 300      -> 300 muestras de la seña "A"

Repite el comando por cada seña. Cambia un poco la posición, el ángulo y la
distancia de la mano mientras captura, para que el modelo generalice mejor.
"""
import os
import sys
import csv
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
CARPETA = os.path.join(BASE_DIR, "data")
PREVIAS = os.path.join(CARPETA, "previas")
ARCHIVO = os.path.join(CARPETA, "senas.csv")
CUENTA_ATRAS = 5  # segundos para colocar la mano antes de empezar

# Conexiones entre los 21 puntos de la mano (solo para dibujar)
CONEXIONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def normalizar(mano):
    """Convierte los 21 puntos en 63 valores independientes de posición y tamaño."""
    base = mano[0]  # muñeca
    puntos = [(p.x - base.x, p.y - base.y, p.z - base.z) for p in mano]
    escala = max(max(abs(x), abs(y)) for x, y, _ in puntos) or 1.0
    valores = []
    for x, y, z in puntos:
        valores.extend([x / escala, y / escala, z / escala])
    return valores


def dibujar(frame, mano):
    """Devuelve una copia del fotograma con los puntos y líneas de la mano."""
    salida = frame.copy()
    alto, ancho = salida.shape[:2]
    puntos = [(int(p.x * ancho), int(p.y * alto)) for p in mano]
    for a, b in CONEXIONES:
        cv2.line(salida, puntos[a], puntos[b], (0, 255, 0), 2)
    for punto in puntos:
        cv2.circle(salida, punto, 4, (0, 0, 255), -1)
    return salida


if len(sys.argv) < 2:
    raise SystemExit("Uso: python captura_datos.py ETIQUETA [CANTIDAD]")

etiqueta = sys.argv[1]
objetivo = int(sys.argv[2]) if len(sys.argv) > 2 else 150

if not os.path.exists(MODELO):
    raise SystemExit(f"No se encontró el modelo: {MODELO}")

os.makedirs(CARPETA, exist_ok=True)
os.makedirs(PREVIAS, exist_ok=True)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise SystemExit("No se pudo abrir la cámara")

opciones = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODELO),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)

muestras = []
previas = {}  # nombre -> imagen con la mano dibujada

# Índices (de muestra) en los que se guarda una foto de vista previa
indice_mitad = max(objetivo // 2, 1)
indice_final = objetivo

print(f"Seña: '{etiqueta}'  |  Muestras a capturar: {objetivo}")
for s in range(CUENTA_ATRAS, 0, -1):
    print(f"Empieza en {s}...")
    # Mantiene la cámara leyendo para que no se acumulen fotogramas viejos
    fin = time.time() + 1
    while time.time() < fin:
        cap.read()
print("¡Capturando! Mueve un poco la mano sin cambiar la seña.")

inicio = time.time()

try:
    with vision.HandLandmarker.create_from_options(opciones) as detector:
        while len(muestras) < objetivo:
            ok, frame = cap.read()
            if not ok:
                print("Se perdió la imagen de la cámara")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            marca_ms = int((time.time() - inicio) * 1000)
            resultado = detector.detect_for_video(imagen, marca_ms)

            if resultado.hand_landmarks:
                mano = resultado.hand_landmarks[0]
                muestras.append(normalizar(mano))
                n = len(muestras)

                # Foto de vista previa: primera muestra, mitad y última
                if n == 1:
                    previas["inicio"] = dibujar(frame, mano)
                elif n == indice_mitad:
                    previas["mitad"] = dibujar(frame, mano)
                elif n == indice_final:
                    previas["final"] = dibujar(frame, mano)

                if n % 25 == 0:
                    print(f"  {n}/{objetivo}")
except KeyboardInterrupt:
    print("\nInterrumpido. Se guardará lo capturado hasta ahora.")
finally:
    cap.release()

if not muestras:
    raise SystemExit("No se capturó ninguna muestra. Revisa que se vea la mano.")

nuevo = not os.path.exists(ARCHIVO)
with open(ARCHIVO, "a", newline="") as f:
    escritor = csv.writer(f)
    if nuevo:
        escritor.writerow(["etiqueta"] + [f"v{i}" for i in range(63)])
    for fila in muestras:
        escritor.writerow([etiqueta] + fila)

# Guarda las fotos de vista previa
marca = time.strftime("%H%M%S")
for nombre, foto in previas.items():
    ruta = os.path.join(PREVIAS, f"{etiqueta}_{marca}_{nombre}.jpg")
    cv2.imwrite(ruta, foto)

print(f"Listo: {len(muestras)} muestras de '{etiqueta}' guardadas en {ARCHIVO}")
if previas:
    print(f"Fotos de vista previa en {PREVIAS}  (prefijo: {etiqueta}_{marca}_)")
