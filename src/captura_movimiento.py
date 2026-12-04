"""
Captura repeticiones de una seña CON MOVIMIENTO (J, Ñ, S, X, Z) y las guarda
en ~/datos/movimientos.csv sin tocar tus señas estáticas (~/datos/senas.csv).
Además guarda 3 fotos de vista previa con la trayectoria dibujada en
~/datos/previas_movimiento/.

Uso (con el entorno activo):
    python src/captura_movimiento.py J          -> 25 repeticiones de la seña "J"
    python src/captura_movimiento.py Ñ 30       -> 30 repeticiones de la seña "Ñ"

Cómo grabar cada repetición:
  1. Mantén la mano quieta frente a la cámara hasta ver "¡LISTO! Haz la seña".
  2. Realiza el movimiento de la letra y detén la mano al terminar el trazo.
  3. Repite hasta completar las 25 muestras (Ctrl + C para salir y guardar lo llevado).
"""
import os
import sys
import csv
import math
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
CARPETA = os.path.join(BASE_DIR, "data")
PREVIAS = os.path.join(CARPETA, "previas_movimiento")
ARCHIVO = os.path.join(CARPETA, "movimientos.csv")
CUENTA_ATRAS = 4          # segundos iniciales antes de empezar
PAUSA_ENTRE_MUESTRAS = 2  # segundos entre muestras para regresar la mano

# Parámetros compartidos con senas_pantalla.py (no cambiar en un solo archivo)
PASOS = 12
PUNTOS_TRAZO = (0, 8, 20)  # muñeca, punta índice, punta meñique
NUM_VALORES = 63 + PASOS * 3 * 2 + (PASOS - 1) * 3 * 2 + 3  # 204 valores

# Umbrales de detección de movimiento (independientes de los FPS)
VEL_INICIO = 0.22        # velocidad (fracción del encuadre/s) para iniciar trazo
VEL_FIN = 0.14           # velocidad por debajo de la cual la mano está quieta
QUIETO_INICIO_SEG = 0.35 # tiempo quieto antes de esperar una nueva repetición
QUIETO_FIN_SEG = 0.25    # tiempo quieto para dar por terminado el trazo
DURACION_MIN = 0.35      # duración mínima de un trazo válido (segundos)
DURACION_MAX = 2.20      # duración máxima de un trazo (segundos)
MIN_FRAMES = 5           # fotogramas mínimos del trazo
AMPLITUD_MIN = 0.06      # extensión mínima del trazo (fracción del encuadre)
RECORRIDO_MIN = 0.14     # longitud mínima recorrida por el punto más activo
MAX_PERDIDOS_TRAZO = 8   # tolera hasta 8 fotogramas borrosos sin cancelar el trazo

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
    base = mano[0]
    puntos = [(p.x - base.x, p.y - base.y, p.z - base.z) for p in mano]
    escala = max(max(abs(x), abs(y)) for x, y, _ in puntos) or 1.0
    valores = []
    for x, y, z in puntos:
        valores.extend([x / escala, y / escala, z / escala])
    return valores


def velocidad_mano(mano_ant, mano_act, dt):
    """Velocidad máxima (en fracción del encuadre por segundo) de los puntos clave."""
    if mano_ant is None or dt <= 1e-6:
        return 0.0
    dist_max = 0.0
    for idx in PUNTOS_TRAZO:
        d = math.hypot(
            mano_act[idx].x - mano_ant[idx].x,
            mano_act[idx].y - mano_ant[idx].y,
        )
        if d > dist_max:
            dist_max = d
    return dist_max / dt


def metricas_trazo(secuencia):
    """Devuelve (amplitud, recorrido_max) del segmento en coordenadas normalizadas."""
    tray = np.array(
        [[(m[idx].x, m[idx].y) for idx in PUNTOS_TRAZO] for m in secuencia],
        dtype=np.float32,
    )
    amplitud = max(float(np.ptp(tray[:, :, 0])), float(np.ptp(tray[:, :, 1])))
    recorridos = np.sum(np.linalg.norm(np.diff(tray, axis=0), axis=2), axis=0)
    return amplitud, float(np.max(recorridos))


def extraer_caracteristicas_movimiento(secuencia):
    """Convierte una secuencia de manos en un vector fijo de 204 características."""
    formas = np.array([normalizar(m) for m in secuencia], dtype=np.float32)
    forma_media = np.mean(formas, axis=0)  # 63 valores

    tray = np.array(
        [[(m[idx].x, m[idx].y) for idx in PUNTOS_TRAZO] for m in secuencia],
        dtype=np.float32,
    )
    t_orig = np.linspace(0.0, 1.0, len(tray))
    t_nuevo = np.linspace(0.0, 1.0, PASOS)
    remuestreada = np.empty((PASOS, 3, 2), dtype=np.float32)
    for k in range(3):
        remuestreada[:, k, 0] = np.interp(t_nuevo, t_orig, tray[:, k, 0])
        remuestreada[:, k, 1] = np.interp(t_nuevo, t_orig, tray[:, k, 1])

    rel = remuestreada - remuestreada[0:1, :, :]
    span_x = float(np.ptp(rel[:, :, 0]))
    span_y = float(np.ptp(rel[:, :, 1]))
    escala = max(span_x, span_y, 0.05)

    rel_norm = rel / escala                          # 72 valores
    deltas = np.diff(rel_norm, axis=0)               # 66 valores
    recorridos = np.sum(
        np.linalg.norm(np.diff(remuestreada, axis=0), axis=2), axis=0
    )
    resumen = np.array(
        [span_x / escala, span_y / escala, float(np.max(recorridos)) / escala],
        dtype=np.float32,
    )  # 3 valores

    return np.concatenate(
        [forma_media, rel_norm.ravel(), deltas.ravel(), resumen]
    ).tolist()


def dibujar_previa(frame, secuencia):
    """Dibuja la última mano y la trayectoria del índice (amarillo) y meñique (cian)."""
    salida = frame.copy()
    alto, ancho = salida.shape[:2]

    for idx, color in ((8, (0, 220, 255)), (20, (255, 220, 0))):
        pts = [(int(m[idx].x * ancho), int(m[idx].y * alto)) for m in secuencia]
        for a, b in zip(pts, pts[1:]):
            cv2.line(salida, a, b, color, 3)

    mano = secuencia[-1]
    puntos = [(int(p.x * ancho), int(p.y * alto)) for p in mano]
    for a, b in CONEXIONES:
        cv2.line(salida, puntos[a], puntos[b], (0, 255, 0), 2)
    for punto in puntos:
        cv2.circle(salida, punto, 4, (0, 0, 255), -1)
    return salida


if len(sys.argv) < 2:
    raise SystemExit("Uso: python captura_movimiento.py ETIQUETA [REPETICIONES]")

etiqueta = sys.argv[1].strip().upper()
objetivo = int(sys.argv[2]) if len(sys.argv) > 2 else 25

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
    min_hand_detection_confidence=0.25,
    min_hand_presence_confidence=0.25,
    min_tracking_confidence=0.25,
)

muestras = []
previas = {}
indice_mitad = max(objetivo // 2, 1)

print(f"Seña con movimiento: '{etiqueta}'  |  Repeticiones a capturar: {objetivo}")
print("Para cada repetición: mantén la mano quieta un instante, haz el trazo y detente.")
for s in range(CUENTA_ATRAS, 0, -1):
    print(f"Empieza en {s}...")
    fin = time.time() + 1
    while time.time() < fin:
        cap.read()

inicio = time.time()
estado = "esperando_quietud"  # esperando_quietud -> listo -> grabando
mano_ant = None
t_ant = None
quieto_desde = None
graba_desde = None
secuencia = []
ultimo_frame = None
aviso_listo = False
perdidos = 0

print("\nMuestra la mano quieta frente a la cámara...")

try:
    with vision.HandLandmarker.create_from_options(opciones) as detector:
        while len(muestras) < objetivo:
            ok, frame = cap.read()
            if not ok:
                print("Se perdió la imagen de la cámara")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ahora = time.time()
            resultado = detector.detect_for_video(
                imagen, int((ahora - inicio) * 1000)
            )

            if not resultado.hand_landmarks:
                if estado == "grabando":
                    perdidos += 1
                    if perdidos <= MAX_PERDIDOS_TRAZO:
                        continue
                    # Si ya había suficientes fotogramas válidos, guarda el trazo
                    dur_parcial = (ahora - graba_desde) if graba_desde else 0.0
                    amp_p, rec_p = (
                        metricas_trazo(secuencia)
                        if len(secuencia) >= MIN_FRAMES
                        else (0.0, 0.0)
                    )
                    if (
                        len(secuencia) >= MIN_FRAMES
                        and dur_parcial >= DURACION_MIN
                        and (amp_p >= AMPLITUD_MIN or rec_p >= RECORRIDO_MIN)
                    ):
                        muestras.append(extraer_caracteristicas_movimiento(secuencia))
                        n = len(muestras)
                        print(f"    ✓ Guardada {n}/{objetivo} ({len(secuencia)} fotogramas)")
                        if n == 1:
                            previas["inicio"] = dibujar_previa(ultimo_frame, secuencia)
                        elif n == indice_mitad:
                            previas["mitad"] = dibujar_previa(ultimo_frame, secuencia)
                        elif n == objetivo:
                            previas["final"] = dibujar_previa(ultimo_frame, secuencia)
                        if n < objetivo:
                            print(f"    Regresa la mano ({PAUSA_ENTRE_MUESTRAS} s)...")
                            fin_pausa = time.time() + PAUSA_ENTRE_MUESTRAS
                            while time.time() < fin_pausa:
                                cap.read()
                    else:
                        print("  (No se vio la mano bien durante el trazo; acerca/gira un poco los dedos hacia la cámara)")
                    secuencia = []
                    estado = "esperando_quietud"
                    aviso_listo = False
                mano_ant = None
                t_ant = None
                quieto_desde = None
                perdidos = 0
                continue

            perdidos = 0

            mano = resultado.hand_landmarks[0]
            dt = (ahora - t_ant) if t_ant is not None else 0.0
            vel = velocidad_mano(mano_ant, mano, dt)
            mano_ant = mano
            t_ant = ahora

            if estado == "esperando_quietud":
                if vel < VEL_FIN:
                    if quieto_desde is None:
                        quieto_desde = ahora
                    elif (ahora - quieto_desde) >= QUIETO_INICIO_SEG:
                        estado = "listo"
                        aviso_listo = False
                else:
                    quieto_desde = None

            elif estado == "listo":
                if not aviso_listo:
                    print(f"  [{len(muestras) + 1}/{objetivo}] ¡LISTO! Haz el trazo de '{etiqueta}'...")
                    aviso_listo = True
                if vel >= VEL_INICIO:
                    estado = "grabando"
                    graba_desde = ahora
                    quieto_desde = None
                    secuencia = [mano]
                    ultimo_frame = frame

            elif estado == "grabando":
                secuencia.append(mano)
                ultimo_frame = frame
                duracion = ahora - graba_desde

                if vel < VEL_FIN:
                    if quieto_desde is None:
                        quieto_desde = ahora
                else:
                    quieto_desde = None

                termino_quieto = (
                    quieto_desde is not None
                    and (ahora - quieto_desde) >= QUIETO_FIN_SEG
                )
                termino_tiempo = duracion >= DURACION_MAX

                if termino_quieto or termino_tiempo:
                    # Recorta los últimos fotogramas quietos de cola si sobran
                    util = secuencia[:-2] if len(secuencia) > MIN_FRAMES + 2 else secuencia
                    amplitud, recorrido = metricas_trazo(util)

                    if (
                        len(util) >= MIN_FRAMES
                        and duracion >= DURACION_MIN
                        and (amplitud >= AMPLITUD_MIN or recorrido >= RECORRIDO_MIN)
                    ):
                        muestras.append(extraer_caracteristicas_movimiento(util))
                        n = len(muestras)
                        print(f"    ✓ Guardada {n}/{objetivo} ({len(util)} fotogramas)")

                        if n == 1:
                            previas["inicio"] = dibujar_previa(ultimo_frame, util)
                        elif n == indice_mitad:
                            previas["mitad"] = dibujar_previa(ultimo_frame, util)
                        elif n == objetivo:
                            previas["final"] = dibujar_previa(ultimo_frame, util)

                        # Pausa de 2 s para regresar la mano antes de la siguiente muestra
                        if n < objetivo:
                            print(f"    Regresa la mano ({PAUSA_ENTRE_MUESTRAS} s)...")
                            fin_pausa = time.time() + PAUSA_ENTRE_MUESTRAS
                            while time.time() < fin_pausa:
                                cap.read()
                    else:
                        print("    × Movimiento muy corto, intenta de nuevo")

                    secuencia = []
                    mano_ant = None
                    t_ant = None
                    quieto_desde = None
                    estado = "esperando_quietud"
                    aviso_listo = False
except KeyboardInterrupt:
    print("\nInterrumpido. Se guardará lo capturado hasta ahora.")
finally:
    cap.release()

if not muestras:
    raise SystemExit("No se capturó ninguna repetición. Intenta de nuevo.")

nuevo = not os.path.exists(ARCHIVO)
with open(ARCHIVO, "a", newline="", encoding="utf-8") as f:
    escritor = csv.writer(f)
    if nuevo:
        escritor.writerow(["etiqueta"] + [f"v{i}" for i in range(NUM_VALORES)])
    for fila in muestras:
        escritor.writerow([etiqueta] + fila)

marca = time.strftime("%H%M%S")
for nombre, foto in previas.items():
    ruta = os.path.join(PREVIAS, f"{etiqueta}_{marca}_{nombre}.jpg")
    cv2.imwrite(ruta, foto)

print(f"\nListo: {len(muestras)} repeticiones de '{etiqueta}' guardadas en {ARCHIVO}")
if previas:
    print(f"Fotos de trayectoria en {PREVIAS} (prefijo: {etiqueta}_{marca}_)")
