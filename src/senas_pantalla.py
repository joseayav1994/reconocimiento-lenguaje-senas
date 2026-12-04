"""
Traductor de señas en vivo (estáticas y con movimiento) con ventana local en la
Raspberry Pi (pantalla conectada por HDMI). No necesita internet ni navegador.

Uso (dentro de la sesión gráfica, con el entorno activo):
    python src/senas_pantalla.py              -> ventana normal
    python src/senas_pantalla.py completa     -> pantalla completa

Cómo se escribe:
  - Señas estáticas: mantén la seña fija unos segundos (SEGUNDOS_FIJAR) y la
    letra se añade.
  - Señas con movimiento (J, Ñ, S, X, Z): si existe ~/modelo_movimiento.joblib,
    haz el trazo con la mano y detente un instante al terminar.
  - Espacio automático: si quitas la mano de la cámara durante SEGUNDOS_ESPACIO
    (2.5 s) después de escribir una letra, añade un espacio automáticamente.
  - Si entrenas las señas "ESPACIO" y "BORRAR", también funcionan con la mano.
  - Para repetir la misma letra estática, quita la mano un momento y vuelve a
    ponerla, o pasa por otra seña.

Teclas:
  Espacio      -> añade un espacio
  Retroceso    -> borra la última letra
  Supr o C     -> limpia la palabra
  F11          -> pantalla completa (Escape para salir de ella)
  Q            -> cerrar el programa
"""
import os
import sys
import math
import time
import threading
from collections import Counter, deque

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import tkinter as tk
from PIL import Image, ImageTk

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELO_MANOS = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
MODELO_SENAS = os.path.join(BASE_DIR, "models", "modelo_senas.joblib")
MODELO_MOV = os.path.join(BASE_DIR, "models", "modelo_movimiento.joblib")

# Confianza mínima (0 a 1) para aceptar una predicción estática
CONFIANZA_MIN = 0.70
# Segundos que hay que mantener una seña estática para que se añada la letra
SEGUNDOS_FIJAR = 1.0
# Segundos sin mano en cámara para insertar un espacio automático
SEGUNDOS_ESPACIO = 2.5
# Se mira una ventana de fotogramas y se vota; la seña gana con estos votos
TAM_VENTANA = 7
VOTOS_MIN = 4
# Fotogramas sin mano necesarios para poder repetir la misma letra
AUSENTES_REARMAR = 4
# Tamaño del video que se muestra en la ventana
VIDEO_ANCHO, VIDEO_ALTO = 480, 360

# Parámetros de señas con movimiento (compartidos con captura_movimiento.py)
PASOS = 12
PUNTOS_TRAZO = (0, 8, 20)
CONFIANZA_MOV_MIN = 0.65
VEL_INICIO = 0.22
VEL_FIN = 0.14
QUIETO_FIN_SEG = 0.25
DURACION_MIN = 0.35
DURACION_MAX = 2.20
MIN_FRAMES = 5
AMPLITUD_MIN = 0.06
RECORRIDO_MIN = 0.14
MAX_PERDIDOS_TRAZO = 8

# Colores (tema oscuro fijo)
FONDO = "#0f1115"
TARJETA = "#1a1d23"
TEXTO = "#e8eaee"
SUAVE = "#9aa1ad"
ACENTO = "#60a5fa"

CONEXIONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def normalizar(mano):
    """Misma normalización que en captura_datos.py (63 valores)."""
    base = mano[0]  # muñeca
    puntos = [(p.x - base.x, p.y - base.y, p.z - base.z) for p in mano]
    escala = max(max(abs(x), abs(y)) for x, y, _ in puntos) or 1.0
    valores = []
    for x, y, z in puntos:
        valores.extend([x / escala, y / escala, z / escala])
    return valores


def dibujar_mano(frame, mano):
    alto, ancho = frame.shape[:2]
    puntos = [(int(p.x * ancho), int(p.y * alto)) for p in mano]
    for a, b in CONEXIONES:
        cv2.line(frame, puntos[a], puntos[b], (0, 255, 0), 2)
    for punto in puntos:
        cv2.circle(frame, punto, 4, (0, 0, 255), -1)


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
    """Devuelve (amplitud, recorrido_max) del trazo en coordenadas normalizadas."""
    tray = np.array(
        [[(m[idx].x, m[idx].y) for idx in PUNTOS_TRAZO] for m in secuencia],
        dtype=np.float32,
    )
    amplitud = max(float(np.ptp(tray[:, :, 0])), float(np.ptp(tray[:, :, 1])))
    recorridos = np.sum(np.linalg.norm(np.diff(tray, axis=0), axis=2), axis=0)
    return amplitud, float(np.max(recorridos))


def extraer_caracteristicas_movimiento(secuencia):
    """Misma extracción de 204 características que captura_movimiento.py."""
    formas = np.array([normalizar(m) for m in secuencia], dtype=np.float32)
    forma_media = np.mean(formas, axis=0)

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

    rel_norm = rel / escala
    deltas = np.diff(rel_norm, axis=0)
    recorridos = np.sum(
        np.linalg.norm(np.diff(remuestreada, axis=0), axis=2), axis=0
    )
    resumen = np.array(
        [span_x / escala, span_y / escala, float(np.max(recorridos)) / escala],
        dtype=np.float32,
    )
    return np.concatenate([forma_media, rel_norm.ravel(), deltas.ravel(), resumen])


def dibujar_trazo(frame, secuencia):
    """Dibuja la estela del índice (amarillo) y meñique (cian) durante el movimiento."""
    if len(secuencia) < 2:
        return
    alto, ancho = frame.shape[:2]
    for idx, color in ((8, (0, 220, 255)), (20, (255, 220, 0))):
        pts = [(int(m[idx].x * ancho), int(m[idx].y * alto)) for m in secuencia]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, color, 3)


# ---------- Verificaciones previas ----------
if not os.path.exists(MODELO_MANOS):
    raise SystemExit(f"No se encontró el modelo de manos: {MODELO_MANOS}")
if not os.path.exists(MODELO_SENAS):
    raise SystemExit(f"No se encontró {MODELO_SENAS}. Ejecuta entrenar.py primero.")
if not os.environ.get("DISPLAY"):
    raise SystemExit(
        "No hay pantalla gráfica activa (falta DISPLAY).\n"
        "Ejecútalo desde la sesión gráfica de la Pi con 'startx'."
    )

paquete = joblib.load(MODELO_SENAS)
clasificador = paquete["modelo"]

clasificador_mov = None
clases_mov = []
if os.path.exists(MODELO_MOV):
    paquete_mov = joblib.load(MODELO_MOV)
    clasificador_mov = paquete_mov["modelo"]
    clases_mov = [str(c) for c in paquete_mov["clases"]]

# ---------- Estado compartido ----------
estado = {
    "palabra": "",
    "letra": "",
    "confianza": 0.0,
    "progreso": 0.0,
    "mano": False,
    "trazando": False,
    "espacio_en": 0.0,
    "fps": 0.0,
    "error": "",
}
bloqueo = threading.Lock()
buf = {"n": 0, "rgb": None}
parar = threading.Event()


def bucle():
    """Lee la cámara, reconoce la seña y actualiza la palabra."""
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        with bloqueo:
            estado["error"] = "No se pudo abrir la cámara"
        parar.set()
        return

    opciones = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODELO_MANOS),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
        min_tracking_confidence=0.25,
    )

    ventana = deque(maxlen=TAM_VENTANA)
    candidata = None   # seña estática que se está manteniendo
    desde = 0.0        # instante en que empezó a mantenerse
    bloqueada = None   # última letra añadida (no se repite sin soltar)
    ausentes = 0
    sin_mano_desde = None

    # Estado del detector de movimiento
    mano_ant = None
    t_ant = None
    mano_desde = None
    en_movimiento = False
    secuencia_mov = []
    mov_desde = 0.0
    mov_quieto_desde = None
    anuncio_mov_letra = ""
    anuncio_mov_conf = 0.0
    anuncio_mov_hasta = 0.0

    inicio = time.time()
    frames = 0
    fallos = 0

    def aplicar_sena(simbolo):
        clave = simbolo.strip().upper()
        with bloqueo:
            if clave == "ESPACIO":
                if estado["palabra"] and not estado["palabra"].endswith(" "):
                    estado["palabra"] += " "
            elif clave == "BORRAR":
                estado["palabra"] = estado["palabra"][:-1]
            else:
                estado["palabra"] += simbolo

    try:
        with vision.HandLandmarker.create_from_options(opciones) as detector:
            while not parar.is_set():
                ok, frame = cap.read()
                if not ok:
                    fallos += 1
                    if fallos > 30:
                        with bloqueo:
                            estado["error"] = "Se perdió la imagen de la cámara"
                        break
                    time.sleep(0.05)
                    continue
                fallos = 0

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ahora = time.time()
                resultado = detector.detect_for_video(
                    imagen, int((ahora - inicio) * 1000)
                )

                hay_mano = bool(resultado.hand_landmarks)
                confianza = 0.0
                suave = None
                progreso = 0.0
                espacio_en = 0.0

                if hay_mano:
                    mano = resultado.hand_landmarks[0]
                    dibujar_mano(frame, mano)
                    ausentes = 0
                    sin_mano_desde = None

                    if mano_desde is None:
                        mano_desde = ahora
                    dt = (ahora - t_ant) if t_ant is not None else 0.0
                    vel = velocidad_mano(mano_ant, mano, dt)
                    mano_ant = mano
                    t_ant = ahora

                    # --- Detección de señas con movimiento ---
                    if clasificador_mov is not None and ahora >= anuncio_mov_hasta:
                        if not en_movimiento:
                            if (ahora - mano_desde) >= 0.25 and vel >= VEL_INICIO:
                                en_movimiento = True
                                secuencia_mov = [mano]
                                mov_desde = ahora
                                mov_quieto_desde = None
                                ventana.clear()
                                candidata = None
                        else:
                            secuencia_mov.append(mano)
                            dibujar_trazo(frame, secuencia_mov)
                            dur_mov = ahora - mov_desde

                            if vel < VEL_FIN:
                                if mov_quieto_desde is None:
                                    mov_quieto_desde = ahora
                            else:
                                mov_quieto_desde = None

                            fin_quieto = (
                                mov_quieto_desde is not None
                                and (ahora - mov_quieto_desde) >= QUIETO_FIN_SEG
                            )
                            if fin_quieto or dur_mov >= DURACION_MAX:
                                util = (
                                    secuencia_mov[:-2]
                                    if len(secuencia_mov) > MIN_FRAMES + 2
                                    else secuencia_mov
                                )
                                amp, rec = metricas_trazo(util)
                                if (
                                    len(util) >= MIN_FRAMES
                                    and dur_mov >= DURACION_MIN
                                    and (amp >= AMPLITUD_MIN or rec >= RECORRIDO_MIN)
                                ):
                                    feat = np.array(
                                        [extraer_caracteristicas_movimiento(util)],
                                        dtype=np.float32,
                                    )
                                    probs_m = clasificador_mov.predict_proba(feat)[0]
                                    mejor_m = int(np.argmax(probs_m))
                                    conf_m = float(probs_m[mejor_m])
                                    if conf_m >= CONFIANZA_MOV_MIN:
                                        letra_m = str(clasificador_mov.classes_[mejor_m])
                                        aplicar_sena(letra_m)
                                        anuncio_mov_letra = letra_m
                                        anuncio_mov_conf = conf_m
                                        anuncio_mov_hasta = ahora + 1.0
                                        ventana.clear()
                                        candidata = None
                                        bloqueada = None

                                en_movimiento = False
                                secuencia_mov = []
                                mov_quieto_desde = None

                    # --- Detección de señas estáticas (cuando no está trazando) ---
                    if ahora < anuncio_mov_hasta:
                        suave = anuncio_mov_letra
                        confianza = anuncio_mov_conf
                        progreso = 1.0
                    elif not en_movimiento:
                        valores = np.array([normalizar(mano)], dtype=np.float32)
                        probabilidades = clasificador.predict_proba(valores)[0]
                        mejor = int(np.argmax(probabilidades))
                        confianza = float(probabilidades[mejor])

                        if confianza >= CONFIANZA_MIN:
                            ventana.append(str(clasificador.classes_[mejor]))
                        else:
                            ventana.append(None)

                        cuenta = Counter(v for v in ventana if v)
                        if cuenta:
                            letra, votos = cuenta.most_common(1)[0]
                            if votos >= VOTOS_MIN:
                                suave = letra

                        if suave is None:
                            candidata = None
                        else:
                            if suave != candidata:
                                candidata = suave
                                desde = ahora
                                if suave != bloqueada:
                                    bloqueada = None
                            if suave == bloqueada:
                                progreso = 1.0
                            else:
                                progreso = min((ahora - desde) / SEGUNDOS_FIJAR, 1.0)
                                if progreso >= 1.0:
                                    aplicar_sena(suave)
                                    bloqueada = suave
                else:
                    ausentes += 1
                    ventana.clear()
                    candidata = None
                    if sin_mano_desde is None:
                        sin_mano_desde = ahora
                    if en_movimiento and ausentes <= MAX_PERDIDOS_TRAZO:
                        # Tolera breves fotogramas borrosos durante un trazo rápido
                        dibujar_trazo(frame, secuencia_mov)
                    else:
                        mano_ant = None
                        t_ant = None
                        mano_desde = None
                        en_movimiento = False
                        secuencia_mov = []
                        mov_quieto_desde = None

                        # Espacio automático tras SEGUNDOS_ESPACIO sin mano
                        with bloqueo:
                            puede_espacio = bool(estado["palabra"]) and not estado["palabra"].endswith(" ")
                        if puede_espacio:
                            transcurrido = ahora - sin_mano_desde
                            if transcurrido >= SEGUNDOS_ESPACIO:
                                with bloqueo:
                                    if estado["palabra"] and not estado["palabra"].endswith(" "):
                                        estado["palabra"] += " "
                                progreso = 0.0
                                espacio_en = 0.0
                            else:
                                progreso = min(transcurrido / SEGUNDOS_ESPACIO, 1.0)
                                espacio_en = max(SEGUNDOS_ESPACIO - transcurrido, 0.0)
                    if ausentes >= AUSENTES_REARMAR:
                        bloqueada = None

                vista = cv2.resize(frame, (VIDEO_ANCHO, VIDEO_ALTO))
                vista = cv2.cvtColor(vista, cv2.COLOR_BGR2RGB)

                frames += 1
                with bloqueo:
                    estado["letra"] = suave or ""
                    estado["confianza"] = confianza
                    estado["progreso"] = progreso
                    estado["mano"] = hay_mano
                    estado["trazando"] = en_movimiento
                    estado["espacio_en"] = espacio_en
                    estado["fps"] = frames / max(time.time() - inicio, 1e-6)
                    buf["rgb"] = vista
                    buf["n"] += 1
    finally:
        cap.release()
        parar.set()


class Ventana:
    def __init__(self, raiz, completa=False):
        self.raiz = raiz
        self.ultimo_n = -1
        raiz.title("Traductor de lenguaje de señas")
        raiz.configure(bg=FONDO)
        raiz.geometry("1000x640")
        raiz.columnconfigure(0, weight=1)
        raiz.rowconfigure(1, weight=1)

        # --- Fila superior: video + letra detectada ---
        superior = tk.Frame(raiz, bg=FONDO)
        superior.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        superior.columnconfigure(1, weight=1)

        foto_negra = ImageTk.PhotoImage(
            Image.new("RGB", (VIDEO_ANCHO, VIDEO_ALTO), (0, 0, 0))
        )
        self.video = tk.Label(
            superior, bg="black", image=foto_negra,
            width=VIDEO_ANCHO, height=VIDEO_ALTO
        )
        self.video.image = foto_negra
        self.video.grid(row=0, column=0, sticky="nw")

        panel = tk.Frame(superior, bg=TARJETA)
        panel.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        panel.columnconfigure(0, weight=1)

        tk.Label(panel, text="LETRA DETECTADA", bg=TARJETA, fg=SUAVE,
                 font=("DejaVu Sans", 10)).grid(row=0, column=0, pady=(14, 0))
        self.letra = tk.Label(panel, text="—", bg=TARJETA, fg=ACENTO,
                              font=("DejaVu Sans", 84, "bold"))
        self.letra.grid(row=1, column=0, pady=4)
        self.conf = tk.Label(panel, text="Muestra la mano a la cámara",
                             bg=TARJETA, fg=SUAVE, font=("DejaVu Sans", 12))
        self.conf.grid(row=2, column=0)

        self.barra_ancho = 240
        self.barra = tk.Canvas(panel, width=self.barra_ancho, height=14,
                               bg="#2a2e37", highlightthickness=0)
        self.barra.grid(row=3, column=0, pady=14)
        self.relleno = self.barra.create_rectangle(0, 0, 0, 14, fill=ACENTO, width=0)

        self.fps = tk.Label(panel, text="", bg=TARJETA, fg=SUAVE,
                            font=("DejaVu Sans", 10))
        self.fps.grid(row=4, column=0, pady=(0, 10))

        # --- Palabra ---
        centro = tk.Frame(raiz, bg=TARJETA)
        centro.grid(row=1, column=0, sticky="nsew", padx=12, pady=6)
        centro.columnconfigure(0, weight=1)
        centro.rowconfigure(1, weight=1)

        tk.Label(centro, text="PALABRA", bg=TARJETA, fg=SUAVE,
                 font=("DejaVu Sans", 10)).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 0))
        self.palabra = tk.Label(centro, text="", bg=TARJETA, fg=TEXTO,
                                font=("DejaVu Sans", 48, "bold"),
                                anchor="w", justify="left", wraplength=900)
        self.palabra.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 10))
        self.palabra.bind(
            "<Configure>", lambda e: self.palabra.config(wraplength=max(e.width - 20, 100))
        )

        # --- Botones ---
        botones = tk.Frame(raiz, bg=FONDO)
        botones.grid(row=2, column=0, sticky="ew", padx=12, pady=(6, 12))
        for texto, accion in (
            ("Espacio", self.espacio),
            ("Borrar letra", self.borrar),
            ("Limpiar", self.limpiar),
            ("Pantalla completa", self.alternar_completa),
            ("Salir", self.salir),
        ):
            tk.Button(botones, text=texto, command=accion, bg=TARJETA, fg=TEXTO,
                      activebackground="#2a2e37", activeforeground=TEXTO,
                      relief="flat", padx=14, pady=8,
                      font=("DejaVu Sans", 11)).pack(side="left", padx=(0, 8))

        # --- Teclas ---
        raiz.bind("<space>", lambda e: self.espacio())
        raiz.bind("<BackSpace>", lambda e: self.borrar())
        raiz.bind("<Delete>", lambda e: self.limpiar())
        raiz.bind("<c>", lambda e: self.limpiar())
        raiz.bind("<F11>", lambda e: self.alternar_completa())
        raiz.bind("<Escape>", lambda e: raiz.attributes("-fullscreen", False))
        raiz.bind("<q>", lambda e: self.salir())
        raiz.protocol("WM_DELETE_WINDOW", self.salir)

        if completa:
            raiz.attributes("-fullscreen", True)

        self.refrescar()

    # --- Acciones sobre la palabra ---
    def espacio(self):
        with bloqueo:
            if estado["palabra"] and not estado["palabra"].endswith(" "):
                estado["palabra"] += " "

    def borrar(self):
        with bloqueo:
            estado["palabra"] = estado["palabra"][:-1]

    def limpiar(self):
        with bloqueo:
            estado["palabra"] = ""

    def alternar_completa(self):
        actual = bool(self.raiz.attributes("-fullscreen"))
        self.raiz.attributes("-fullscreen", not actual)

    def salir(self):
        parar.set()
        self.raiz.destroy()

    # --- Actualización de la pantalla ---
    def refrescar(self):
        with bloqueo:
            s = dict(estado)
            rgb = buf["rgb"]
            n = buf["n"]

        if s["error"]:
            self.conf.config(text=s["error"], fg="#f87171")

        if rgb is not None and n != self.ultimo_n:
            self.ultimo_n = n
            foto = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video.config(image=foto, width=VIDEO_ANCHO, height=VIDEO_ALTO)
            self.video.image = foto  # evita que se libere la imagen

        if not s["error"]:
            texto_letra = s["letra"] or ("…" if s["mano"] else "—")
            tam_fuente = 84 if len(texto_letra) <= 2 else 34
            self.letra.config(text=texto_letra, font=("DejaVu Sans", tam_fuente, "bold"))
            if s["trazando"]:
                self.conf.config(text="Trazando movimiento…", fg=ACENTO)
            elif s["mano"]:
                self.conf.config(
                    text=f"Confianza: {round(s['confianza'] * 100)} %", fg=SUAVE
                )
            elif s["espacio_en"] > 0:
                self.conf.config(
                    text=f"Espacio automático en {s['espacio_en']:.1f} s", fg=ACENTO
                )
            else:
                self.conf.config(text="Muestra la mano a la cámara", fg=SUAVE)

        self.barra.coords(self.relleno, 0, 0, int(self.barra_ancho * s["progreso"]), 14)
        self.fps.config(text=f"{s['fps']:.1f} FPS")

        cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
        self.palabra.config(text=s["palabra"] + cursor)

        if parar.is_set() and s["error"]:
            # Deja visible el error unos segundos antes de seguir
            pass
        self.raiz.after(40, self.refrescar)


if __name__ == "__main__":
    print("Señas estáticas:", ", ".join(str(c) for c in paquete["clases"]))
    if clases_mov:
        print("Señas con movimiento:", ", ".join(clases_mov))
    else:
        print("Señas con movimiento: ninguna (ejecuta entrenar_movimiento.py cuando las captures)")
    completa = len(sys.argv) > 1 and sys.argv[1].lower().startswith("comp")

    hilo = threading.Thread(target=bucle, daemon=True)
    hilo.start()

    raiz = tk.Tk()
    Ventana(raiz, completa=completa)
    try:
        raiz.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        parar.set()
        print("Fin.")
