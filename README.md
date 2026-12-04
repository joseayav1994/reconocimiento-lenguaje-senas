# Reconocimiento de lenguaje de señas — Raspberry Pi 4

Proyecto académico grupal desarrollado en Python para reconocer señas manuales estáticas y señas que requieren movimiento, usando la cámara, MediaPipe Hand Landmarker y clasificadores Random Forest de scikit-learn.

**Estado:** desarrollo e integración. Este repositorio contiene los scripts y los archivos de modelo entregados por el equipo. La ejecución debe validarse en la Raspberry Pi 4 y con la cámara que se utilizará en la demostración.

## 1. ¿Qué hace el sistema?

El flujo implementado en los códigos es:

1. Captura fotogramas desde una cámara con OpenCV.
2. MediaPipe Hand Landmarker detecta una mano y obtiene 21 puntos de referencia.
3. Para señas estáticas, el código normaliza los puntos y construye 63 características.
4. Para señas dinámicas, se extraen características de la forma de la mano y de la trayectoria del movimiento (204 valores).
5. Un clasificador Random Forest entrenado con scikit-learn predice la etiqueta.
6. `senas_pantalla.py` presenta la cámara, la letra detectada y el texto que se va formando mediante una interfaz Tkinter.

La clasificación estática y la clasificación dinámica se entrenan por separado.

## 2. Estructura

```text
.
├── data/
│   ├── previas/                 # Imágenes de referencia de señas estáticas
│   ├── previas_movimiento/      # Imágenes de trayectorias dinámicas
│   ├── senas.csv                # Se genera al capturar señas estáticas
│   └── movimientos.csv          # Se genera al capturar señas dinámicas
├── docs/
│   ├── ARQUITECTURA.md
│   └── PRUEBAS.md
├── models/
│   ├── hand_landmarker.task
│   ├── modelo_senas.joblib
│   └── modelo_movimiento.joblib
├── src/
│   ├── captura_datos.py
│   ├── entrenar.py
│   ├── probar_letras.py
│   ├── senas_reconocer.py
│   ├── captura_movimiento.py
│   ├── entrenar_movimiento.py
│   └── senas_pantalla.py
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
```

Los CSV y las imágenes de captura se generan localmente en `data/`. No se incluyeron datos de entrenamiento en el archivo entregado originalmente.

## 3. Archivos principales

| Archivo | Función |
|---|---|
| `captura_datos.py` | Captura muestras de señas estáticas y las guarda en `data/senas.csv`. |
| `entrenar.py` | Entrena el Random Forest estático y guarda `models/modelo_senas.joblib`. |
| `probar_letras.py` | Muestra en terminal las predicciones y probabilidades del modelo estático. |
| `senas_reconocer.py` | Reconoce señas estáticas en vivo por terminal. |
| `captura_movimiento.py` | Captura repeticiones de señas dinámicas en `data/movimientos.csv`. |
| `entrenar_movimiento.py` | Entrena el clasificador dinámico y guarda `models/modelo_movimiento.joblib`. |
| `senas_pantalla.py` | Integra reconocimiento estático y dinámico en una interfaz gráfica. |

## 4. Requisitos

- Raspberry Pi 4.
- Raspberry Pi OS de 64 bits recomendado; confirmar compatibilidad de las versiones de paquetes con la imagen instalada.
- Cámara USB o cámara compatible y habilitada.
- Python 3 y `pip`.
- Entorno gráfico para ejecutar la interfaz Tkinter.
- Conexión a Internet durante la instalación de dependencias; el reconocimiento en ejecución utiliza los archivos locales del repositorio.

Dependencias Python declaradas en `requirements.txt`: OpenCV, MediaPipe, NumPy, scikit-learn, joblib y Pillow. Tkinter puede requerir instalación desde los paquetes del sistema operativo.

## 5. Instalación

Desde la carpeta raíz del repositorio:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip python3-tk
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si alguna biblioteca no dispone de una versión compatible con la versión de Python de la Raspberry Pi OS instalada, revisar la versión del sistema y la matriz de compatibilidad del paquete antes de cambiar versiones. Registrar en `docs/PRUEBAS.md` las versiones que funcionaron en el equipo real.

## 6. Ejecución

Ejecutar los comandos desde la raíz del repositorio y con el entorno virtual activado.

### Reconocimiento integrado con interfaz gráfica

```bash
python src/senas_pantalla.py
```

Pantalla completa:

```bash
python src/senas_pantalla.py completa
```

La interfaz utiliza `models/hand_landmarker.task` y `models/modelo_senas.joblib`. Si existe `models/modelo_movimiento.joblib`, también carga el clasificador de señas dinámicas.

### Reconocimiento estático por terminal

```bash
python src/senas_reconocer.py
```

### Diagnóstico del clasificador estático

```bash
python src/probar_letras.py
```

Para evaluar una letra concreta:

```bash
python src/probar_letras.py A
```

### Capturar y entrenar señas estáticas

Ejemplo para capturar 150 muestras de la seña A:

```bash
python src/captura_datos.py A 150
```

Repetir para cada etiqueta que el equipo haya definido. Después:

```bash
python src/entrenar.py
```

El entrenamiento requiere al menos dos clases y un mínimo de 10 muestras por clase, según las validaciones del script.

### Capturar y entrenar señas dinámicas

Ejemplo para capturar 25 repeticiones de J:

```bash
python src/captura_movimiento.py J 25
```

Repetir para cada seña dinámica que se vaya a reconocer y entrenar:

```bash
python src/entrenar_movimiento.py
```

El entrenamiento requiere al menos dos clases dinámicas y un mínimo de 8 repeticiones por clase.

## 7. Datos y modelos

- `models/hand_landmarker.task` es el recurso de MediaPipe utilizado para detectar los puntos de la mano.
- `models/modelo_senas.joblib` es el clasificador estático ya entregado por el equipo.
- `models/modelo_movimiento.joblib` es el clasificador dinámico ya entregado por el equipo.
- `data/senas.csv` y `data/movimientos.csv` se crean al realizar nuevas capturas.

Los modelos `.joblib` deben cargarse únicamente desde fuentes confiables, porque la deserialización con joblib/pickle puede ejecutar código. Mantener control de versiones de los modelos y registrar con qué datos y dependencias se entrenaron.

## 8. Consideraciones de Sistemas Operativos

Documentar y medir en la Raspberry Pi 4:

- Distribución y versión de Raspberry Pi OS y versión de kernel.
- Versión de Python y dependencias instaladas.
- Acceso a cámara, permisos y dispositivo reconocido por Linux.
- Procesos e hilos que utiliza la aplicación.
- Uso de CPU y memoria RAM durante el reconocimiento.
- FPS y latencia observados.
- Comportamiento al cerrar la aplicación y liberar la cámara.
- Diferencias entre ejecutar el programa en el computador de desarrollo y en la Raspberry Pi.

## 9. Seguridad, privacidad y licencias

Antes de publicar el repositorio como público, confirmar que todos los integrantes autorizan la publicación del código y de los modelos. No subir imágenes o videos identificables de participantes sin consentimiento. Revisar las condiciones de licencia del modelo `hand_landmarker.task`, de los datos y de cualquier recurso de terceros.

## 10. Equipo

| Integrante | Responsabilidad |
|---|---|
| [Nombre del integrante 1] | [Responsabilidad] |
| [Nombre del integrante 2] | [Responsabilidad] |
| [Nombre del integrante 3] | [Responsabilidad] |

## 11. Historial de cambios

Registrar los avances mediante commits descriptivos. Ejemplos:

- `docs: documenta arquitectura inicial`
- `feat: agrega captura de señas estáticas`
- `feat: integra clasificador de movimientos`
- `fix: corrige acceso a cámara en Raspberry Pi 4`
- `test: registra mediciones de rendimiento`
