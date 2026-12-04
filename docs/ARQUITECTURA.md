# Arquitectura del sistema

## Flujo general

```text
Cámara
  |
  v
OpenCV (captura de fotogramas)
  |
  v
MediaPipe Hand Landmarker
  |
  +-----------------------------+
  |                             |
  v                             v
Señas estáticas              Señas dinámicas
21 puntos de mano            Secuencia de puntos y trayectoria
63 características           204 características
  |                             |
  v                             v
Random Forest estático       Random Forest dinámico
  |                             |
  +--------------+--------------+
                 |
                 v
       Predicción de la seña
                 |
                 v
    Interfaz Tkinter / texto formado
```

## Componentes de software

- **OpenCV:** obtiene fotogramas desde la cámara.
- **MediaPipe Tasks Hand Landmarker:** localiza una mano y entrega 21 landmarks.
- **NumPy:** organiza y transforma los vectores de características.
- **scikit-learn:** implementa los clasificadores Random Forest.
- **joblib:** guarda y carga los clasificadores entrenados.
- **Tkinter y Pillow:** presentan la interfaz gráfica y los fotogramas.

## Relación con Sistemas Operativos

La aplicación se ejecuta en Raspberry Pi OS, accede al dispositivo de cámara administrado por Linux, utiliza CPU y memoria para procesar fotogramas y ejecuta componentes de captura y presentación. `senas_pantalla.py` crea un hilo de trabajo para el procesamiento de cámara y mantiene la interfaz gráfica en el hilo principal.

Completar con el diagrama real de despliegue, el modelo exacto de cámara, la versión del sistema operativo y las mediciones obtenidas en la Raspberry Pi 4.
