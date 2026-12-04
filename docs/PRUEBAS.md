# Plan y registro de pruebas

No se incluyen resultados medidos en este documento. Completar la tabla con pruebas realizadas en el hardware real.

## Entorno de prueba

- Raspberry Pi: 4 (completar RAM).
- Sistema operativo: [distribución, versión y kernel].
- Python: [versión].
- Cámara: [modelo].
- Versiones de librerías: [salida de `pip freeze`].

## Casos de prueba

| ID | Prueba | Procedimiento | Resultado esperado | Resultado observado |
|---|---|---|---|---|
| P01 | Detección de mano | Mostrar una mano a la cámara | Detectar landmarks | Pendiente |
| P02 | Clasificación estática | Mostrar cada seña entrenada | Mostrar etiqueta correcta | Pendiente |
| P03 | Clasificación dinámica | Realizar cada trazo entrenado | Mostrar etiqueta correcta | Pendiente |
| P04 | Pérdida de cámara | Desconectar la cámara durante la ejecución | Gestionar el fallo sin bloquear indefinidamente | Pendiente |
| P05 | Interfaz | Abrir y cerrar la ventana | Mostrar video y liberar recursos al salir | Pendiente |

## Registro de rendimiento

| Fecha | Modo | FPS | CPU (%) | RAM (MB) | Latencia (ms) | Observaciones |
|---|---|---:|---:|---:|---:|---|
| [AAAA-MM-DD] | [estático/dinámico/integrado] | Pendiente | Pendiente | Pendiente | Pendiente | Pendiente |

Indicar cómo se midieron CPU, memoria, FPS y latencia para que los resultados sean repetibles.
