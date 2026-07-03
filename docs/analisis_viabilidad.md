# Análisis de Viabilidad: Estimación de Desperdicio de Comida mediante Visión Computacional

Este documento evalúa la viabilidad técnica y operativa del proyecto propuesto para determinar el porcentaje de comida desperdiciada en las charolas (bandejas) del comedor de la **Universidad Nacional del Centro del Perú (UNCP)** utilizando visión artificial.

---

## 1. Resumen de Viabilidad
El proyecto es **altamente viable** tanto a nivel de hardware como de software. Las tecnologías de segmentación semántica actuales permiten resolver este problema con precisión, y el hardware de desarrollo disponible supera los requisitos mínimos para entrenar y ejecutar prototipos rápidos.

---

## 2. Análisis del Hardware Disponible

Tu laptop cuenta con especificaciones excelentes para el desarrollo de Inteligencia Artificial a nivel de prototipo y mediana escala:

| Componente | Especificaciones | Rol en el Proyecto | Viabilidad |
| :--- | :--- | :--- | :--- |
| **CPU** | AMD Ryzen 7 Serie 5000 (8 núcleos / 16 hilos) | Preprocesamiento de imágenes, aumentación de datos (data augmentation) en tiempo de ejecución, y carga de datos (*data loaders*). | **Excelente**. Permite procesar lotes de imágenes en paralelo rápidamente. |
| **GPU** | Nvidia RTX 3060 (Laptops usualmente tienen 6 GB VRAM) | Aceleración de entrenamiento mediante CUDA. Procesamiento de tensores y cálculo de gradientes del modelo U-Net. | **Muy Buena**. 6 GB de VRAM son más que suficientes para modelos ligeros como Smaller U-Net con resoluciones de imagen moderadas (ej. $256 \times 256$ o $512 \times 512$). |

### Recomendaciones de Configuración:
*   **API de Aceleración**: Utiliza **CUDA 11.8 / 12.x** junto con **cuDNN** para aprovechar al máximo los núcleos Tensor de tu RTX 3060.
*   **Framework**: **PyTorch** o **TensorFlow/Keras**. PyTorch suele ser preferido en el ámbito académico por su flexibilidad y facilidad de depuración de arquitecturas personalizadas como U-Net.
*   **Gestión de Memoria**: Si usas imágenes de $512 \times 512$, un tamaño de lote (*batch size*) de **16 o 32** debería caber perfectamente en tus 6 GB de VRAM sin lanzar errores de *Out of Memory (OOM)*.

---

## 3. Evaluación del Modelo: Smaller U-Net

El modelo **Smaller U-Net** (o una versión simplificada de la arquitectura clásica de U-Net) es una elección muy acertada para comenzar un prototipo por las siguientes razones:

```mermaid
graph TD
    A[Imagen de Charola Entrada] --> B[Encoder: Contracción/Características]
    B --> C[Bottleneck]
    C --> D[Decoder: Expansión/Resolución]
    B -.->|Conexiones de Salto - Skip Connections| D
    D --> E[Máscara de Segmentación Salida]
```

### Ventajas de Smaller U-Net para este Proyecto:
1.  **Segmentación Precisa a Nivel de Píxel**: A diferencia de la detección de objetos (bounding boxes), U-Net clasifica cada píxel de la imagen (ej. píxel = comida, píxel = charola, píxel = fondo). Esto permite calcular el área exacta de las sobras.
2.  **Bajo Costo Computacional**: Al reducir el número de canales o capas del U-Net estándar, el modelo entrena en minutos en tu RTX 3060, permitiéndote iterar muy rápido.
3.  **Conexiones de Salto (Skip Connections)**: Ayudan a retener detalles espaciales finos (como pequeños granos de arroz o restos finos de comida) que se perderían en redes de clasificación comunes.

### Estrategia Sugerida:
Si notas que un *Smaller U-Net* diseñado desde cero tiene problemas para generalizar debido a la variabilidad de la comida, puedes optar por un **U-Net con Encoder Preentrenado** (Transfer Learning):
*   Usa un encoder ligero como **MobileNetV2** o **ResNet18** preentrenado con ImageNet y conéctalo al decodificador de U-Net. Esto acelerará drásticamente la convergencia y requerirá menos imágenes para obtener buena precisión.

---

## 4. Definición del Dataset (Cantidad y Características)

Para estimar el desperdicio, la red necesita aprender a distinguir entre **comida (sobras)** y **charola/plato/cubiertos**. Esto es una **segmentación binaria o multi-clase** (Clase 0: Fondo/Charola, Clase 1: Sobras de Comida).

### ¿Cuántas imágenes necesitas?

La cantidad de imágenes requerida depende de la complejidad y de la técnica de entrenamiento:

| Enfoque | Cantidad Recomendada | Notas |
| :--- | :--- | :--- |
| **Desde Cero (Smaller U-Net puro)** | **800 a 1,500 imágenes** | Requiere una recolección exhaustiva en el comedor y etiquetado manual riguroso. |
| **Con Transfer Learning (Encoder preentrenado)** | **300 a 600 imágenes** | **Recomendado para el prototipo**. El encoder ya sabe detectar bordes, texturas y formas; solo debe aprender a reconocer sobras de comida vs. plástico de charola. |
| **Con Aumento de Datos Agresivo** | **200 a 400 imágenes originales** | Se aplican rotaciones, zooms, cambios de brillo y distorsiones para multiplicar artificialmente el dataset x10. |

> [!IMPORTANT]
> En visión computacional para comida, la **calidad y diversidad** del dataset es más importante que la cantidad bruta. 500 imágenes bien etiquetadas con diferente iluminación y tipos de menús darán mejor resultado que 2,000 imágenes idénticas.

### Recomendaciones para la Recolección del Dataset:
1.  **Ángulo Fijo (Cenital)**: Toma las fotos completamente desde arriba (vista *top-down*). Esto estandariza la perspectiva y facilita enormemente el cálculo del porcentaje de área ocupada.
2.  **Variabilidad de Iluminación**: Toma fotos a diferentes horas (almuerzo, cena) o bajo distintas condiciones de luz del comedor de la UNCP.
3.  **Estado de la Comida**: Incluye platos completamente vacíos, platos a medio comer y platos casi llenos.
4.  **Etiquetado (Anotación)**: 
    *   Usa herramientas gratuitas como **Labelme** (local), **CVAT** o **Roboflow** (web) para dibujar polígonos alrededor de las sobras de comida.
    *   Genera máscaras binarias donde $255$ (blanco) represente la comida y $0$ (negro) represente el plato/charola/fondo.

---

## 5. Algoritmo para Estimar el Porcentaje de Desperdicio

Una vez que el modelo Smaller U-Net está entrenado, el cálculo del desperdicio en una charola se realiza mediante procesamiento geométrico de la máscara resultante:

1.  **Segmentación de la Charola / Platos**: Primero, puedes usar umbralización por color o un modelo simple para detectar el área útil de los platos donde se sirve la comida (ej. $A_{total}$ en píxeles).
2.  **Segmentación de las Sobras**: El modelo Smaller U-Net predecirá la máscara de la comida restante ($A_{comida}$ en píxeles).
3.  **Cálculo del Porcentaje**:
    $$\% \text{ Desperdicio} = \left( \frac{\text{Píxeles de comida detectados } (A_{comida})}{\text{Píxeles totales del plato/charola } (A_{total})} \right) \times 100$$

> [!TIP]
> Si deseas ser aún más preciso, puedes hacer un pesaje de control con una balanza física para un subconjunto de muestras. Así podrás correlacionar la métrica de **porcentaje de área de desperdicio** con el **peso real en gramos** mediante una regresión lineal simple.

---

## 6. Siguientes Pasos Recomendados

1.  **Diseño de la Estación de Captura**: Coloca un soporte para celular/cámara sobre el área donde los estudiantes dejan sus charolas en el comedor de la UNCP para asegurar fotos consistentes y cenitales.
2.  **Plan Piloto de Recolección (1 semana)**: Captura alrededor de 300 fotos de charolas post-consumo.
3.  **Etiquetado**: Dedica unas horas a etiquetar las imágenes en Labelme o Roboflow.
4.  **Desarrollo del Prototipo**: Implementa el Smaller U-Net en PyTorch y realiza las pruebas de entrenamiento usando la GPU RTX 3060.

---

## 7. Estado Actual del Proyecto (Julio 2026)

El prototipo ha superado la fase de viabilidad y se encuentra en estado **entrenado y funcional**. A continuación, un resumen del estado actual:

### Modelos entrenados

Se han completado dos rondas de entrenamiento (50 épocas cada una) con la arquitectura *Smaller U-Net + MobileNetV2*. Los pesos entrenados están **versionados en el repositorio** para facilitar la reproducibilidad:

| Versión | Archivo | Val mIoU | Val DPA |
|---------|---------|----------|---------|
| v1 (referencia) | `checkpoints/best_model_v1.pth` | — | — |
| v2 (actual) | `checkpoints/best_model.pth` | 0.4943 | 0.9823 |

### Resultados visuales

Las visualizaciones de predicción generadas cada 5 épocas durante el entrenamiento están disponibles en `results/` (v2) y `results/resultados_v1/` (v1). Las curvas de entrenamiento (`training_curves.png`) reflejan una convergencia estable con DPA > 0.98 en validación.

### Gestión segura de credenciales

Las credenciales de Roboflow (API Key, workspace, proyecto) se gestionan mediante variables de entorno a través de un archivo `.env` local (excluido de Git). El archivo `.env.example` en la raíz del repositorio sirve como plantilla. Consulta la sección [Configuración de credenciales](../README.md#-configuración-de-credenciales) del README para instrucciones detalladas.

