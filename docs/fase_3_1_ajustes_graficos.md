# Fase 3.1 - Ajustes de visualizacion del Panel Ejecutivo

Esta fase fortalece los graficos del Panel Ejecutivo para muestras pequenas y
para registros historicos sin contexto operativo. No modifica el pipeline de
inferencia, los checkpoints, el esquema CSV ni la persistencia.

## Denominadores

- Area respecto a la imagen: porcentaje visual de cada clase de alimento sobre
  la imagen evaluada.
- Participacion dentro del alimento detectado: promedio visual de cada alimento
  dividido entre la suma de los promedios de arroz, papa, pollo y salsa.

Ningun porcentaje debe interpretarse como gramos, kilogramos, peso real ni
cantidad servida. Son proporciones visuales estimadas por segmentacion.

## Reglas de muestras pequenas

- Sin registros: se muestra un estado vacio y no se renderizan ejes vacios.
- Un dia con registros: la tendencia diaria se muestra como tarjeta informativa.
- Una o dos clases predominantes observadas: se evita una barra grande y se
  muestra una tarjeta de resumen.
- Un solo menu o turno con datos: se muestra una tarjeta de resumen.
- Periodo anterior ausente: no se muestra comparacion de barras; se informa que
  todavia no existe periodo comparable.

## Graficos ajustados

- Tendencia diaria: agrupa por fecha, muestra etiquetas como `10 jul.` y evita
  horas o milisegundos en el eje.
- Clases predominantes: usa frecuencias enteras, colores fijos y excluye fondo.
- Comparacion de periodos: solo compara cuando existen periodo actual y anterior.
- Promedio por alimento: ordena de mayor a menor y permite cambiar el
  denominador visual.
- Promedio por menu y turno: excluye valores no registrados, muestra n y evita
  afirmaciones causales.

