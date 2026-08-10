# Functions Regression C++

## Descripción

Este proyecto lo hice el 09/08/26 porque estaba aburrido.

Por un trabajo de física de primero de bachillerato, vi que en GeoGebra que existía la posibilidad de hallar funciones mediante selección para una determinada tabla de valores de 'x' e 'y'.

Estaba justo estudiando las redes neuronales convolucionales y me di cuenta que podía resolverse con distintas regresiones con cálculo de derivadas que ya había aprendido de las capas densas.

Por cada distinta función intentamos predecir valores, calculamos el error y luego aplicamos la derivada con un learning_rate ademas de el optimizador ADAM (RMSPROP y MOMENTUM).

---

## Data set para comparar las funciones (del -1 al 3)

```cpp
std::vector x = {-1, 0, 2, 3};
std::vector y = {-3, -1, 3, 5};
```

---

## Dataset para las funciones del 2 al 3

este dataset es para las siguientes funciones (del 2 al 3):

la de crecimiento no llega a negativos ni de x ni de y

la exponencial no llega a negativos de la y

la logaritmica no llega a negativos de la x

```cpp
std::vector x = {2, 3};
std::vector y = {3, 5};
```

---

## Posibles funciones a seleccionar

```text
QUAD: Ax**2 + Bx + C (cuadrática)
LN: A * ln(x) + B (logaritmo natural)
LINEAR: Ax + B (linear)
SEN: A * sin(B * x + C) + D (sinusoidal)
POT: A * B ** x (crecimiento)
EXP: A * x ** B (exponencial)
```

---

## Comparación en GeoGebra

Luego de conseguir los valores aproximados para cada una los coloque en el mismo GeoGebra para ver como 5 funciones no lineales pueden aproximar un conjunto de datos lineales y en la extensión de la funcion no ser capaces de extrapolar correctamente. Fuera de los datos entrenados los grafos toman rumbos separados, mientras más te alejas más es la diferencia y es lo que sucede en cualquier IA entrenada en una secuencia de datos, fuera de ella puede tener un comportamiento que parece irregular, y por esto mismo es importante la arquitectura de las funciones en la IA y probarla prediciendo nuevos datos.

---

## Imágenes

Se pueden ver 3 imagenes:


### Muy cerca

![Funciones muy cerca](funcionesdesdemuycerca.png)


### Cerca

![Funciones cerca](funcionesdesdecerca.png)


### Lejos

![Funciones lejos](funcionesdesdelejos.png)


---

## Resultados

En algunas que fueron entrenadas se pueden ver valores aproximados a los otorgados del -1 al 3, o algunas otras del 2 al 3.

Se puede ver como se alinean con la recta roja de la función real y como se alejan fuera de los datos.

---

## Código fuente

En main.cpp esta el código fuente de todo este cálculo imitando a las IAs para predecir distintas funciones.

---

## Optimización

Usa RMSProp (historial cuadrático de gradientes para un nuevo learning rate)

Usa Momentum (historial de velocidad de los gradientes)

Usa Adam (correctivo de inicialización para RMSProp y Momentum)

Usa minibatch (capacidad de aprender de promedio recortando por conjuntos pequeños los datos de la tabla)

---

## Función train()

La función train() recibe los vectores de float inputs (x), outputs (y), la cantidad de épocas de entrenamiento y una funcion que recibe con los nombres ya mostrados:

```text
quad, ln, linear, sen, pot, exp
```

Esta función train devuelve un vector de 4 valores float que son los parámetros A, B, C, D.

La única función que usa todos los parametros es la función sinusoidal. Si la función que ingresas no tiene tantos parámetros no importa, porque no los toca.

La linear usa 2 parámetros y si haces un train(x, y, 1000, linear) devolverá 2 parámetros (A y B) con valores que aproximan tus datos, los otros valores (C y D) estarán naturalmente en 0.1 que es la inicialización global de cada parámetro.

---

## Añadir tus propias funciones

Puedes añadir tus propias funciones agregando el cálculo de derivadas devolviendo los parámetros correspondientes y el cálculo de tu función para hacer un "forward" y conseguir el error MSE.

Si quieres más parámetros que 4, solamente debes agregarlos,

```cpp
std::vector parameters = {0.1,0.1,0.1,0.1,0.1,0.1}
```

-> ahora train devuelve 6 parámetros (A, B, C, D, E, F).
