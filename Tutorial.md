# 🎓 Tutorial: Coche Autónomo con NEAT

## Introducción

Este tutorial te guiará paso a paso para entender y implementar un sistema de conducción autónoma utilizando algoritmos evolutivos NEAT. Aprenderás desde los conceptos básicos hasta la implementación completa de un coche que aprende a conducir por sí mismo.

## 📚 Conceptos Fundamentales

### ¿Qué es NEAT?

**NEAT** (NeuroEvolution of Augmenting Topologies) es un algoritmo evolutivo que:
- Evoluciona tanto los pesos como la estructura de las redes neuronales
- No requiere datos de entrenamiento etiquetados
- Aprende a través de prueba y error (como los humanos)
- Protege las innovaciones estructurales mediante especiación

### ¿Cómo aprende el coche?

1. **Población inicial**: 50 coches con cerebros aleatorios
2. **Evaluación**: Cada coche intenta recorrer la pista
3. **Selección**: Los mejores coches se reproducen
4. **Mutación**: Los descendientes tienen variaciones
5. **Repetición**: El proceso continúa por generaciones

---

## 🚗 Etapa 1: Comprensión del Vehículo

### Archivo: `car_manual.py`

Este script te permite controlar manualmente el coche para entender su comportamiento.

#### ¿Qué hace este código?

```python
# 1. CONFIGURACIÓN INICIAL
ANCHO_PANTALLA = 1280    # Tamaño de ventana
ALTO_PANTALLA = 720
FPS = 120                # Velocidad de simulación
```

#### La Clase Coche

```python
class Coche:
    def __init__(self):
        # Configuración inicial del vehículo
        self.velocidad = 4           # Velocidad constante
        self.angulo = 0              # Dirección inicial
        self.vivo = True             # Estado del coche
```

#### Funciones Clave

1. **`encontrar_punto_de_inicio()`**: Busca automáticamente la línea roja en la pista para posicionar el coche
2. **`mover()`**: Calcula nueva posición basada en ángulo y velocidad
3. **`rotar()`**: Cambia la dirección del coche
4. **`comprobar_colision()`**: Detecta si el coche salió de la pista
5. **`actualizar_sensores()`**: Calcula distancias a los bordes

#### Ejecución Paso a Paso

```bash
# 1. Ejecutar el simulador manual
python car_manual.py

# 2. Experimentar con controles
# ↑ = acelerar, ← → = girar, SPACE = reiniciar

# 3. Observar comportamiento de sensores
# Líneas amarillas = sensores de distancia
# Puntos rojos = donde detectan obstáculos
```

#### Ejercicio Práctico

1. Ejecuta `car_manual.py`
2. Intenta completar una vuelta completa
3. Observa cómo responden los sensores en las curvas
4. Nota la diferencia entre giros suaves y bruscos

---

## 🧬 Etapa 2: Entrenamiento Evolutivo

### Archivo: `car_train.py`

Aquí es donde ocurre la magia del aprendizaje automático.

#### Parámetros de Entrenamiento

```python
# CONFIGURACIÓN MODIFICABLE
VELOCIDAD_COCHE = 3              # Velocidad óptima para aprendizaje
VELOCIDAD_ROTACION = 7           # Grados de giro por frame
MAX_GENERACIONES = 10            # Límite de generaciones
UMBRAL_DECISION_IA = 0.5         # Sensibilidad para tomar decisiones
```

#### El Cerebro del Coche

```python
def eval_genomes(genomes, config):
    # Para cada genoma en la población:
    for _, genome in genomes:
        # 1. Crear un coche
        coche = Coche()
        
        # 2. Crear una red neuronal desde el genoma
        red = neat.nn.FeedForwardNetwork.create(genome, config)
        
        # 3. Evaluar rendimiento
        while coche.vivo:
            # Obtener datos de sensores
            sensores = coche.distancias_sensores
            
            # IA toma decisión
            output = red.activate(tuple(sensores))
            
            # Convertir decisión en acción
            if output[0] > UMBRAL_DECISION_IA:
                coche.rotar(izquierda=True)
            elif output[0] < -UMBRAL_DECISION_IA:
                coche.rotar(derecha=True)
```

#### Proceso de Evolución

1. **Inicialización**: 50 cerebros aleatorios
2. **Evaluación**: Cada cerebro controla un coche
3. **Fitness**: Distancia recorrida = puntuación
4. **Selección**: Los mejores sobreviven
5. **Reproducción**: Crear nueva generación
6. **Mutación**: Pequeños cambios aleatorios

#### Configuración NEAT (`config-feedforward.txt`)

```ini
[NEAT]
pop_size = 50                    # 50 coches por generación
fitness_threshold = 50000        # Meta de fitness

[DefaultGenome]
num_inputs = 5                   # 5 sensores de entrada
num_outputs = 1                  # 1 salida de control
conn_add_prob = 0.8             # 80% prob. de añadir conexión
node_add_prob = 0.5             # 50% prob. de añadir neurona
```

#### Ejecución del Entrenamiento

```bash
# 1. Iniciar entrenamiento
python car_train.py

# 2. Observar evolución
# - Generación actual
# - Coches vivos
# - Mejor fitness actual vs histórico

# 3. Controles durante entrenamiento
# S = mostrar sensores del mejor coche
# ESC = detener entrenamiento

# 4. Archivos generados
# ganador.pkl = mejor cerebro entrenado
```

#### ¿Qué buscar durante el entrenamiento?

- **Primeras generaciones**: Movimiento errático, colisiones rápidas
- **Generaciones medias**: Algunos coches empiezan a seguir la pista
- **Generaciones tardías**: Comportamiento suave y eficiente

---

## 🧪 Etapa 3: Análisis de Configuración

### Archivo: `config-feedforward.txt`

Este archivo controla cómo evoluciona la IA.

#### Secciones Principales

```ini
[NEAT]
fitness_criterion = max          # Buscar máximo fitness
pop_size = 50                   # Tamaño de población
reset_on_extinction = False     # No reiniciar si se extinguen

[DefaultGenome]
# ENTRADAS Y SALIDAS
num_inputs = 5                  # 5 sensores (-90°, -45°, 0°, +45°, +90°)
num_outputs = 1                 # 1 control (izq/der)

# FUNCIÓN DE ACTIVACIÓN
activation_default = tanh       # Función tanh (-1 a 1)
activation_mutate_rate = 0.1    # 10% prob. cambiar activación

# CONEXIONES
conn_add_prob = 0.8            # 80% prob. añadir conexión
conn_delete_prob = 0.2         # 20% prob. eliminar conexión

# NODOS (NEURONAS)
node_add_prob = 0.5            # 50% prob. añadir neurona
node_delete_prob = 0.2         # 20% prob. eliminar neurona
```

#### Parámetros Críticos para Modificar

```ini
# PARA ENTRENAMIENTOS MÁS LARGOS
pop_size = 100                 # Más diversidad

# PARA EVOLUCIÓN MÁS CONSERVADORA
conn_add_prob = 0.3            # Menos conexiones nuevas
node_add_prob = 0.2            # Menos neuronas nuevas

# PARA EVOLUCIÓN MÁS AGRESIVA
weight_mutate_rate = 0.9       # Más cambios en pesos
bias_mutate_rate = 0.7         # Más cambios en sesgos
```

---

## 🏆 Etapa 4: Prueba del Campeón

### Archivo: `car_test.py`

Aquí pruebas el mejor cerebro entrenado.

#### ¿Qué hace este script?

```python
# 1. CARGAR CONFIGURACIÓN Y GENOMA
config = neat.config.Config(...)
with open('ganador.pkl', 'rb') as f:
    ganador = pickle.load(f)

# 2. CREAR RED NEURONAL
red = neat.nn.FeedForwardNetwork.create(ganador, config)

# 3. USAR LA IA ENTRENADA
while coche.vivo:
    # Obtener sensores
    sensores = coche.distancias_sensores
    
    # IA decide
    output = red.activate(tuple(sensores))
    
    # Actuar basado en decisión
    if output[0] > UMBRAL_DECISION_IA:
        coche.rotar(izquierda=True)
```

#### Ejecución y Análisis

```bash
# 1. Probar el modelo entrenado
python car_test.py

# 2. Observar comportamiento
# - ¿Toma curvas suavemente?
# - ¿Reacciona bien a obstáculos?
# - ¿Mantiene velocidad constante?

# 3. Métricas importantes
# - Distancia recorrida
# - Tiempo de supervivencia
# - Suavidad de movimientos
```

---

## 🔬 Etapa 5: Experimentación Avanzada

### Modificaciones Recomendadas

#### 1. Cambiar Parámetros del Coche

```python
# En car_train.py
VELOCIDAD_COCHE = 5              # Más rápido = más difícil
VELOCIDAD_ROTACION = 10          # Giros más bruscos
DISTANCIA_MAX_SENSOR = 300       # Sensores de menor alcance
```

#### 2. Ajustar Algoritmo NEAT

```ini
# En config-feedforward.txt
pop_size = 100                   # Población más grande
max_stagnation = 50              # Más paciencia antes de eliminar especies
```

#### 3. Modificar Sistema de Sensores

```python
# Añadir más sensores
ANGULOS_SENSORES = [-135, -90, -45, 0, 45, 90, 135]  # 7 sensores
```

#### 4. Crear Pistas Personalizadas

1. **Editor de imágenes**: GIMP, Photoshop, Paint.NET
2. **Colores exactos**:
   - Fondo: RGB(34, 139, 34) - Verde
   - Pista: RGB(80, 80, 80) - Gris
   - Salida: RGB(255, 0, 0) - Rojo
3. **Guardar como PNG** en carpeta `images/`

---

## 📊 Etapa 6: Análisis de Resultados

### Métricas de Éxito

#### Fitness por Generación
- **Generación 1-3**: 50-200 (aprendizaje básico)
- **Generación 4-6**: 200-800 (mejora notable)
- **Generación 7-10**: 800+ (comportamiento refinado)

#### Comportamientos Esperados

**Temprana (Gen 1-3)**:
```
❌ Movimientos erráticos
❌ Colisiones inmediatas  
❌ Giros constantes sin sentido
```

**Media (Gen 4-6)**:
```
⚠️ Sigue paredes básicamente
⚠️ Giros bruscos pero efectivos
⚠️ Algunos completan secciones largas
```

**Tardía (Gen 7-10)**:
```
✅ Navegación suave
✅ Anticipación de curvas
✅ Uso eficiente de sensores
✅ Velocidad constante optimizada
```

### Problemas Comunes y Soluciones

#### Problema: "Extinción Completa"
```bash
# Síntomas: Todas las especies mueren
# Causa: Parámetros demasiado agresivos
# Solución: 
# - Aumentar pop_size
# - Reducir mutation_rates
# - Aumentar max_stagnation
```

#### Problema: "No mejora después de Gen 5"
```bash
# Síntomas: Fitness se estanca
# Causa: Falta diversidad genética
# Solución:
# - Aumentar conn_add_prob
# - Reducir compatibility_threshold
# - Aumentar species_fitness_func
```

#### Problema: "Coches muy lentos"
```bash
# Síntomas: Movimiento demasiado cauteloso
# Causa: UMBRAL_DECISION_IA muy alto
# Solución:
# - Reducir UMBRAL_DECISION_IA a 0.3
# - Aumentar VELOCIDAD_COCHE
```

---

## 🚀 Proyectos de Extensión

### Nivel Principiante
1. **Múltiples pistas**: Entrenar en track1.png, probar en track6.png
2. **Visualización mejorada**: Añadir gráficas de fitness en tiempo real
3. **Diferentes velocidades**: Comparar entrenamiento rápido vs lento

### Nivel Intermedio
4. **Sistema de recompensas**: Bonificar por mantener velocidad alta
5. **Checkpoints**: Añadir puntos intermedios en la pista
6. **Sensores adaptativos**: Cambiar alcance de sensores dinámicamente

### Nivel Avanzado
7. **Multi-objetivo**: Optimizar velocidad Y seguridad simultáneamente
8. **Aprendizaje por transferencia**: Usar modelo entrenado como base
9. **Comparación con Deep Learning**: Implementar CNN para comparar

---

## 🎯 Conclusión

Has aprendido a:

✅ **Implementar algoritmos evolutivos** para resolver problemas complejos
✅ **Crear simulaciones físicas** con detección de colisiones
✅ **Entrenar sistemas autónomos** sin datos etiquetados  
✅ **Optimizar hiperparámetros** para mejor rendimiento
✅ **Analizar resultados** de machine learning

### Próximos Pasos

1. **Experimenta** con diferentes configuraciones
2. **Crea** tus propias pistas desafiantes
3. **Documenta** tus experimentos y resultados
4. **Comparte** tus mejores modelos entrenados
5. **Explora** otros algoritmos evolutivos (NSGA-II, CMA-ES)

### Recursos Adicionales

- [Documentación NEAT-Python](https://neat-python.readthedocs.io/)
- [Tutorial Pygame](https://pygame-tutorials.readthedocs.io/)
- [Artículo original NEAT](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)

---

¡Felicidades! 🎉 Ahora tienes las herramientas para crear tus propios sistemas de IA evolutiva.