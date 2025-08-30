# 📖 Diccionario de Parámetros NEAT

## Guía completa de todos los parámetros de configuración para NEAT-Python

---

## 🧬 Sección [NEAT]

### Parámetros Básicos de Algoritmo

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `fitness_criterion` | string | Criterio para evaluar fitness | `max`, `min`, `mean` | Determina si buscar máximo o mínimo fitness |
| `fitness_threshold` | float | Fitness objetivo para detener entrenamiento | `50000`, `100000` | Meta a alcanzar antes de parar |
| `pop_size` | int | Tamaño de población por generación | `50`, `100`, `200` | Más población = más diversidad pero más lento |
| `reset_on_extinction` | bool | Reiniciar si todas las especies se extinguen | `True`, `False` | `False` = continuar con supervivientes |

---

## 🧠 Sección [DefaultGenome]

### Arquitectura de Red

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `num_inputs` | int | Número de nodos de entrada | `3`, `5`, `10` | Debe coincidir con datos de entrada |
| `num_outputs` | int | Número de nodos de salida | `1`, `2`, `4` | Debe coincidir con acciones posibles |
| `num_hidden` | int | Neuronas ocultas iniciales | `0`, `2`, `5` | 0 = empezar simple |
| `feed_forward` | bool | Red feedforward vs recurrente | `True`, `False` | `True` = sin bucles internos |
| `initial_connection` | string | Conectividad inicial | `full_direct`, `partial_direct`, `unconnected` | Qué tan conectada empieza |

### Funciones de Activación

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `activation_default` | string | Función de activación por defecto | `tanh`, `sigmoid`, `relu` | Comportamiento no-lineal |
| `activation_mutate_rate` | float | Probabilidad de cambiar activación | `0.0`, `0.1`, `0.2` | Qué tan seguido cambia |
| `activation_options` | list | Funciones disponibles | `tanh`, `sigmoid`, `relu`, `softplus` | Variedad permitida |

**Funciones disponibles:**
- `tanh`: Salida [-1, 1] - Buena para control direccional
- `sigmoid`: Salida [0, 1] - Buena para probabilidades  
- `relu`: Salida [0, ∞) - Popular en deep learning
- `softplus`: Salida (0, ∞) - Versión suave de ReLU

### Agregación de Señales

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `aggregation_default` | string | Cómo combinar entradas | `sum`, `product`, `max`, `min` | Método de combinación |
| `aggregation_mutate_rate` | float | Prob. cambiar agregación | `0.0`, `0.05` | Raramente se cambia |
| `aggregation_options` | list | Métodos disponibles | `sum`, `product`, `max` | Variedad permitida |

### Sesgos (Bias)

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `bias_init_mean` | float | Valor inicial promedio | `0.0`, `1.0` | Centro de distribución |
| `bias_init_stdev` | float | Desviación estándar inicial | `1.0`, `0.5` | Variabilidad inicial |
| `bias_max_value` | float | Valor máximo permitido | `30.0`, `10.0` | Límite superior |
| `bias_min_value` | float | Valor mínimo permitido | `-30.0`, `-10.0` | Límite inferior |
| `bias_mutate_power` | float | Magnitud de mutación | `0.5`, `1.0` | Qué tanto puede cambiar |
| `bias_mutate_rate` | float | Probabilidad de mutar | `0.7`, `0.5` | Frecuencia de cambios |
| `bias_replace_rate` | float | Prob. reemplazar completamente | `0.1`, `0.05` | Cambios drásticos |

### Compatibilidad Genética

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `compatibility_disjoint_coefficient` | float | Peso de genes disjuntos | `1.0`, `2.0` | Penalización por genes diferentes |
| `compatibility_weight_coefficient` | float | Peso de diferencias en pesos | `0.5`, `1.0` | Penalización por pesos diferentes |

### Conexiones

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `conn_add_prob` | float | Prob. añadir conexión | `0.8`, `0.5`, `0.2` | Crecimiento de complejidad |
| `conn_delete_prob` | float | Prob. eliminar conexión | `0.2`, `0.1` | Poda de red |
| `enabled_default` | bool | Conexiones activas por defecto | `True` | Estado inicial |
| `enabled_mutate_rate` | float | Prob. activar/desactivar | `0.01`, `0.05` | Cambios de estado |

### Nodos (Neuronas)

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `node_add_prob` | float | Prob. añadir neurona | `0.5`, `0.2`, `0.8` | Crecimiento de red |
| `node_delete_prob` | float | Prob. eliminar neurona | `0.2`, `0.1` | Simplificación |

### Pesos de Conexión

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `weight_init_mean` | float | Peso inicial promedio | `0.0` | Centro de distribución |
| `weight_init_stdev` | float | Desviación estándar inicial | `1.0`, `0.5` | Variabilidad inicial |
| `weight_max_value` | float | Peso máximo permitido | `30.0`, `10.0` | Límite superior |
| `weight_min_value` | float | Peso mínimo permitido | `-30.0`, `-10.0` | Límite inferior |
| `weight_mutate_power` | float | Magnitud de mutación | `1.0`, `0.5` | Cambios graduales |
| `weight_mutate_rate` | float | Probabilidad de mutar peso | `0.9`, `0.8` | Muy frecuente |
| `weight_replace_rate` | float | Prob. reemplazar peso | `0.2`, `0.1` | Cambios drásticos |

### Respuesta (Response)

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `response_init_mean` | float | Respuesta inicial promedio | `1.0` | Multiplicador de señal |
| `response_init_stdev` | float | Desviación estándar | `0.0` | Sin variación típicamente |
| `response_max_value` | float | Respuesta máxima | `30.0` | Límite de amplificación |
| `response_min_value` | float | Respuesta mínima | `-30.0` | Límite de atenuación |
| `response_mutate_power` | float | Magnitud de mutación | `0.0` | Raramente se muta |
| `response_mutate_rate` | float | Prob. mutar respuesta | `0.0` | Raramente se muta |
| `response_replace_rate` | float | Prob. reemplazar respuesta | `0.0` | Raramente se cambia |

---

## 👥 Sección [DefaultReproduction]

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `elitism` | int | Mejores individuos que pasan directo | `2`, `5`, `10` | Preserva lo mejor |
| `survival_threshold` | float | Fracción de población que sobrevive | `0.2`, `0.3` | 20% = solo los mejores |
| `min_species_size` | int | Tamaño mínimo de especie | `2`, `1` | Protección contra extinción |

---

## 🏷️ Sección [DefaultSpeciesSet]

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `compatibility_threshold` | float | Umbral para formar especies | `3.0`, `2.0`, `4.0` | Separación genética |

**Nota:** Menor umbral = más especies (más diversidad), mayor umbral = menos especies (más homogeneidad)

---

## 🔄 Sección [DefaultStagnation]

| Parámetro | Tipo | Descripción | Valores Comunes | Impacto |
|-----------|------|-------------|----------------|---------|
| `species_fitness_func` | string | Función para evaluar especie | `max`, `mean`, `median` | Criterio de progreso |
| `max_stagnation` | int | Generaciones sin mejora antes de eliminar | `30`, `15`, `50` | Paciencia con especies |

---

## 🎯 Configuraciones Recomendadas por Escenario

### 🚗 **Conducción Autónoma (Nuestro Proyecto)**
```ini
[NEAT]
pop_size = 50
fitness_threshold = 50000

[DefaultGenome]
num_inputs = 5                   # 5 sensores
num_outputs = 1                  # 1 control direccional
activation_default = tanh        # Bueno para control [-1,1]
conn_add_prob = 0.8             # Crecimiento moderado
node_add_prob = 0.5             # Complejidad gradual
weight_mutate_rate = 0.9        # Ajuste fino frecuente
```

### 🎮 **Videojuegos (Acciones Discretas)**  
```ini
num_outputs = 4                  # Arriba, Abajo, Izq, Der
activation_default = sigmoid     # Probabilidades [0,1]
conn_add_prob = 0.3             # Crecimiento conservador
fitness_threshold = 1000000     # Meta muy alta
```

### 🤖 **Control de Robot**
```ini
num_inputs = 10                  # Muchos sensores
num_outputs = 2                  # Motor izq/der
response_mutate_rate = 0.1      # Ajustar sensibilidad
bias_mutate_rate = 0.5          # Menos cambios en bias
```

### 🧪 **Experimento Científico**
```ini
pop_size = 200                   # Población grande
max_stagnation = 100            # Mucha paciencia
elitism = 10                    # Preservar más élite
compatibility_threshold = 2.0    # Más especies
```

---

## ⚠️ Errores Comunes y Soluciones

### Error: Extinción Completa
**Síntomas:** `CompleteExtinctionException`
**Causas y soluciones:**
```ini
# Mutación muy agresiva
weight_mutate_rate = 0.5        # Reducir de 0.9
conn_add_prob = 0.3            # Reducir de 0.8

# Selección muy estricta  
survival_threshold = 0.3        # Aumentar de 0.2
min_species_size = 3           # Aumentar de 2
```

### Error: Sin Mejora
**Síntomas:** Fitness estancado por muchas generaciones
**Soluciones:**
```ini
# Aumentar diversidad
pop_size = 100                  # Doblar población
compatibility_threshold = 2.0   # Más especies
conn_add_prob = 0.9            # Más innovación

# Parámetros de mutación
weight_mutate_power = 1.5      # Cambios más grandes
node_add_prob = 0.8            # Más complejidad
```

### Error: Overfitting
**Síntomas:** Muy bueno en entrenamiento, malo en prueba
**Soluciones:**
```ini
# Simplificar red
initial_connection = partial_direct
conn_delete_prob = 0.3         # Más poda
node_delete_prob = 0.3         # Simplicidad

# Regularización implícita
max_stagnation = 20            # Menos paciencia
elitism = 1                    # Menos élite
```

---

## 🔧 Herramientas de Debugging

### Visualizar Evolución
```python
# En tu código de entrenamiento
import neat.reporting

# Añadir reporters
stats = neat.StatisticsReporter()
pop.add_reporter(stats)
pop.add_reporter(neat.Checkpointer(5))  # Guardar cada 5 gen
```

### Analizar Genoma Ganador
```python
import neat.graphs

# Visualizar red neuronal
neat.graphs.draw_net(config, ganador, view=True)

# Estadísticas de complejidad
print(f"Nodos: {len(ganador.nodes)}")
print(f"Conexiones: {len(ganador.connections)}")
```

---

## 📚 Referencias y Recursos

- **Paper Original**: [Evolving Neural Networks through Augmenting Topologies](http://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf)
- **Documentación NEAT-Python**: [https://neat-python.readthedocs.io/](https://neat-python.readthedocs.io/)
- **Ejemplos Avanzados**: [https://github.com/CodeReclaimers/neat-python/tree/master/examples](https://github.com/CodeReclaimers/neat-python/tree/master/examples)

---

💡 **Consejo Final**: Empieza con parámetros conservadores y ajusta gradualmente. NEAT es poderoso pero sensible a la configuración.