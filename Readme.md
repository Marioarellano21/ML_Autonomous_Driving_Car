# 🚗 Coche Autónomo con NEAT

Un sistema de conducción autónoma que utiliza algoritmos evolutivos NEAT (NeuroEvolution of Augmenting Topologies) para entrenar redes neuronales que aprenden a navegar por pistas de carreras sin supervisión humana.

<img width="1536" height="1024" alt="architecture" src="https://github.com/user-attachments/assets/a063bc7f-25c9-4c34-83bc-e76e2379918e" />


## ✨ Características Principales

- **🧬 Algoritmo NEAT**: Evolución de topologías de redes neuronales aumentadas
- **🎮 Simulación Visual**: Entorno gráfico realista con Pygame
- **📊 Sensores Inteligentes**: Sistema de 5 sensores de distancia para detección de obstáculos
- **🏁 Detección Automática**: Identificación automática del punto de inicio en las pistas
- **💾 Modelo Persistente**: Guardado y carga de los mejores genomas entrenados
- **📈 Estadísticas en Tiempo Real**: Monitoreo del progreso durante el entrenamiento

## 🛠️ Tecnologías Utilizadas

- **Python 3.8+**: Lenguaje principal
- **NEAT-Python**: Algoritmos evolutivos
- **Pygame**: Motor gráfico y simulación
- **NumPy**: Computación numérica
- **Pickle**: Serialización de modelos

## 📋 Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)
- Sistema operativo: Windows, macOS, Linux

## ⚙️ Instalación

### 1. Clonar el repositorio
```bash
git clone https://github.com/BootcampXperience/ML_Autonomous_Driving_Car.git
cd ML_Autonomous_Driving_Car
```

### 2. Crear entorno virtual
```bash
# En Windows
python -m venv venv
venv\Scripts\activate

# En macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

Si no tienes el archivo `requirements.txt`, instala manualmente:
```bash
pip install neat-python pygame numpy
```

### 4. Verificar estructura de archivos
Asegúrate de tener esta estructura:
```
coche-autonomo-neat/
├── images/
│   ├── track1.png
│   ├── track2.png
│   ├── track3.png
│   ├── track4.png
│   ├── track5.png
│   ├── track6.png
│   └── coche.png
├── car_manual.py
├── car_train.py
├── car_test.py
├── config-feedforward.txt
├── requirements.txt
└── README.md
```

## 🚀 Uso del Sistema

### 1. Prueba Manual (Recomendado para empezar)
Primero, familiarízate con el comportamiento del coche:
```bash
python car_manual.py
```
**Controles:**
- `↑`: Acelerar
- `←`: Girar izquierda  
- `→`: Girar derecha
- `SPACE`: Reiniciar posición
- `ESC`: Salir

### 2. Entrenamiento con NEAT
Ejecuta el entrenamiento evolutivo:
```bash
python car_train.py
```

**Durante el entrenamiento:**
- `S`: Mostrar/ocultar sensores del mejor coche
- `ESC`: Detener entrenamiento

**Parámetros principales (modificables en el código):**
- `MAX_GENERACIONES = 10`: Número máximo de generaciones
- `VELOCIDAD_COCHE = 3`: Velocidad del vehículo
- `FPS = 120`: Frames por segundo de la simulación

### 3. Probar el Modelo Entrenado
Una vez completado el entrenamiento:
```bash
python car_test.py
```

## 📊 Interpretación de Resultados

### Métricas de Entrenamiento
- **Fitness**: Distancia recorrida sin colisión (mayor = mejor)
- **Generación**: Iteración actual del algoritmo evolutivo
- **Coches Vivos**: Número de individuos activos en la generación
- **Mejor Fitness Histórico**: Record máximo alcanzado

### Archivos Generados
- `ganador.pkl`: Mejor genoma encontrado (entrenamiento exitoso)
- `ganador-estancado.pkl`: Mejor genoma antes de extinción
- Ambos pueden ser utilizados con `car_test.py`

### Criterios de Éxito
Un buen modelo debería:
- Recorrer largas distancias sin colisionar (>1000 unidades)
- Navegar curvas de forma suave
- Reaccionar apropiadamente a los sensores
- Mostrar comportamiento consistente entre ejecuciones

## 🎛️ Configuración Avanzada

### Archivo config-feedforward.txt
Parámetros clave del algoritmo NEAT:

```ini
[NEAT]
pop_size = 50                    # Tamaño de población
fitness_threshold = 50000        # Umbral de fitness objetivo

[DefaultGenome]
num_inputs = 5                   # Número de sensores
num_outputs = 1                  # Salida de control (-1: derecha, +1: izquierda)
conn_add_prob = 0.8             # Probabilidad de añadir conexión
node_add_prob = 0.5             # Probabilidad de añadir nodo
```

### Personalización de Pistas
Para usar tus propias pistas:
1. Crea imagen PNG con fondo verde (34, 139, 34)
2. Pista en gris (80, 80, 80)
3. Línea de salida en rojo (255, 0, 0)
4. Modifica `NOMBRE_PISTA` en los archivos

## 🔧 Solución de Problemas

### Problemas Comunes

**Error: "No se encontró la línea de salida"**
- Verifica que tu pista tenga píxeles rojos (255, 0, 0) como línea de salida

**Rendimiento lento**
- Reduce `FPS` en el código
- Disminuye `pop_size` en la configuración

**Extinción completa**
- Aumenta `pop_size`
- Ajusta tasas de mutación en `config-feedforward.txt`

**El coche no mejora**
- Verifica que `VELOCIDAD_COCHE` no sea muy alta
- Ajusta `UMBRAL_DECISION_IA` para sensibilidad de giro

## 📚 Conceptos Clave

### NEAT (NeuroEvolution of Augmenting Topologies)
- **Evolución**: Mejora generaciones de redes neuronales
- **Topología**: Estructura de la red puede cambiar
- **Fitness**: Evaluación basada en distancia recorrida
- **Especiación**: Protección de innovaciones estructurales

### Sensores del Coche
- **5 sensores**: -90°, -45°, 0°, +45°, +90°
- **Rango**: 0-350 píxeles de distancia
- **Función**: Detectar proximidad a bordes de pista

## 🎓 Propósito Educativo

Este proyecto está diseñado para demostrar:
- Algoritmos evolutivos en acción
- Aplicaciones de machine learning en robótica
- Programación de simulaciones físicas
- Conceptos de inteligencia artificial aplicada

---

⭐ Si este proyecto te ayuda en tu aprendizaje, ¡no olvides darle una estrella en GitHub!
