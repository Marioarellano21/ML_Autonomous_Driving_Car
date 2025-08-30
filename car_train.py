import pygame
import math
import neat
import os
import pickle

# ==========================================
# VARIABLES MODIFICABLES PARA OPTIMIZACIÓN
# ==========================================

# --- PARÁMETROS DEL COCHE ---
VELOCIDAD_COCHE = 3              # Tu velocidad óptima
VELOCIDAD_ROTACION = 7           # Grados por frame de rotación

# --- PARÁMETROS DE SENSORES ---
DISTANCIA_MAX_SENSOR = 350       # Alcance máximo de sensores
ANGULOS_SENSORES = [-90, -45, 0, 45, 90]  # Tus ángulos que funcionan

# --- PARÁMETROS DE ENTRENAMIENTO ---
MAX_GENERACIONES = 10            # Número máximo de generaciones
UMBRAL_DECISION_IA = 0.5         # Umbral para decisiones de la IA
FITNESS_THRESHOLD = 50000        # Umbral más alto para no parar temprano

# --- MEJORAS VISUALES (SIN AFECTAR LÓGICA) ---
MOSTRAR_ESTADISTICAS = True      # Mostrar estadísticas detalladas
MOSTRAR_SENSORES_DEBUG = False   # Mostrar sensores (solo para debug)

# --- PARÁMETROS VISUALES ---
FPS = 120                         # Frames por segundo

# ==========================================
# VARIABLES FIJAS (NO MODIFICAR)
# ==========================================

# --- PANTALLA ---
ANCHO_PANTALLA = 1280
ALTO_PANTALLA = 720
GENERACION = -1
NOMBRE_PISTA = 'images/track6.png' 

# --- COLORES ---
COLOR_FONDO_CESPED = (34, 139, 34, 255)
COLOR_PISTA_PIXEL = (80, 80, 80, 255)
COLOR_SALIDA = (255, 0, 0, 255)
COLOR_COCHE_NORMAL = (255, 255, 255)  # Blanco normal

# --- INICIALIZACIÓN DE PYGAME ---
pygame.init()
PANTALLA = pygame.display.set_mode((ANCHO_PANTALLA, ALTO_PANTALLA))
pygame.display.set_caption("Training de Coche Autónomo con NEAT")
reloj = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 30)
font_pequeña = pygame.font.SysFont("Arial", 20)

# --- CARGAR ASSETS ---
try:
    PISTA = pygame.image.load(NOMBRE_PISTA).convert()
    COCHE_IMG = pygame.image.load('images/coche.png').convert_alpha()
except pygame.error as e:
    print(f"Error al cargar una imagen: {e}"); pygame.quit(); exit()

# --- VARIABLES PARA ESTADÍSTICAS ---
estadisticas_generacion = {
    'mejor_fitness_historico': 0,
    'mejor_fitness_actual': 0
}

# --- LÓGICA DE INICIO AUTOMÁTICO ---
def encontrar_punto_de_inicio(pista_mask):
    puntos_rojos = []
    for x in range(pista_mask.get_width()):
        for y in range(pista_mask.get_height()):
            if pista_mask.get_at((x, y)) == COLOR_SALIDA:
                puntos_rojos.append((x, y))
    
    if not puntos_rojos:
        raise ValueError("No se encontró la línea de salida (roja) en la pista.")

    x_avg = sum(p[0] for p in puntos_rojos) / len(puntos_rojos)
    y_avg = sum(p[1] for p in puntos_rojos) / len(puntos_rojos)

    punto1, punto2 = None, None
    max_dist_sq = -1
    for i in range(len(puntos_rojos)):
        for j in range(i + 1, len(puntos_rojos)):
            p1 = puntos_rojos[i]
            p2 = puntos_rojos[j]
            dist_sq = (p1[0] - p2[0])**2 + (p1[1] - p2[1])**2
            if dist_sq > max_dist_sq:
                max_dist_sq = dist_sq
                punto1, punto2 = p1, p2

    angulo_linea_rad = math.atan2(punto2[1] - punto1[1], punto2[0] - punto1[0])
    angulo_linea_deg = math.degrees(angulo_linea_rad)
    
    angulo_inicio_opcion_A = angulo_linea_deg + 90
    angulo_inicio_opcion_B = angulo_linea_deg - 90

    distancia_prueba = 30
    angulo_inicio_math = None

    for angulo_prueba in [angulo_inicio_opcion_A, angulo_inicio_opcion_B]:
        rad_prueba = math.radians(angulo_prueba)
        punto_prueba_x = int(x_avg + distancia_prueba * math.cos(rad_prueba))
        punto_prueba_y = int(y_avg + distancia_prueba * math.sin(rad_prueba))
        
        try:
            color_pixel = pista_mask.get_at((punto_prueba_x, punto_prueba_y))
            if color_pixel != COLOR_FONDO_CESPED:
                angulo_inicio_math = angulo_prueba
                break
        except IndexError:
            continue

    if angulo_inicio_math is None:
        raise ValueError("No se pudo determinar la dirección de avance desde la línea de salida.")

    angulo_final_pygame = (-angulo_inicio_math + 90) % 360
    return [x_avg, y_avg], angulo_final_pygame

# --- VARIABLE GLOBAL PARA ALMACENAR EL PUNTO DE INICIO ---
try:
    POSICION_INICIAL_GLOBAL, ANGULO_INICIAL_GLOBAL = encontrar_punto_de_inicio(PISTA)
except ValueError as e:
    print(f"Error fatal: {e}")
    pygame.quit()
    exit()

# ==========================================
# CLASE COCHE
# ==========================================

class Coche:
    def __init__(self):
        self.sprite_original = COCHE_IMG
        self.posicion = POSICION_INICIAL_GLOBAL[:]
        self.angulo = ANGULO_INICIAL_GLOBAL
        self.velocidad = VELOCIDAD_COCHE
        self.vivo = True
        self.distancia_recorrida = 0
        
        self.sprite = pygame.transform.rotozoom(self.sprite_original, self.angulo, 1)
        self.rect = self.sprite.get_rect(center=self.posicion)
        self.sensores, self.distancias_sensores = [], [0] * len(ANGULOS_SENSORES)

    def dibujar(self, pantalla, es_mejor=False):
        pantalla.blit(self.sprite, self.rect)
        
        # DEBUG: Mostrar sensores si está habilitado
        if MOSTRAR_SENSORES_DEBUG and es_mejor:
            self.dibujar_sensores(pantalla)

    def dibujar_sensores(self, pantalla):
        """Dibuja los sensores del mejor coche para debug"""
        for i, distancia in enumerate(self.distancias_sensores):
            ang_sensor = self.angulo + ANGULOS_SENSORES[i]
            x_fin = self.posicion[0] - math.sin(math.radians(ang_sensor)) * distancia
            y_fin = self.posicion[1] - math.cos(math.radians(ang_sensor)) * distancia
            
            # Color según distancia: rojo cerca, verde lejos
            intensidad = min(255, int((distancia / DISTANCIA_MAX_SENSOR) * 255))
            color = (255 - intensidad, intensidad, 0)
            
            pygame.draw.line(pantalla, color, self.posicion, (x_fin, y_fin), 2)

    def mover(self):
        if not self.vivo: return
        self.distancia_recorrida += self.velocidad
        rads = math.radians(self.angulo)
        self.posicion[1] -= math.cos(rads) * self.velocidad
        self.posicion[0] -= math.sin(rads) * self.velocidad
        self.rect.center = self.posicion

    def rotar(self, izquierda=False, derecha=False):
        if not self.vivo: return
        if izquierda: self.angulo = (self.angulo + VELOCIDAD_ROTACION) % 360
        elif derecha: self.angulo = (self.angulo - VELOCIDAD_ROTACION) % 360
        self.sprite = pygame.transform.rotozoom(self.sprite_original, self.angulo, 1)
        self.rect = self.sprite.get_rect(center=self.posicion)
        
    def comprobar_colision(self, pista_mask):
        if not self.vivo: return
        ancho, alto = self.sprite_original.get_size()
        cx, cy = self.posicion
        rad = math.radians(self.angulo)
        cos, sin = math.cos(rad), math.sin(rad)
        hw, hh = ancho / 2, alto / 2
        puntos = [(cx + hw*cos - hh*sin, cy - hw*sin - hh*cos), (cx - hw*cos - hh*sin, cy + hw*sin - hh*cos),
                  (cx - hw*cos + hh*sin, cy + hw*sin + hh*cos), (cx + hw*cos + hh*sin, cy - hw*sin + hh*cos)]
        for px, py in puntos:
            if not (0 <= px < ANCHO_PANTALLA and 0 <= py < ALTO_PANTALLA) or pista_mask.get_at((int(px), int(py))) == COLOR_FONDO_CESPED:
                self.vivo = False
                break
    
    def actualizar_sensores(self, pista_mask):
        if not self.vivo: return
        self.sensores.clear(); self.distancias_sensores = [0] * len(ANGULOS_SENSORES)
        for i, ang_sensor in enumerate(ANGULOS_SENSORES):
            longitud, ang_total = 0, self.angulo + ang_sensor
            x_ini, y_ini = int(self.posicion[0]), int(self.posicion[1])
            x_fin, y_fin = x_ini, y_ini
            while longitud < DISTANCIA_MAX_SENSOR:
                longitud += 1
                x_fin = int(x_ini - math.sin(math.radians(ang_total)) * longitud)
                y_fin = int(y_ini - math.cos(math.radians(ang_total)) * longitud)
                if not (0 <= x_fin < ANCHO_PANTALLA and 0 <= y_fin < ALTO_PANTALLA) or pista_mask.get_at((x_fin, y_fin)) == COLOR_FONDO_CESPED:
                    break
            self.distancias_sensores[i] = longitud

# ==========================================
# LÓGICA DE NEAT
# ==========================================

def eval_genomes(genomes, config):
    global GENERACION, corriendo_simulacion, estadisticas_generacion
    GENERACION += 1
    
    coches, redes, genomas_lista = [], [], []
    for _, genome in genomes:
        coches.append(Coche())
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        redes.append(net); genome.fitness = 0; genomas_lista.append(genome)

    corriendo_simulacion = True
    
    # Reiniciar estadísticas de la generación actual
    estadisticas_generacion['mejor_fitness_actual'] = 0
    
    while corriendo_simulacion and len(coches) > 0:
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                corriendo_simulacion = False
                pygame.quit()
                exit()
            elif evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_s:  # Toggle sensores
                    global MOSTRAR_SENSORES_DEBUG
                    MOSTRAR_SENSORES_DEBUG = not MOSTRAR_SENSORES_DEBUG

        PANTALLA.blit(PISTA, (0, 0))
        
        # Encontrar el mejor coche actual
        mejor_coche = None
        if coches:
            mejor_coche = max(coches, key=lambda c: c.distancia_recorrida)
        
        for i in reversed(range(len(coches))):
            coche, red, genome = coches[i], redes[i], genomas_lista[i]
            coche.actualizar_sensores(PISTA); coche.comprobar_colision(PISTA)
            
            if not coche.vivo:
                genome.fitness = coche.distancia_recorrida
                
                # Actualizar estadísticas
                if coche.distancia_recorrida > estadisticas_generacion['mejor_fitness_actual']:
                    estadisticas_generacion['mejor_fitness_actual'] = coche.distancia_recorrida
                if coche.distancia_recorrida > estadisticas_generacion['mejor_fitness_historico']:
                    estadisticas_generacion['mejor_fitness_historico'] = coche.distancia_recorrida
                    
                coches.pop(i); redes.pop(i); genomas_lista.pop(i)
                continue
                
            genome.fitness = coche.distancia_recorrida
            
            # TU LÓGICA DE IA
            output = red.activate(tuple(coche.distancias_sensores))
            if output[0] > UMBRAL_DECISION_IA: coche.rotar(izquierda=True)
            elif output[0] < -UMBRAL_DECISION_IA: coche.rotar(derecha=True)
            coche.mover()
            
            # MEJORA VISUAL: Destacar mejor coche
            es_mejor = (coche == mejor_coche)
            coche.dibujar(PANTALLA, es_mejor)

        # MEJORAS VISUALES: Estadísticas detalladas
        if MOSTRAR_ESTADISTICAS:
            mostrar_estadisticas_pantalla(coches)
            
        pygame.display.flip(); reloj.tick(FPS)

def mostrar_estadisticas_pantalla(coches):
    """Muestra estadísticas simplificadas en pantalla"""
    y_offset = 10
    
    # Información básica
    texto_gen = font.render(f"Generación: {GENERACION}", True, (255, 255, 255))
    texto_vivos = font.render(f"Coches Vivos: {len(coches)}", True, (255, 255, 255))
    PANTALLA.blit(texto_gen, (10, y_offset)); y_offset += 35
    PANTALLA.blit(texto_vivos, (10, y_offset)); y_offset += 35
    
    # Fitness actual y récord histórico
    if coches:
        mejor_actual = max(c.distancia_recorrida for c in coches)
        if mejor_actual > estadisticas_generacion['mejor_fitness_actual']:
            estadisticas_generacion['mejor_fitness_actual'] = mejor_actual
    
    texto_actual = font_pequeña.render(f"Fitness Actual: {int(estadisticas_generacion['mejor_fitness_actual'])}", True, (255, 255, 0))
    texto_historico = font_pequeña.render(f"Mejor Fitness: {int(estadisticas_generacion['mejor_fitness_historico'])}", True, (0, 255, 0))
    PANTALLA.blit(texto_actual, (10, y_offset)); y_offset += 25
    PANTALLA.blit(texto_historico, (10, y_offset)); y_offset += 25
    
    # Instrucciones
    if MOSTRAR_SENSORES_DEBUG:
        instruccion = font_pequeña.render("Presiona S para ocultar sensores", True, (255, 255, 255))
    else:
        instruccion = font_pequeña.render("Presiona S para mostrar sensores", True, (200, 200, 200))
    PANTALLA.blit(instruccion, (10, ALTO_PANTALLA - 30))

def run(config_path):
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction,
                                neat.DefaultSpeciesSet, neat.DefaultStagnation,
                                config_path)
    pop = neat.Population(config)
    pop.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    pop.add_reporter(stats)
    
    print(f"🚀 Iniciando entrenamiento con velocidad {VELOCIDAD_COCHE}")
    print(f"🎯 Fitness threshold: {FITNESS_THRESHOLD}")
    print(f"📊 Presiona 'S' durante la ejecución para mostrar/ocultar sensores")
    
    try:
        ganador = pop.run(eval_genomes, MAX_GENERACIONES)
        
        print(f"\n🎉 ¡Entrenamiento completado exitosamente!")
        print(f"🏆 Mejor fitness alcanzado: {estadisticas_generacion['mejor_fitness_historico']}")
        print(f"🧬 Mejor genoma:\n{ganador}")
        
        with open('ganador.pkl', 'wb') as f:
            pickle.dump(ganador, f)
            print("💾 Genoma guardado en 'ganador.pkl'")

    except neat.CompleteExtinctionException:
        print("\n" + "="*60)
        print("⚠️  EXTINCIÓN COMPLETA - Guardando mejor genoma")
        print("="*60)
        
        ganador_estancado = stats.best_genome()
        print(f"🏆 Mejor fitness antes de extinción: {estadisticas_generacion['mejor_fitness_historico']}")
        print(f"🧬 Genoma: {ganador_estancado}")

        with open('ganador-estancado.pkl', 'wb') as f:
            pickle.dump(ganador_estancado, f)
            print("💾 Genoma guardado en 'ganador-estancado.pkl'")

if __name__ == '__main__':
    config_path = os.path.join(os.path.dirname(__file__), 'config-feedforward.txt')
    run(config_path)