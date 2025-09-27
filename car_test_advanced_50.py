import pygame
import neat
import os
import pickle
import sys

# --- CONFIGURACIÓN ---
NOMBRE_ARCHIVO_GANADOR = 'campeon-ultima-generacion.pkl'  # Cambiar por el que quieras probar
PISTA_DE_PRUEBA = 'track6.png'
FPS_DEMO = 120
### CAMBIO MINIMO ###
NUM_COCHES = 50

# Color de la meta (bloque morado)
COLOR_META = (140, 82, 255)  # #8c52ff

# --- IMPORTAR DE car_train_advanced ---
try:
    from car_train_advanced import (
        Coche, 
        encontrar_punto_de_inicio, 
        ANCHO_PANTALLA, 
        ALTO_PANTALLA, 
        font_pequeña,
        MOSTRAR_SENSORES_DEBUG,
        VELOCIDADES_DISPONIBLES,
        UMBRAL_DECISION_DIRECCION,
        UMBRAL_DECISION_VELOCIDAD
    )
except ImportError as e:
    print(f"Error: Asegúrate de que car_train_advanced.py esté en la misma carpeta.")
    print(f"Detalles del error: {e}")
    sys.exit()

def comprobar_meta(coche, pista_surface):
    """
    Verifica si el coche ha llegado a la meta (bloque morado).
    """
    # Obtener la posición del centro del coche
    center_x, center_y = int(coche.posicion[0]), int(coche.posicion[1])
    
    # Verificar límites de la pantalla
    if (0 <= center_x < pista_surface.get_width() and 
        0 <= center_y < pista_surface.get_height()):
        
        # Obtener el color del pixel en la posición del coche
        color_pixel = pista_surface.get_at((center_x, center_y))
        
        # Verificar si es el color de la meta
        if color_pixel[:3] == COLOR_META:
            return True
    
    return False

def run_demo(config_path, genome_path, track_path):
    """
    Ejecuta una demostración del mejor genoma entrenado en una pista específica.
    """
    # Verificar que los archivos existan
    if not os.path.exists(config_path):
        print(f"Error: No se encuentra el archivo de configuración: {config_path}")
        return
    
    if not os.path.exists(genome_path):
        print(f"Error: No se encuentra el archivo del genoma: {genome_path}")
        return
    
    if not os.path.exists(track_path):
        print(f"Error: No se encuentra la pista: {track_path}")
        return

    # Cargar configuración NEAT
    try:
        config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction,
                                    neat.DefaultSpeciesSet, neat.DefaultStagnation,
                                    config_path)
    except Exception as e:
        print(f"Error cargando configuración NEAT: {e}")
        return

    # Cargar genoma ganador
    try:
        with open(genome_path, "rb") as f:
            ganador = pickle.load(f)
    except Exception as e:
        print(f"Error cargando el genoma: {e}")
        return

    # Crear red neuronal (una sola para todos los coches)
    try:
        net = neat.nn.FeedForwardNetwork.create(ganador, config)
    except Exception as e:
        print(f"Error creando la red neuronal: {e}")
        return

    # Configurar Pygame
    pygame.init()
    pantalla = pygame.display.set_mode((ANCHO_PANTALLA, ALTO_PANTALLA))
    pygame.display.set_caption(f"Prueba Campeón ({NUM_COCHES} coches) - {os.path.basename(track_path)}")
    reloj = pygame.time.Clock()

    # Cargar pista y encontrar inicio
    try:
        pista_surface = pygame.image.load(track_path).convert()
        pos_inicial, angulo_inicial = encontrar_punto_de_inicio(pista_surface)
    except Exception as e:
        print(f"Error cargando la pista o encontrando el punto de inicio: {e}")
        pygame.quit()
        return

    ### CAMBIO MINIMO ###
    # Crear una lista de coches en lugar de uno solo
    coches = [Coche() for _ in range(NUM_COCHES)]
    for coche in coches:
        coche.reset_para_nueva_pista(pos_inicial, angulo_inicial)
        # Agregar atributo para marcar si llegó a la meta
        coche.llego_a_meta = False
    
    # Variables para estadísticas
    tiempo_inicio = pygame.time.get_ticks()
    mostrar_sensores = False

    print("\n" + "="*50)
    print(f"🚗 DEMOSTRACIÓN CON {NUM_COCHES} COCHES INICIADA")
    print("="*50)
    print("Controles:")
    print("  - S: Mostrar/ocultar sensores (del primer coche vivo)")
    print("  - ESC o cerrar ventana: Salir")
    print("="*50)

    # Bucle principal
    corriendo = True
    
    ### CAMBIO MINIMO ###
    # El bucle se ejecuta mientras haya al menos un coche vivo
    while corriendo and any(c.vivo for c in coches):
        
        # Manejar eventos
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                corriendo = False
            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_s:
                    mostrar_sensores = not mostrar_sensores
                elif evento.key == pygame.K_ESCAPE:
                    corriendo = False

        # Dibujar la pista una vez por frame
        pantalla.blit(pista_surface, (0, 0))

        ### CAMBIO MINIMO ###
        # Bucle para actualizar, mover y dibujar cada coche
        for coche in coches:
            # Si el coche ya ha chocado, no hacemos nada con él
            if not coche.vivo:
                continue

            # Actualizar sensores del coche
            coche.actualizar_sensores(pista_surface)
            
            # Obtener decisión de la IA
            try:
                output = net.activate(tuple(coche.distancias_sensores))
                
                if output[0] > UMBRAL_DECISION_DIRECCION:
                    coche.rotar(izquierda=True)
                elif output[0] < -UMBRAL_DECISION_DIRECCION:
                    coche.rotar(derecha=True)
                
                if len(output) > 1:
                    if output[1] < -UMBRAL_DECISION_VELOCIDAD:
                        coche.cambiar_velocidad(0)
                    elif output[1] > UMBRAL_DECISION_VELOCIDAD:
                        coche.cambiar_velocidad(2)
                    else:
                        coche.cambiar_velocidad(1)
                
            except Exception as e:
                print(f"Error en la activación de la red neuronal: {e}")
                coche.vivo = False # Si hay un error, el coche choca
                continue
            
            # Mover y verificar colisión
            coche.mover()
            coche.comprobar_colision(pista_surface)
            
            # Verificar si llegó a la meta (solo si sigue vivo)
            if coche.vivo and comprobar_meta(coche, pista_surface):
                coche.llego_a_meta = True
                coche.vivo = False  # Marcar como no vivo para que no siga procesándose

            # Dibujar el coche
            coche.dibujar(pantalla, es_mejor=False)

        # Dibujar sensores si está activado (solo para el primer coche vivo para evitar caos visual)
        if mostrar_sensores:
            primer_coche_vivo = next((c for c in coches if c.vivo), None)
            if primer_coche_vivo:
                primer_coche_vivo.dibujar_sensores(pantalla)

        # Mostrar estadísticas
        tiempo_actual = pygame.time.get_ticks() - tiempo_inicio
        mostrar_estadisticas_demo(pantalla, coches, tiempo_actual, ganador)

        pygame.display.flip()
        reloj.tick(FPS_DEMO)
    
    # Mostrar resultado final
    tiempo_total = pygame.time.get_ticks() - tiempo_inicio
    max_distancia = 0
    if coches: # Asegurarse de que la lista de coches no está vacía
        max_distancia = max(c.distancia_recorrida for c in coches)

    print("\n" + "="*50)
    print("📊 RESULTADO FINAL")
    print("="*50)
    
    if not any(c.vivo for c in coches):
        print(f"💥 ¡Todos los coches terminaron!")
    else:
        print(f"ℹ️ Simulación finalizada por el usuario.")
    
    coches_en_meta = sum(1 for c in coches if c.llego_a_meta)
    print(f"🏁 Pista: {os.path.basename(track_path)}")
    print(f"🧬 ID del genoma: {ganador.key} (Fitness: {ganador.fitness:.1f})")
    print(f"⏱️ Tiempo de simulación: {tiempo_total/1000:.1f} segundos")
    print(f"📏 Distancia máxima recorrida: {int(max_distancia)} píxeles")
    print(f"🚗 Coches que llegaron a la meta: {coches_en_meta}/{NUM_COCHES}")
    print("="*50)

    pygame.quit()

### CAMBIO MINIMO ###
# Modificada la función original para aceptar una lista de coches
def mostrar_estadisticas_demo(pantalla, lista_coches, tiempo_ms, genoma):
    """
    Muestra estadísticas en tiempo real durante la demostración.
    """
    y_offset = 10
    
    # Contar coches que siguen vivos
    coches_vivos = sum(1 for c in lista_coches if c.vivo)

    # Información del genoma
    texto_id = font_pequeña.render(f"Genoma ID: {genoma.key} | Fitness: {int(genoma.fitness)}", True, (255, 255, 255))
    pantalla.blit(texto_id, (10, y_offset))
    y_offset += 25
    
    # Estadísticas de la simulación
    texto_tiempo = font_pequeña.render(f"Tiempo: {tiempo_ms / 1000:.1f}s", True, (255, 255, 0))
    pantalla.blit(texto_tiempo, (10, y_offset))
    y_offset += 25
    
    # Conteo de coches activos
    texto_vivos = font_pequeña.render(f"Coches Activos: {coches_vivos} / {NUM_COCHES}", True, (0, 255, 0))
    pantalla.blit(texto_vivos, (10, y_offset))
    y_offset += 25
    
def listar_genomas_disponibles():
    """
    Lista todos los archivos .pkl disponibles en el directorio actual.
    """
    archivos_pkl = [f for f in os.listdir('.') if f.endswith('.pkl')]
    if not archivos_pkl:
        print("❌ No se encontraron archivos de genoma (.pkl) en el directorio actual.")
    return archivos_pkl

def main():
    # El código de main no necesita cambios.
    local_dir = os.path.dirname(__file__) if '__file__' in locals() else os.getcwd()
    config_path = os.path.join(local_dir, 'config-feedforward-advanced.txt')
    
    if not os.path.exists(config_path):
        print(f"❌ Error: No se encuentra el archivo de configuración: {config_path}")
        print("   Asegúrate de que 'config-feedforward-advanced.txt' esté en la misma carpeta.")
        return
    
    genomas_disponibles = listar_genomas_disponibles()
    if not genomas_disponibles:
        print("   Ejecuta primero car_train_advanced.py para entrenar un modelo.")
        return
    
    ganador_path = os.path.join(local_dir, NOMBRE_ARCHIVO_GANADOR)
    
    if not os.path.exists(ganador_path):
        print(f"❌ El archivo {NOMBRE_ARCHIVO_GANADOR} no existe.")
        if genomas_disponibles:
            primer_genoma = genomas_disponibles[0]
            print(f"📄 Usando el primer genoma disponible: {primer_genoma}")
            ganador_path = os.path.join(local_dir, primer_genoma)
        else:
            return
    
    pista_path = os.path.join(local_dir, PISTA_DE_PRUEBA)
    
    if not os.path.exists(pista_path):
        print(f"❌ La pista {PISTA_DE_PRUEBA} no existe.")
        pistas_disponibles = [f for f in os.listdir('.') if f.endswith('.png') and f.startswith('track')]
        if pistas_disponibles:
            pista_alternativa = pistas_disponibles[0]
            print(f"📄 Usando pista alternativa: {pista_alternativa}")
            pista_path = os.path.join(local_dir, pista_alternativa)
        else:
            print("   No se encontraron pistas (.png) en el directorio actual.")
            return
    
    run_demo(config_path, ganador_path, pista_path)

if __name__ == '__main__':
    main()