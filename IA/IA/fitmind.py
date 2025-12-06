#Avila Pineda
#Niebla Camacho

import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
import os

class FitMindIA:
    def __init__(self):
        self.le_complexion = LabelEncoder()
        self.le_objetivo = LabelEncoder()
        self.le_experiencia = LabelEncoder()
        self.modelo_rutina = None
        self.modelo_dieta = None
        self.datos_entrenamiento = None
        self.crear_datos_entrenamiento()

    def crear_datos_entrenamiento(self):
        datos = {
            'edad': [20, 25, 30, 22, 28, 35, 24, 27, 32, 26, 21, 29, 33, 23, 31,
                    19, 26, 34, 25, 28, 30, 22, 27, 35, 24, 29, 31, 26, 23, 28],
            'peso': [60, 75, 85, 65, 90, 95, 70, 80, 88, 72, 62, 78, 92, 68, 86,
                    58, 73, 94, 71, 82, 87, 64, 79, 96, 69, 81, 89, 74, 66, 83],
            'estatura': [1.65, 1.75, 1.80, 1.68, 1.78, 1.82, 1.70, 1.76, 1.79, 1.72, 1.66, 1.77, 1.81, 1.69, 1.80,
                        1.64, 1.73, 1.83, 1.71, 1.76, 1.79, 1.67, 1.75, 1.84, 1.70, 1.77, 1.81, 1.74, 1.68, 1.78],
            'complexion': ['delgado', 'normal', 'robusto', 'delgado', 'robusto', 'robusto', 'normal', 'normal', 'robusto', 'normal',
                    'delgado', 'normal', 'robusto', 'delgado', 'robusto', 'delgado', 'normal', 'robusto', 'normal', 'normal',
                        'robusto', 'delgado', 'normal', 'robusto', 'normal', 'normal', 'robusto', 'normal', 'delgado', 'normal'],
            'objetivo': ['musculatura', 'fuerza', 'cardio', 'musculatura', 'fuerza', 'movilidad', 'musculatura', 'fuerza', 'cardio', 'musculatura',
                        'musculatura', 'fuerza', 'movilidad', 'musculatura', 'cardio', 'musculatura', 'fuerza', 'movilidad', 'musculatura', 'cardio',
                        'fuerza', 'musculatura', 'fuerza', 'movilidad', 'musculatura', 'cardio', 'fuerza', 'musculatura', 'musculatura', 'cardio'],
            'experiencia': ['principiante', 'intermedio', 'avanzado', 'principiante', 'intermedio', 'avanzado', 'principiante', 'intermedio', 'avanzado', 'intermedio',
                        'principiante', 'intermedio', 'avanzado', 'principiante', 'intermedio', 'principiante', 'intermedio', 'avanzado', 'principiante', 'intermedio',
                        'avanzado', 'principiante', 'intermedio', 'avanzado', 'principiante', 'intermedio', 'avanzado', 'intermedio', 'principiante', 'intermedio'],
            'rutina': ['Hipertrofia_3dias', 'Fuerza_4dias', 'HIIT_5dias', 'Hipertrofia_3dias', 'Fuerza_5dias', 'Movilidad_3dias',
                    'Hipertrofia_3dias', 'Fuerza_4dias', 'HIIT_4dias', 'Hipertrofia_4dias', 'Hipertrofia_3dias', 'Fuerza_4dias',
                    'Movilidad_4dias', 'Hipertrofia_3dias', 'HIIT_4dias', 'Hipertrofia_3dias', 'Fuerza_5dias', 'Movilidad_4dias',
                    'Hipertrofia_4dias', 'HIIT_5dias', 'Fuerza_5dias', 'Hipertrofia_3dias', 'Fuerza_4dias', 'Movilidad_3dias',
                    'Hipertrofia_4dias', 'HIIT_4dias', 'Fuerza_5dias', 'Hipertrofia_4dias', 'Hipertrofia_3dias', 'HIIT_5dias'],
            'dieta': ['Hipercalorica', 'Proteica_alta', 'Deficit_moderado', 'Hipercalorica', 'Proteica_alta', 'Balanceada',
                    'Hipercalorica', 'Proteica_alta', 'Deficit_moderado', 'Hipercalorica', 'Hipercalorica', 'Proteica_alta',
                    'Balanceada', 'Hipercalorica', 'Deficit_moderado', 'Hipercalorica', 'Proteica_alta', 'Balanceada',
                    'Hipercalorica', 'Deficit_moderado', 'Proteica_alta', 'Hipercalorica', 'Proteica_alta', 'Balanceada',
                    'Hipercalorica', 'Deficit_moderado', 'Proteica_alta', 'Hipercalorica', 'Hipercalorica', 'Deficit_moderado']
        }

        self.datos_entrenamiento = pd.DataFrame(datos)
        self.entrenar_modelos()

    def calcular_imc(self, peso, estatura):
        return peso / (estatura ** 2)

    def entrenar_modelos(self):
        df = self.datos_entrenamiento.copy()

        df['imc'] = df.apply(lambda x: self.calcular_imc(x['peso'], x['estatura']), axis=1)

        df['complexion_encoded'] = self.le_complexion.fit_transform(df['complexion'])
        df['objetivo_encoded'] = self.le_objetivo.fit_transform(df['objetivo'])
        df['experiencia_encoded'] = self.le_experiencia.fit_transform(df['experiencia'])

        X = df[['edad', 'imc', 'complexion_encoded', 'objetivo_encoded', 'experiencia_encoded']]
        y_rutina = df['rutina']
        y_dieta = df['dieta']

        self.modelo_rutina = KNeighborsClassifier(n_neighbors=3)
        self.modelo_rutina.fit(X, y_rutina)

        self.modelo_dieta = KNeighborsClassifier(n_neighbors=3)
        self.modelo_dieta.fit(X, y_dieta)

    def predecir(self, edad, peso, estatura, complexion, objetivo, experiencia):
        imc = self.calcular_imc(peso, estatura)

        complexion_enc = self.le_complexion.transform([complexion])[0]
        objetivo_enc = self.le_objetivo.transform([objetivo])[0]
        experiencia_enc = self.le_experiencia.transform([experiencia])[0]

        X_pred = np.array([[edad, imc, complexion_enc, objetivo_enc, experiencia_enc]])

        rutina = self.modelo_rutina.predict(X_pred)[0]
        dieta = self.modelo_dieta.predict(X_pred)[0]

        return rutina, dieta, imc

    def obtener_detalle_rutina(self, rutina):
        rutinas = {
            'Hipertrofia_3dias': {
                'dias': 3,
                'descripcion': 'Rutina de hipertrofia muscular',
                'ejercicios': [
                    'Día 1 (Pecho/Tríceps): Press banca, Press inclinado, Aperturas, Fondos, Press francés',
                    'Día 2 (Espalda/Bíceps): Dominadas, Remo con barra, Jalones, Curl con barra, Curl martillo',
                    'Día 3 (Piernas/Hombros): Sentadilla, Prensa, Peso muerto, Press militar, Elevaciones laterales'
                ],
                'descanso': '4 días por semana',
                'duracion': '60-75 minutos por sesión'
            },
            'Hipertrofia_4dias': {
                'dias': 4,
                'descripcion': 'Rutina de hipertrofia avanzada',
                'ejercicios': [
                    'Día 1 (Pecho): Press banca, Press inclinado, Aperturas, Cruces en polea',
                    'Día 2 (Espalda): Dominadas, Remo con barra, Jalones, Pullover',
                    'Día 3 (Piernas): Sentadilla, Prensa, Zancadas, Peso muerto rumano',
                    'Día 4 (Hombros/Brazos): Press militar, Elevaciones, Curl bíceps, Tríceps en polea'
                ],
                'descanso': '3 días por semana',
                'duracion': '70-85 minutos por sesión'
            },
            'Fuerza_4dias': {
                'dias': 4,
                'descripcion': 'Entrenamiento de fuerza',
                'ejercicios': [
                    'Día 1: Sentadilla pesada 5x5, Prensa 3x8',
                    'Día 2: Press banca 5x5, Press inclinado 3x8',
                    'Día 3: Peso muerto 5x5, Remo con barra 3x8',
                    'Día 4: Press militar 5x5, Dominadas lastradas 3x6'
                ],
                'descanso': '3 días por semana',
                'duracion': '60-90 minutos por sesión'
            },
            'Fuerza_5dias': {
                'dias': 5,
                'descripcion': 'Entrenamiento de fuerza avanzado',
                'ejercicios': [
                    'Día 1: Sentadilla 5x5',
                    'Día 2: Press banca 5x5',
                    'Día 3: Peso muerto 5x3',
                    'Día 4: Press militar 5x5',
                    'Día 5: Sentadilla frontal 4x6, Trabajo accesorio'
                ],
                'descanso': '2 días por semana',
                'duracion': '75-90 minutos por sesión'
            },
            'HIIT_4dias': {
                'dias': 4,
                'descripcion': 'Cardio de alta intensidad',
                'ejercicios': [
                    'Día 1: Sprints 8x30seg, Burpees 4x15',
                    'Día 2: Circuito funcional 30min',
                    'Día 3: Tabata (20seg trabajo/10seg descanso) x8',
                    'Día 4: Carrera intervalos + abdominales'
                ],
                'descanso': '3 días por semana',
                'duracion': '30-45 minutos por sesión'
            },
            'HIIT_5dias': {
                'dias': 5,
                'descripcion': 'Cardio intensivo',
                'ejercicios': [
                    'Día 1: HIIT corriendo 30min',
                    'Día 2: Circuito metabólico',
                    'Día 3: Sprints + pliometría',
                    'Día 4: Cardio moderado 40min',
                    'Día 5: HIIT variado'
                ],
                'descanso': '2 días por semana',
                'duracion': '35-50 minutos por sesión'
            },
            'Movilidad_3dias': {
                'dias': 3,
                'descripcion': 'Entrenamiento de movilidad y flexibilidad',
                'ejercicios': [
                    'Día 1: Yoga flow 45min, estiramientos dinámicos',
                    'Día 2: Movilidad articular + fortalecimiento core',
                    'Día 3: Pilates + estiramientos estáticos'
                ],
                'descanso': '4 días por semana',
                'duracion': '45-60 minutos por sesión'
            },
            'Movilidad_4dias': {
                'dias': 4,
                'descripcion': 'Programa avanzado de movilidad',
                'ejercicios': [
                    'Día 1: Yoga flow completo',
                    'Día 2: Movilidad de cadera y hombros',
                    'Día 3: Core y estabilidad',
                    'Día 4: Flexibilidad profunda'
                ],
                'descanso': '3 días por semana',
                'duracion': '50-70 minutos por sesión'
            }
        }
        return rutinas.get(rutina, rutinas['Hipertrofia_3dias'])

    def obtener_detalle_dieta(self, dieta, peso):
        calorias_base = peso * 24

        dietas = {
            'Hipercalorica': {
                'calorias': int(calorias_base * 1.3),
                'proteina': round(peso * 2.2, 1),
                'descripcion': 'Dieta para ganar masa muscular',
                'comidas': [
                    'Desayuno: Avena con proteína, plátano, nueces',
                    'Media mañana: Batido de proteína con frutas',
                    'Comida: Pollo o pescado, arroz, verduras, aguacate',
                    'Merienda: Yogurt griego con granola',
                    'Cena: Carne magra, papa o camote, ensalada',
                    'Antes de dormir: Queso cottage o caseína'
                ],
                'hidratacion': '3-4 litros diarios'
            },
            'Proteica_alta': {
                'calorias': int(calorias_base * 1.2),
                'proteina': round(peso * 2.5, 1),
                'descripcion': 'Dieta alta en proteína para fuerza',
                'comidas': [
                    'Desayuno: Huevos, avena, fruta',
                    'Media mañana: Proteína whey con almendras',
                    'Comida: Carne roja magra, quinoa, brócoli',
                    'Merienda: Atún con galletas integrales',
                    'Cena: Salmón, arroz integral, espárragos',
                    'Antes de dormir: Proteína caseína'
                ],
                'hidratacion': '3-4 litros diarios'
            },
            'Deficit_moderado': {
                'calorias': int(calorias_base * 0.85),
                'proteina': round(peso * 2.0, 1),
                'descripcion': 'Dieta para definición muscular',
                'comidas': [
                    'Desayuno: Claras de huevo, avena, fresas',
                    'Media mañana: Proteína con agua',
                    'Comida: Pechuga de pollo, arroz moderado, ensalada grande',
                    'Merienda: Frutas bajas en azúcar',
                    'Cena: Pescado blanco, verduras al vapor',
                    'Opcional: Té verde o infusiones'
                ],
                'hidratacion': '3-4 litros diarios'
            },
            'Balanceada': {
                'calorias': int(calorias_base * 1.1),
                'proteina': round(peso * 1.8, 1),
                'descripcion': 'Dieta equilibrada para mantenimiento',
                'comidas': [
                    'Desayuno: Pan integral, huevo, fruta',
                    'Media mañana: Yogurt con nueces',
                    'Comida: Proteína magra, cereales integrales, verduras',
                    'Merienda: Frutas variadas',
                    'Cena: Proteína, vegetales, carbohidratos moderados',
                    'Snack: Frutos secos opcional'
                ],
                'hidratacion': '2.5-3 litros diarios'
            }
        }
        return dietas.get(dieta, dietas['Balanceada'])

def limpiar_pantalla():
    os.system('cls' if os.name == 'nt' else 'clear')

def mostrar_banner():
    print("=" * 60)
    print(" " * 20 + "FitMind")
    print(" " * 10 + "Recomendación Fitness")
    print("=" * 60)
    print()

def obtener_entrada_numerica(mensaje, tipo=float, min_val=None, max_val=None):
    while True:
        try:
            valor = tipo(input(mensaje))
            if min_val is not None and valor < min_val:
                print(f"El valor debe ser mayor o igual a {min_val}")
                continue
            if max_val is not None and valor > max_val:
                print(f"El valor debe ser menor o igual a {max_val}")
                continue
            return valor
        except ValueError:
            print("Por favor ingresa un valor numérico válido")

def obtener_opcion(mensaje, opciones):
    while True:
        print(mensaje)
        for i, opcion in enumerate(opciones, 1):
            print(f"  {i}. {opcion.capitalize()}")
        try:
            seleccion = int(input("\nSelecciona una opción: "))
            if 1 <= seleccion <= len(opciones):
                return opciones[seleccion - 1]
            print("Opción inválida. Intenta de nuevo.\n")
        except ValueError:
            print("Por favor ingresa un número válido.\n")

def main():
    limpiar_pantalla()
    mostrar_banner()

    print("Bienvenido a FitMind\n")
    print("Ingresa tus datos personales:\n")

    nombre = input("Nombre: ")
    edad = obtener_entrada_numerica("Edad (años): ", int, 15, 80)
    peso = obtener_entrada_numerica("Peso (kg): ", float, 40, 200)
    estatura = obtener_entrada_numerica("Estatura (m, ej: 1.75): ", float, 1.40, 2.20)

    print("\n" + "-" * 60)
    complexion = obtener_opcion("\n¿Cuál es tu complexión física?",
                        ['delgado', 'normal', 'robusto'])

    print("\n" + "-" * 60)
    objetivo = obtener_opcion("\n¿Cuál es tu objetivo principal?",
         ['musculatura', 'fuerza', 'cardio', 'movilidad'])

    print("\n" + "-" * 60)
    experiencia = obtener_opcion("\n¿Cuál es tu nivel de experiencia?",
                                  ['principiante', 'intermedio', 'avanzado'])

    print("\n" + "=" * 60)
    print("\nAnalizando tus datos...")
    print("Usando algoritmo...\n")

    sistema = FitMindIA()
    rutina, dieta, imc = sistema.predecir(edad, peso, estatura, complexion, objetivo, experiencia)

    limpiar_pantalla()
    mostrar_banner()

    print(f"PERFIL DE USUARIO: {nombre.upper()}")
    print("=" * 60)
    print(f"Edad: {edad} años")
    print(f"Peso: {peso} kg")
    print(f"Estatura: {estatura} m")
    print(f"IMC: {imc:.2f}")
    print(f"Complexión: {complexion.capitalize()}")
    print(f"Objetivo: {objetivo.capitalize()}")
    print(f"Experiencia: {experiencia.capitalize()}")

    print("\n" + "=" * 60)
    print("RUTINA DE ENTRENAMIENTO RECOMENDADA")
    print("=" * 60)
    detalle_rutina = sistema.obtener_detalle_rutina(rutina)
    print(f"\n{detalle_rutina['descripcion']}")
    print(f"Frecuencia: {detalle_rutina['dias']} días por semana")
    print(f"Duración: {detalle_rutina['duracion']}")
    print(f"Descanso: {detalle_rutina['descanso']}")
    print("\nEJERCICIOS:\n")
    for ejercicio in detalle_rutina['ejercicios']:
        print(f"   - {ejercicio}")

    print("\n" + "=" * 60)
    print("PLAN ALIMENTICIO RECOMENDADO")
    print("=" * 60)
    detalle_dieta = sistema.obtener_detalle_dieta(dieta, peso)
    print(f"\n{detalle_dieta['descripcion']}")
    print(f"Calorías diarias: {detalle_dieta['calorias']} kcal")
    print(f"Proteína diaria: {detalle_dieta['proteina']} g")
    print(f"Hidratación: {detalle_dieta['hidratacion']}")
    print("\nCOMIDAS SUGERIDAS:\n")
    for comida in detalle_dieta['comidas']:
        print(f"   - {comida}")

    print("\n" + "=" * 60)
    print("CONSEJOS ADICIONALES")
    print("=" * 60)
    print("""Mantén una hidratación constante durante todo el día
   Duerme entre 7-9 horas diarias para recuperación óptima
   Realiza calentamiento antes y estiramiento después de entrenar
   Sé constante y paciente con tu progreso
   Considera consultar con un profesional de la salud
   Ajusta las porciones según tu saciedad y progreso """)

    print("=" * 60)
    print("\nÉxito en tu camino fitness\n")

if __name__ == "__main__":
    main()
