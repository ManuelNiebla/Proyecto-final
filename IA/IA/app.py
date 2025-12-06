# Avila Pineda
# Niebla Camacho
# Archivo de enlace para conectar la interfaz HTML con el sistema FitMind

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_cors import CORS
import sys
import os
from datetime import timedelta

# Importar la clase FitMindIA del archivo original
try:
    from fitmind import FitMindIA
except ImportError:
    print("ERROR: No se pudo importar la clase FitMindIA")
    print("Asegúrate de que el archivo se llame 'fitmind.py' y esté en el mismo directorio")
    sys.exit(1)

# Crear la aplicación Flask
app = Flask(__name__)
CORS(app)  # Permitir peticiones CORS para el frontend

# Configuración de sesiones
app.secret_key = 'fitmind_secret_key_2024_secure'  # Cambiar en producción
app.config['SESSION_TYPE'] = 'filesystem'
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=24)

# Inicializar el sistema FitMind una sola vez
print("Inicializando sistema FitMind...")
sistema = FitMindIA()
print("Sistema FitMind listo!")

# Base de datos simple de usuarios (en producción usar una BD real)
usuarios_db = {
    'Cachetes': '12345'
}

@app.route('/')
def index():
    """
    Ruta principal - Muestra la página de login
    """
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    """
    Endpoint para procesar el login
    """
    try:
        data = request.get_json()
        username = data.get('username', '').strip()
        password = data.get('password', '').strip()
        
        # Validaciones básicas
        if not username or not password:
            return jsonify({
                'success': False,
                'error': 'Usuario y contraseña son requeridos'
            }), 400
        
        if len(username) < 3:
            return jsonify({
                'success': False,
                'error': 'El usuario debe tener al menos 3 caracteres'
            }), 400
        
        if len(password) < 4:
            return jsonify({
                'success': False,
                'error': 'La contraseña debe tener al menos 4 caracteres'
            }), 400
        
        # Validación de credenciales
        if username not in usuarios_db or usuarios_db[username] != password:
            return jsonify({
                'success': False,
                'error': 'Usuario o contraseña incorrectos'
            }), 401
        
        # Crear sesión
        session['logged_in'] = True
        session['username'] = username
        session.permanent = True
        
        print(f"Login exitoso: {username}")
        
        return jsonify({
            'success': True,
            'message': 'Login exitoso',
            'username': username
        }), 200
        
    except Exception as e:
        print(f"Error en login: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Error en el servidor'
        }), 500

@app.route('/logout', methods=['POST', 'GET'])
def logout():
    """
    Endpoint para cerrar sesión
    """
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    """
    Ruta del dashboard - Requiere login
    """
    if not session.get('logged_in'):
        return redirect(url_for('index'))
    
    return render_template('dashboard.html')

@app.route('/app')
def app_page():
    """
    Ruta de la aplicación simple (sin login requerido)
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint principal para procesar datos del usuario
    
    Recibe: JSON con datos del formulario
    Retorna: JSON con predicciones de rutina y dieta
    """
    try:
        # Obtener datos del request JSON
        data = request.get_json()
        
        # Validar que todos los campos necesarios estén presentes
        campos_requeridos = ['nombre', 'edad', 'peso', 'estatura', 
                            'complexion', 'objetivo', 'experiencia']
        
        for campo in campos_requeridos:
            if campo not in data:
                return jsonify({
                    'error': f'Campo requerido faltante: {campo}'
                }), 400
        
        # Extraer y convertir datos
        nombre = str(data['nombre']).strip()
        edad = int(data['edad'])
        peso = float(data['peso'])
        estatura = float(data['estatura'])
        complexion = str(data['complexion']).lower()
        objetivo = str(data['objetivo']).lower()
        experiencia = str(data['experiencia']).lower()
        
        # Validaciones de rangos numéricos
        if not (15 <= edad <= 80):
            return jsonify({
                'error': 'La edad debe estar entre 15 y 80 años'
            }), 400
        
        if not (40 <= peso <= 200):
            return jsonify({
                'error': 'El peso debe estar entre 40 y 200 kg'
            }), 400
        
        if not (1.40 <= estatura <= 2.20):
            return jsonify({
                'error': 'La estatura debe estar entre 1.40 y 2.20 metros'
            }), 400
        
        # Validaciones de opciones categóricas
        if complexion not in ['delgado', 'normal', 'robusto']:
            return jsonify({
                'error': 'Complexión inválida. Debe ser: delgado, normal o robusto'
            }), 400
        
        if objetivo not in ['musculatura', 'fuerza', 'cardio', 'movilidad']:
            return jsonify({
                'error': 'Objetivo inválido. Debe ser: musculatura, fuerza, cardio o movilidad'
            }), 400
        
        if experiencia not in ['principiante', 'intermedio', 'avanzado']:
            return jsonify({
                'error': 'Experiencia inválida. Debe ser: principiante, intermedio o avanzado'
            }), 400
        
        # Validar que el nombre no esté vacío
        if not nombre or len(nombre) < 2:
            return jsonify({
                'error': 'El nombre debe tener al menos 2 caracteres'
            }), 400
        
        print(f"\n{'='*60}")
        print(f"Nueva predicción para: {nombre}")
        print(f"Edad: {edad}, Peso: {peso}, Estatura: {estatura}")
        print(f"Complexión: {complexion}, Objetivo: {objetivo}, Experiencia: {experiencia}")
        
        # Realizar la predicción usando el sistema FitMind
        rutina, dieta, imc = sistema.predecir(
            edad=edad,
            peso=peso,
            estatura=estatura,
            complexion=complexion,
            objetivo=objetivo,
            experiencia=experiencia
        )
        
        print(f"Predicción: Rutina={rutina}, Dieta={dieta}, IMC={imc:.2f}")
        
        # Obtener detalles completos de la rutina y dieta
        rutina_detalle = sistema.obtener_detalle_rutina(rutina)
        dieta_detalle = sistema.obtener_detalle_dieta(dieta, peso)
        
        # Preparar la respuesta con todos los datos
        respuesta = {
            'success': True,
            'nombre': nombre,
            'imc': round(imc, 2),
            'rutina': rutina,
            'dieta': dieta,
            'rutina_detalle': {
                'dias': rutina_detalle['dias'],
                'descripcion': rutina_detalle['descripcion'],
                'ejercicios': rutina_detalle['ejercicios'],
                'descanso': rutina_detalle['descanso'],
                'duracion': rutina_detalle['duracion']
            },
            'dieta_detalle': {
                'calorias': dieta_detalle['calorias'],
                'proteina': dieta_detalle['proteina'],
                'descripcion': dieta_detalle['descripcion'],
                'comidas': dieta_detalle['comidas'],
                'hidratacion': dieta_detalle['hidratacion']
            }
        }
        
        print(f"Respuesta enviada exitosamente")
        print(f"{'='*60}\n")
        
        return jsonify(respuesta), 200
        
    except ValueError as e:
        error_msg = f'Error en formato de datos: {str(e)}'
        print(f"ERROR: {error_msg}")
        return jsonify({'error': error_msg}), 400
    
    except KeyError as e:
        error_msg = f'Dato requerido faltante: {str(e)}'
        print(f"ERROR: {error_msg}")
        return jsonify({'error': error_msg}), 400
    
    except Exception as e:
        error_msg = f'Error inesperado en el servidor: {str(e)}'
        print(f"ERROR CRÍTICO: {error_msg}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': 'Error interno del servidor'}), 500

@app.route('/health', methods=['GET'])
def health():
    """
    Endpoint para verificar que el servidor está funcionando correctamente
    """
    return jsonify({
        'status': 'ok',
        'message': 'Servidor FitMind funcionando correctamente',
        'version': '1.0',
        'login_enabled': True
    }), 200

@app.route('/info', methods=['GET'])
def info():
    """
    Endpoint informativo sobre las opciones disponibles
    """
    return jsonify({
        'complexiones': ['delgado', 'normal', 'robusto'],
        'objetivos': ['musculatura', 'fuerza', 'cardio', 'movilidad'],
        'experiencias': ['principiante', 'intermedio', 'avanzado'],
        'rangos': {
            'edad': {'min': 15, 'max': 80},
            'peso': {'min': 40, 'max': 200},
            'estatura': {'min': 1.40, 'max': 2.20}
        }
    }), 200

@app.errorhandler(404)
def not_found(error):
    """Manejador de errores 404 - Ruta no encontrada"""
    return jsonify({
        'error': 'Ruta no encontrada',
        'message': 'El endpoint solicitado no existe'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Manejador de errores 500 - Error interno del servidor"""
    return jsonify({
        'error': 'Error interno del servidor',
        'message': 'Ocurrió un error inesperado'
    }), 500

@app.errorhandler(405)
def method_not_allowed(error):
    """Manejador de errores 405 - Método no permitido"""
    return jsonify({
        'error': 'Método no permitido',
        'message': 'El método HTTP usado no está permitido para este endpoint'
    }), 405

if __name__ == '__main__':
    print("\n" + "="*60)
    print("    FitMind - Sistema de Recomendación Fitness")
    print("    Autores: Avila Pineda & Niebla Camacho")
    print("="*60)
    
    # Verificar que existe el archivo fitmind.py
    if not os.path.exists('fitmind.py'):
        print("\n❌ ERROR: No se encuentra el archivo 'fitmind.py'")
        print("   Por favor asegúrate de que el archivo esté en el mismo directorio")
        sys.exit(1)
    
    # Verificar que existe el directorio templates
    if not os.path.exists('templates'):
        print("\n⚠️  Creando directorio 'templates'...")
        os.makedirs('templates')
        print("✅ Directorio 'templates' creado")
        print("   Por favor, mueve los archivos HTML a la carpeta 'templates'")
        print("   Archivos necesarios: login.html, dashboard.html, index.html")
        sys.exit(1)
    
    # Verificar que existen los archivos HTML necesarios
    archivos_necesarios = ['login.html', 'dashboard.html', 'index.html']
    archivos_faltantes = []
    
    for archivo in archivos_necesarios:
        if not os.path.exists(f'templates/{archivo}'):
            archivos_faltantes.append(archivo)
    
    if archivos_faltantes:
        print("\n❌ ERROR: Faltan archivos en 'templates/':")
        for archivo in archivos_faltantes:
            print(f"   - {archivo}")
        print("\n   Por favor mueve estos archivos a la carpeta 'templates'")
        sys.exit(1)
    
    print("\n✅ Todos los archivos necesarios encontrados")
    print("\n🚀 Iniciando servidor Flask...")
    print("\n" + "="*60)
    print("    RUTAS DISPONIBLES:")
    print("    • Login:      http://localhost:5000")
    print("    • Dashboard:  http://localhost:5000/dashboard")
    print("    • App Simple: http://localhost:5000/app")
    print("    • Health:     http://localhost:5000/health")
    print("\n    Presiona CTRL+C para detener el servidor")
    print("="*60 + "\n")
    
    # Iniciar el servidor Flask
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000,
        threaded=True  # Permite múltiples conexiones simultáneas
    )