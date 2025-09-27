# ===============================================================
# BOT DE CALLCENTER SOLO TEXTO - VERSIÓN GOOGLE COLAB
# Machine Learning con RandomForestClassifier - Sin reconocimiento de voz
# ===============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("🤖 BOT DE CALLCENTER - VERSIÓN SOLO TEXTO")
print("📊 Machine Learning + Análisis de Intenciones + Respuestas Automáticas")
print("="*70)

# ===============================================================
# 1. GENERACIÓN DE DATOS SIMULADOS
# ===============================================================

np.random.seed(42)  # Para resultados reproducibles

# Datos simulados expandidos - 200 ejemplos para mejor entrenamiento
datos_callcenter = {
    'consulta_texto': [
        # ========================================
        # CONSULTAS DE FACTURACIÓN (50 ejemplos)
        # ========================================
        "quiero revisar mi factura del mes pasado",
        "no entiendo los cargos en mi cuenta",
        "mi factura tiene errores necesito ayuda",
        "cuanto debo pagar este mes",
        "cuando vence mi factura actual",
        "hay descuentos disponibles en mi plan",
        "quiero cambiar mi forma de pago",
        "mi tarjeta fue rechazada al pagar",
        "necesito un comprobante de pago",
        "quiero consultar mi historial de pagos",
        "por que subio tanto mi factura este mes",
        "no recibí mi estado de cuenta",
        "quiero facturación electrónica",
        "como puedo pagar en cuotas",
        "necesito duplicado de mi recibo",
        "mi factura viene con conceptos desconocidos",
        "quiero cambiar la fecha de vencimiento",
        "necesito justificante de pago urgente",
        "como activo el débito automático",
        "quiero consultar mis consumos mensuales",
        "mi cuenta tiene saldo a favor como lo uso",
        "necesito certificado de no adeudo",
        "quiero reclamar un cobro indebido",
        "como puedo fraccionar mi deuda",
        "necesito modificar mis datos de facturación",
        "quiero cancelar el débito automático",
        "mi factura digital no llega al correo",
        "necesito factura con RFC para empresa",
        "quiero revisar el detalle de llamadas",
        "como puedo obtener facturas anteriores",
        "necesito constancia fiscal del servicio",
        "quiero reportar error en mi facturación",
        "como funciona el plan de pagos",
        "necesito aclarar cargos por roaming",
        "quiero solicitar exención de recargos",
        "mi factura muestra servicios no contratados",
        "necesito explicación de cargos adicionales",
        "como puedo pagar con puntos de lealtad",
        "quiero cambiar mi ciclo de facturación",
        "necesito reporte de consumo detallado",
        "como solicito devolución de saldo",
        "quiero activar alertas de vencimiento",
        "necesito comprobante de último pago",
        "como puedo ver mis facturas en línea",
        "quiero reclamar descuento no aplicado",
        "necesito carta de buen pagador",
        "como cancelo servicios extras cobrados",
        "quiero solicitar revisión de mi cuenta",
        "necesito factura desglosada por servicios",
        "como activo recordatorios de pago",

        # ========================================
        # CONSULTAS TÉCNICAS (50 ejemplos)
        # ========================================
        "no tengo internet en mi casa",
        "mi wifi funciona muy lento",
        "se corta la señal constantemente",
        "no puedo conectarme a mi red",
        "el router se reinicia solo",
        "necesito configurar mi modem",
        "tengo problemas con la velocidad",
        "mi servicio está intermitente",
        "la señal es muy débil",
        "quiero cambiar mi contraseña wifi",
        "el cable de internet está dañado",
        "necesito que vengan a revisar mi conexión",
        "mi televisión por cable no funciona",
        "los canales se ven pixelados",
        "no tengo señal en mi teléfono",
        "mi línea telefónica tiene ruido",
        "no puedo hacer llamadas salientes",
        "mi internet es más lento que lo contratado",
        "necesito ayuda para configurar mi email",
        "mi wifi no alcanza toda la casa",
        "tengo problemas con videollamadas",
        "mi conexión se cae durante las noches",
        "necesito cambiar ubicación del modem",
        "mi servicio de streaming se corta",
        "no puedo acceder a ciertas páginas web",
        "mi teléfono no recibe llamadas",
        "necesito configurar control parental",
        "mi velocidad de subida es muy lenta",
        "tengo interferencia en mi señal",
        "necesito ampliar cobertura wifi",
        "mi línea fija tiene eco",
        "no puedo conectar dispositivos nuevos",
        "mi router tiene luces rojas",
        "necesito resetear configuración de fábrica",
        "mi conexión funciona solo en ciertos horarios",
        "tengo problema con DNS",
        "mi cable está cortado por obras",
        "necesito actualizar firmware del router",
        "mi servicio funciona lento solo en ciertos dispositivos",
        "tengo problemas para navegar en móvil",
        "mi conexión no funciona después de tormenta",
        "necesito cambiar canal del wifi",
        "mi router se calienta mucho",
        "no puedo acceder al panel de administración",
        "mi conexión funciona pero no hay navegación",
        "necesito configurar red de invitados",
        "mi servicio técnico anterior no solucionó nada",
        "tengo microcortes constantes",
        "mi velocidad varía mucho durante el día",
        "necesito técnico urgente por falla total",

        # ========================================
        # CONSULTAS COMERCIALES (50 ejemplos)
        # ========================================
        "quiero contratar un plan nuevo",
        "necesito información sobre promociones",
        "quiero cambiar mi plan actual",
        "cuales son sus mejores ofertas",
        "necesito agregar servicios adicionales",
        "quiero cancelar mi servicio",
        "cuando termina mi contrato",
        "hay planes para empresas",
        "quiero conocer precios actualizados",
        "necesito un plan más económico",
        "me interesa el paquete triple play",
        "quiero aumentar mi velocidad de internet",
        "hay descuentos para estudiantes",
        "necesito servicios para mi negocio",
        "quiero renovar mi contrato",
        "que planes tienen para adultos mayores",
        "necesito agregar línea telefónica adicional",
        "quiero contratar televisión premium",
        "que promociones tienen para clientes nuevos",
        "necesito plan familiar con varias líneas",
        "quiero agregar servicios de streaming",
        "que descuentos tienen por permanencia",
        "necesito plan empresarial con facturación",
        "quiero contratar solo internet sin tv",
        "que velocidades de internet manejan",
        "necesito plan con datos ilimitados",
        "quiero agregar canales deportivos",
        "que planes tienen sin permanencia",
        "necesito servicios para casa de campo",
        "quiero contratar línea dedicada",
        "que promociones tienen este mes",
        "necesito plan con roaming internacional",
        "quiero cambiar de prepago a postpago",
        "que beneficios tienen sus planes premium",
        "necesito servicios de telefonía empresarial",
        "quiero contratar backup de internet",
        "que planes tienen para zonas rurales",
        "necesito fibra óptica en mi domicilio",
        "quiero servicios de videoconferencia",
        "que descuentos manejan por referidos",
        "necesito plan con IP fija",
        "quiero contratar servicios de nube",
        "que planes tienen con Netflix incluido",
        "necesito servicios de monitoreo 24/7",
        "quiero migrar mi número de otra compañía",
        "que promociones tienen para Navidad",
        "necesito plan con soporte técnico prioritario",
        "quiero contratar servicios de backup",
        "que planes tienen con mayor velocidad",
        "necesito cotización para oficina nueva",

        # ========================================
        # CONSULTAS GENERALES (50 ejemplos)
        # ========================================
        "donde está su oficina más cercana",
        "cuales son sus horarios de atención",
        "como puedo hacer una reclamación",
        "quiero hablar con un supervisor",
        "necesito actualizar mis datos",
        "quiero cambiar mi número de contacto",
        "como puedo dar de baja el servicio",
        "necesito una constancia de servicio",
        "quiero conocer mis derechos como cliente",
        "como puedo presentar una queja",
        "necesito certificado de no adeudo",
        "quiero cambiar mi dirección de facturación",
        "como obtengo mi número de cliente",
        "necesito hablar con atención al cliente",
        "donde puedo encontrar sus términos y condiciones",
        "como puedo obtener mi contrato",
        "necesito ayuda con mi usuario en línea",
        "quiero recuperar mi contraseña del portal",
        "como puedo dar autorización a terceros",
        "necesito información sobre cobertura",
        "quiero conocer el estado de mi solicitud",
        "como puedo cancelar una cita técnica",
        "necesito reprogramar visita técnica",
        "quiero información sobre sus políticas",
        "como puedo obtener referencia comercial",
        "necesito contactar área de recursos humanos",
        "quiero información sobre trabajar con ustedes",
        "como puedo ser proveedor de la empresa",
        "necesito contactar gerencia general",
        "quiero información sobre responsabilidad social",
        "como puedo reportar uso fraudulento",
        "necesito ayuda con aplicación móvil",
        "quiero información sobre seguridad de datos",
        "como puedo obtener manual de usuario",
        "necesito contactar área jurídica",
        "quiero información sobre sus certificaciones",
        "como puedo reportar falla masiva",
        "necesito información sobre mantenimientos",
        "quiero conocer sus canales de comunicación",
        "como puedo obtener comprobante de domicilio",
        "necesito información sobre portabilidad",
        "quiero conocer proceso de instalación",
        "como puedo reportar daño en infraestructura",
        "necesito información sobre zona de cobertura",
        "quiero conocer sus alianzas comerciales",
        "como puedo obtener boleta de servicio",
        "necesito información sobre facturación empresarial",
        "quiero conocer sus medidas de seguridad",
        "como puedo validar autenticidad de empleado",
        "necesito información general sobre la empresa"
    ],

    # Características adicionales mejoradas (200 registros)
    'duracion_llamada': np.random.normal(4.2, 1.8, 200),  # Duración más realista
    'tono_voz': np.random.choice(['calmado', 'molesto', 'neutral', 'urgente', 'satisfecho'], 200),  # Agregamos "satisfecho"
    'hora_llamada': np.random.randint(8, 20, 200),  # Hora del día
    'intentos_anteriores': np.random.randint(0, 6, 200),  # Intentos previos
    'dia_semana': np.random.randint(1, 8, 200),  # Día de la semana
    'canal_contacto': np.random.choice(['telefono', 'chat', 'email', 'presencial'], 200),  # Nueva característica
    'es_cliente_premium': np.random.choice([0, 1], 200, p=[0.8, 0.2]),  # 20% clientes premium

    # Intenciones correspondientes (200 registros)
    'intencion': (
        ['facturacion'] * 50 +
        ['tecnico'] * 50 +
        ['comercial'] * 50 +
        ['general'] * 50
    )
}

df_callcenter = pd.DataFrame(datos_callcenter)

# ===============================================================
# 2. CODIFICACIÓN Y ENTRENAMIENTO DEL MODELO
# ===============================================================

# Codificar variables categóricas
label_encoder_tono = LabelEncoder()
df_callcenter['tono_voz_encoded'] = label_encoder_tono.fit_transform(df_callcenter['tono_voz'])

label_encoder_intencion = LabelEncoder()
df_callcenter['intencion_encoded'] = label_encoder_intencion.fit_transform(df_callcenter['intencion'])

# Vectorizar texto
stop_words_spanish = ['el', 'la', 'de', 'que', 'y', 'a', 'en', 'mi', 'tu', 'no', 'se', 'su', 'por', 'con']

vectorizer = TfidfVectorizer(
    max_features=80,
    stop_words=stop_words_spanish,
    ngram_range=(1, 2),
    lowercase=True
)

texto_vectorizado = vectorizer.fit_transform(df_callcenter['consulta_texto']).toarray()

# Preparar datos para entrenamiento
columnas_numericas = ['duracion_llamada', 'tono_voz_encoded', 'hora_llamada', 'intentos_anteriores', 'dia_semana']
X_numericas = df_callcenter[columnas_numericas]
X = np.hstack([X_numericas.values, texto_vectorizado])
y = df_callcenter['intencion_encoded']

# Entrenar modelo
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

modelo_callcenter = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

modelo_callcenter.fit(X_train, y_train)
y_pred = modelo_callcenter.predict(X_test)
precision = accuracy_score(y_test, y_pred)

print(f"✅ Modelo entrenado - Precisión: {precision:.1%}")

# ===============================================================
# 3. FUNCIONES DEL BOT
# ===============================================================

def predecir_intencion_consulta(texto_consulta, duracion_est=3.5, tono='neutral',
                               hora=14, intentos=0, dia=3):
    """Predice la intención de una consulta usando el modelo entrenado"""

    if not texto_consulta or len(texto_consulta.strip()) < 3:
        return "consulta_invalida", 0.0, [0.25, 0.25, 0.25, 0.25]

    try:
        # Codificar tono de voz
        if tono in label_encoder_tono.classes_:
            tono_encoded = label_encoder_tono.transform([tono])[0]
        else:
            tono_encoded = label_encoder_tono.transform(['neutral'])[0]

        # Vectorizar texto
        texto_vectorizado_nueva = vectorizer.transform([texto_consulta.lower()]).toarray()

        # Crear vector de características
        X_nueva = np.hstack([[duracion_est, tono_encoded, hora, intentos, dia],
                             texto_vectorizado_nueva[0]])

        # Hacer predicción
        prediccion_encoded = modelo_callcenter.predict([X_nueva])[0]
        probabilidades = modelo_callcenter.predict_proba([X_nueva])[0]

        # Decodificar intención
        intencion_predicha = label_encoder_intencion.inverse_transform([prediccion_encoded])[0]
        confianza = max(probabilidades)

        return intencion_predicha, confianza, probabilidades

    except Exception as e:
        print(f"❌ Error en predicción: {e}")
        return "error", 0.0, [0.25, 0.25, 0.25, 0.25]

def generar_respuesta_automatica(intencion, confianza):
    """Genera respuesta automática según la intención y confianza"""

    UMBRAL_ALTA = 0.70
    UMBRAL_MEDIA = 0.50

    respuestas_directas = {
        'facturacion': {
            'mensaje': "Entiendo que tiene una consulta sobre FACTURACIÓN. Lo transfiero con el departamento de cuentas por cobrar. ¿Puede proporcionarme su número de cliente?",
            'accion': "TRANSFERIR_FACTURACION",
            'departamento': "Cuentas por Cobrar"
        },
        'tecnico': {
            'mensaje': "Veo que tiene un problema TÉCNICO. Lo conectaré con soporte técnico especializado. ¿El problema persiste ahora?",
            'accion': "TRANSFERIR_SOPORTE_TECNICO",
            'departamento': "Soporte Técnico"
        },
        'comercial': {
            'mensaje': "Perfecto, tiene interés en nuestros servicios COMERCIALES. Lo comunico con un asesor comercial. ¿Qué tipo de servicio busca?",
            'accion': "TRANSFERIR_VENTAS",
            'departamento': "Ventas y Comercial"
        },
        'general': {
            'mensaje': "Gracias por su consulta GENERAL. Un agente de atención al cliente lo atenderá en breve.",
            'accion': "TRANSFERIR_ATENCION_GENERAL",
            'departamento': "Atención General"
        }
    }

    if confianza >= UMBRAL_ALTA:
        respuesta = respuestas_directas.get(intencion, {
            'mensaje': "He identificado su consulta. Lo transfiero con el departamento apropiado.",
            'accion': "TRANSFERIR_GENERAL",
            'departamento': "General"
        })
        respuesta['nivel_confianza'] = "ALTA"
        respuesta['accion_adicional'] = "TRANSFERENCIA_INMEDIATA"

    elif confianza >= UMBRAL_MEDIA:
        respuesta = {
            'mensaje': f"Parece que su consulta es sobre {intencion.upper()}. ¿Podría darme más detalles específicos?",
            'accion': "SOLICITAR_CLARIFICACION",
            'departamento': f"Pre-{intencion.title()}",
            'nivel_confianza': "MEDIA",
            'accion_adicional': "RECOPILAR_MAS_INFO"
        }

    else:
        respuesta = {
            'mensaje': "Para brindarle la mejor atención, lo conectaré con un agente especializado que podrá ayudarle personalmente.",
            'accion': "ESCALACION_HUMANO",
            'departamento': "Agente Humano",
            'nivel_confianza': "BAJA",
            'accion_adicional': "ESCALACION_INMEDIATA"
        }

    respuesta['intencion_detectada'] = intencion
    respuesta['porcentaje_confianza'] = f"{confianza:.1%}"

    return respuesta

def procesar_consulta_completa(consulta_texto):
    """Procesa una consulta completa desde análisis hasta respuesta"""

    print(f"📝 Consulta recibida: \"{consulta_texto}\"")

    # Análisis con Machine Learning
    print("\n🧠 Analizando consulta con Machine Learning...")
    intencion, confianza, probabilidades = predecir_intencion_consulta(consulta_texto)

    print(f"🎯 Intención detectada: {intencion.upper()}")
    print(f"📊 Nivel de confianza: {confianza:.1%}")

    # Mostrar distribución de probabilidades
    print("📈 Distribución de probabilidades:")
    categorias = label_encoder_intencion.classes_
    for i, prob in enumerate(probabilidades):
        categoria = categorias[i]
        barra = "█" * max(1, int(prob * 20))
        indicador = " ← SELECCIONADA" if categoria == intencion else ""
        print(f"   {categoria:12}: {prob:5.1%} {barra}{indicador}")

    # Generar respuesta automática
    print(f"\n🤖 Generando respuesta automática...")
    respuesta = generar_respuesta_automatica(intencion, confianza)

    # Entregar respuesta
    print(f"\n💬 RESPUESTA DEL BOT:")
    print(f"📢 \"{respuesta['mensaje']}\"")
    print(f"\n📋 INFORMACIÓN ADICIONAL:")
    print(f"⚡ Acción programada: {respuesta['accion']}")
    print(f"🏢 Departamento destino: {respuesta['departamento']}")
    print(f"📊 Nivel de confianza: {respuesta['nivel_confianza']}")

    # Evaluación final
    print(f"\n📋 EVALUACIÓN FINAL:")
    if confianza >= 0.70:
        print("✅ ÉXITO: Alta confianza - Transferencia directa")
    elif confianza >= 0.50:
        print("⚠️  MODERADO: Confianza media - Solicitar más información")
    else:
        print("🔄 ESCALACIÓN: Baja confianza - Transferir a agente humano")

# ===============================================================
# 4. FUNCIÓN PRINCIPAL DEL BOT SOLO TEXTO
# ===============================================================

def bot_callcenter_texto(modo='interactivo'):
    """FUNCIÓN PRINCIPAL DEL BOT - SOLO TEXTO"""

    print(f"\n🚀 INICIANDO BOT DE CALLCENTER - MODO: {modo.upper()}")
    print("="*60)

    mensaje_bienvenida = "Hola, bienvenido al centro de atención al cliente. ¿En qué puedo ayudarle hoy?"
    print(f"🤖 {mensaje_bienvenida}")

    if modo == 'demo':
        consultas_demo = [
            "mi factura tiene cargos incorrectos",
            "el internet no funciona en mi casa",
            "quiero información sobre planes nuevos",
            "necesito hablar con un supervisor",
            "como configuro mi router wifi"
        ]

        print("\n🎭 MODO DEMOSTRACIÓN:")
        for i, consulta in enumerate(consultas_demo, 1):
            print(f"\n📞 Ejemplo {i}: \"{consulta}\"")
            procesar_consulta_completa(consulta)
            print("-" * 50)
        return

    # Modo interactivo
    contador_consultas = 0

    try:
        print("\n💡 Comandos disponibles:")
        print("   - 'salir' para terminar")
        print("   - 'demo' para ver ejemplos")
        print("   - 'ayuda' para información")

        while True:
            contador_consultas += 1
            print(f"\n📞 CONSULTA #{contador_consultas}")
            print("-" * 30)

            consulta_texto = input("✍️  Escriba su consulta: ").strip()

            if not consulta_texto:
                print("❌ No se recibió consulta. Intente de nuevo.")
                continue

            if consulta_texto.lower() in ['salir', 'exit', 'quit']:
                break

            if consulta_texto.lower() == 'demo':
                bot_callcenter_texto('demo')
                continue

            if consulta_texto.lower() == 'ayuda':
                print(f"\n📋 INFORMACIÓN DEL BOT:")
                print(f"🎯 Precisión: {precision:.1%}")
                print(f"🏷️  Categorías: {list(label_encoder_intencion.classes_)}")
                print(f"📊 Características: {modelo_callcenter.n_features_in_}")
                continue

            # Procesar la consulta
            procesar_consulta_completa(consulta_texto)
            print("\n" + "="*60)

    except KeyboardInterrupt:
        print("\n\n👋 Cerrando bot de callcenter...")
        print("🤖 Gracias por contactarnos. Que tenga un excelente día.")

def probar_consulta(texto_consulta):
    """Prueba rápida de una consulta individual"""
    print(f"\n🧪 PRUEBA RÁPIDA:")
    procesar_consulta_completa(texto_consulta)

print("\n✅ BOT COMPLETAMENTE CARGADO Y LISTO")
print("\n💡 PARA USAR EL BOT:")
print("bot_callcenter_texto('demo')         # Ver demostración")
print("bot_callcenter_texto('interactivo') # Usar el bot interactivamente")
print("probar_consulta('mi consulta')      # Probar una consulta rápida")