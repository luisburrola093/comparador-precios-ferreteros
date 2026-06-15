# =============================================================================
# COMPARADOR DE PRECIOS UNITARIOS EN PRODUCTOS FERRETEROS
# Implementación de Inteligencia Artificial: Caso de Negocio
# Autor: [Tu nombre]
# Materia: Implementación de IA
# Fecha: Junio 2026
# =============================================================================
#
# DESCRIPCIÓN DEL PROYECTO:
# Este script automatiza la comparación de precios entre 3 proveedores ferreteros.
# El proceso que normalmente toma medio día de trabajo manual se resuelve en ~1 minuto.
#
# PIPELINE:
#   1. Ingesta de datos de muestra (Excel / CSV / texto)
#   2. Pre-procesamiento y anonimización de proveedores
#   3. Envío al modelo de IA (Claude de Anthropic) con prompt estructurado
#   4. Generación de tabla comparativa con recomendación de menor precio
#
# REQUISITOS:
#   pip install pandas openpyxl anthropic
# =============================================================================

import pandas as pd
import anthropic
import json
import os
from io import StringIO

# =============================================================================
# MÓDULO 1: DATOS DE MUESTRA
# Se simulan 3 cotizaciones de proveedores con 10 productos ferreteros comunes.
# En producción, estos datos vendrían de archivos .xlsx, PDF o mensajes de texto.
# =============================================================================

def generar_datos_muestra():
    """
    Genera datos de muestra que simulan cotizaciones reales de 3 proveedores.
    Cada proveedor tiene ligeras diferencias en precios y descripciones,
    tal como ocurre en cotizaciones reales del mercado ferretero.
    
    Returns:
        dict: Diccionario con DataFrames de cada proveedor (ya anonimizados)
    """

    # -- Proveedor A (antes: nombre real del proveedor) --
    datos_proveedor_a = {
        "Descripcion": [
            "Tornillo hexagonal grado 5 de 1/2x2 pulgadas",
            "Clavo con cabeza 2 pulgadas",
            "Varilla corrugada 3/8 x 12m",
            "Cemento Portland gris 50kg",
            "Malla electrosoldada 6x6 rollo",
            "Tubo galvanizado 1 pulgada x 6m",
            "Cable THHN calibre 12 negro",
            "Codo PVC 4 pulgadas 90 grados",
            "Alambre recocido calibre 16 rollo 5kg",
            "Disco de corte 4.5 pulgadas metal",
        ],
        "Unidad": ["caja", "kg", "pieza", "saco", "rollo", "pieza", "metro", "pieza", "rollo", "pieza"],
        "Cantidad_Minima": [100, 25, 10, 5, 2, 5, 100, 10, 5, 25],
        "Precio_Unitario": [185.00, 42.50, 310.00, 198.00, 1250.00, 285.00, 18.50, 32.00, 165.00, 28.50],
        "Tiempo_Entrega_Dias": [2, 1, 3, 1, 5, 3, 2, 2, 2, 1],
    }

    # -- Proveedor B --
    datos_proveedor_b = {
        "Descripcion": [
            "Tornillo hex gr5 1/2x2\"",
            "Clavo con cabeza 2\"",
            "Varilla corrugada 3/8 pulg x 12 metros",
            "Cemento Portland gris saco 50kg",
            "Malla electrosoldada 6x6 (rollo)",
            "Tubo galv. 1\" x 6m",
            "Cable THHN cal. 12 negro",
            "Codo PVC 4\" 90°",
            "Alambre recocido cal.16 / 5kg",
            "Disco corte 4-1/2\" metal",
        ],
        "Unidad": ["caja", "kg", "pza", "saco", "rollo", "pza", "mt", "pza", "rollo", "pza"],
        "Cantidad_Minima": [50, 10, 5, 3, 1, 3, 50, 5, 3, 10],
        "Precio_Unitario": [179.00, 39.00, 295.00, 205.00, 1180.00, 299.00, 19.00, 35.00, 158.00, 31.00],
        "Tiempo_Entrega_Dias": [3, 2, 2, 2, 4, 2, 1, 3, 1, 2],
    }

    # -- Proveedor C --
    datos_proveedor_c = {
        "Descripcion": [
            "Tornillo hexagonal 1/2 x 2 grado 5",
            "Clavo cabeza plana 2 pulgadas",
            "Varilla 3/8 corrugada 12m",
            "Cemento gris Portland 50kg",
            "Malla soldada 6x6",
            "Tubo galvanizado 1\" 6 metros",
            "Cable THHN #12 negro",
            "Codo sanitario PVC 4\" 90°",
            "Alambre recocido #16 rollo 5kg",
            "Disco abrasivo corte metal 4.5\"",
        ],
        "Unidad": ["caja", "kg", "pieza", "saco", "rollo", "pieza", "metro", "pieza", "rollo", "pieza"],
        "Cantidad_Minima": [100, 20, 10, 5, 2, 5, 100, 10, 5, 25],
        "Precio_Unitario": [192.00, 44.00, 305.00, 195.00, 1220.00, 275.00, 17.80, 30.00, 172.00, 27.00],
        "Tiempo_Entrega_Dias": [1, 1, 2, 1, 3, 4, 3, 1, 2, 1],
    }

    # Convertir a DataFrames de pandas
    df_a = pd.DataFrame(datos_proveedor_a)
    df_b = pd.DataFrame(datos_proveedor_b)
    df_c = pd.DataFrame(datos_proveedor_c)

    return {
        "Proveedor_A": df_a,
        "Proveedor_B": df_b,
        "Proveedor_C": df_c,
    }


# =============================================================================
# MÓDULO 2: PRE-PROCESAMIENTO Y ANONIMIZACIÓN
# Estandariza los datos antes de enviarlos al modelo de IA.
# Los nombres de proveedores ya vienen anonimizados desde el módulo anterior.
# =============================================================================

def preprocesar_datos(proveedores: dict) -> str:
    """
    Convierte los DataFrames de los 3 proveedores en un texto estructurado
    listo para ser procesado por el modelo de IA.
    
    Args:
        proveedores (dict): Diccionario con DataFrames de cada proveedor
    
    Returns:
        str: Texto estructurado con los datos de los 3 proveedores
    """
    texto_consolidado = ""

    for nombre_proveedor, df in proveedores.items():
        texto_consolidado += f"\n--- {nombre_proveedor} ---\n"
        # Convertir DataFrame a texto CSV para facilitar la lectura del modelo
        texto_consolidado += df.to_csv(index=False)
        texto_consolidado += "\n"

    return texto_consolidado


# =============================================================================
# MÓDULO 3: PROMPT MAESTRO
# Instrucciones exactas que se le envían al modelo de IA.
# El prompt está diseñado para obtener una respuesta estructurada y confiable.
# =============================================================================

PROMPT_MAESTRO = """
Eres un asistente especializado en análisis de precios para construcción y ferretería.

Se te proporcionan cotizaciones de 3 proveedores (Proveedor A, B y C) con los mismos 
productos pero con descripciones y formatos distintos, tal como ocurre en cotizaciones reales.

TU TAREA:
1. Identificar los productos equivalentes entre los 3 proveedores (aunque tengan descripciones diferentes)
2. Comparar los precios unitarios de cada producto entre proveedores
3. Identificar cuál proveedor ofrece el menor precio por producto
4. Calcular el ahorro estimado al elegir siempre el proveedor más barato

REGLAS IMPORTANTES:
- No inventes precios ni datos que no estén en las cotizaciones
- Si un producto no aparece en algún proveedor, indícalo como "No cotizado"
- Considera el tiempo de entrega como factor secundario
- El análisis debe ser objetivo y basado únicamente en los datos proporcionados

FORMATO DE RESPUESTA:
Responde ÚNICAMENTE con un objeto JSON con la siguiente estructura:
{
  "productos": [
    {
      "descripcion_estandar": "nombre genérico del producto",
      "proveedor_A": {"precio": 0.00, "unidad": "", "entrega_dias": 0},
      "proveedor_B": {"precio": 0.00, "unidad": "", "entrega_dias": 0},
      "proveedor_C": {"precio": 0.00, "unidad": "", "entrega_dias": 0},
      "menor_precio": "Proveedor_X",
      "precio_minimo": 0.00,
      "ahorro_vs_mas_caro": 0.00
    }
  ],
  "resumen": {
    "proveedor_recomendado_general": "",
    "criterio": "",
    "ahorro_total_estimado": 0.00
  }
}
"""


# =============================================================================
# MÓDULO 4: LLAMADA AL MODELO DE IA
# Envía los datos al modelo Claude de Anthropic y obtiene la comparación.
# =============================================================================

def comparar_con_ia(datos_texto: str, api_key: str = None) -> dict:
    """
    Envía los datos de cotizaciones al modelo de IA y obtiene la comparación.
    
    Args:
        datos_texto (str): Texto con las cotizaciones de los 3 proveedores
        api_key (str): API key de Anthropic (opcional, usa variable de entorno si no se provee)
    
    Returns:
        dict: Resultado de la comparación en formato estructurado
    """
    # Inicializar cliente de Anthropic
    # La API key se lee de la variable de entorno ANTHROPIC_API_KEY si no se pasa directamente
    cliente = anthropic.Anthropic(api_key=api_key)

    # Mensaje al modelo: sistema + datos de las cotizaciones
    mensaje = cliente.messages.create(
        model="claude-sonnet-4-6",  # Modelo seleccionado por su balance costo/capacidad
        max_tokens=2000,
        system=PROMPT_MAESTRO,
        messages=[
            {
                "role": "user",
                "content": f"Analiza las siguientes cotizaciones y genera la comparación de precios:\n\n{datos_texto}"
            }
        ]
    )

    # Extraer el texto de la respuesta
    respuesta_texto = mensaje.content[0].text

    # Limpiar posibles bloques de código markdown (```json ... ```)
    respuesta_limpia = respuesta_texto.strip()
    if respuesta_limpia.startswith("```"):
        respuesta_limpia = respuesta_limpia.split("```")[1]
        if respuesta_limpia.startswith("json"):
            respuesta_limpia = respuesta_limpia[4:]

    # Convertir JSON a diccionario Python
    resultado = json.loads(respuesta_limpia)
    return resultado


# =============================================================================
# MÓDULO 5: GENERACIÓN DE REPORTE
# Formatea el resultado del modelo en una tabla legible y lo guarda en Excel.
# =============================================================================

def generar_reporte(resultado: dict, guardar_excel: bool = True) -> pd.DataFrame:
    """
    Convierte el resultado de la IA en una tabla comparativa clara.
    Opcionalmente guarda el reporte en un archivo Excel.
    
    Args:
        resultado (dict): Resultado estructurado del modelo de IA
        guardar_excel (bool): Si True, guarda el reporte en Excel
    
    Returns:
        pd.DataFrame: Tabla comparativa de precios
    """
    filas = []

    for producto in resultado["productos"]:
        fila = {
            "Producto": producto["descripcion_estandar"],
            "Precio Prov. A": producto["proveedor_A"]["precio"],
            "Entrega A (días)": producto["proveedor_A"]["entrega_dias"],
            "Precio Prov. B": producto["proveedor_B"]["precio"],
            "Entrega B (días)": producto["proveedor_B"]["entrega_dias"],
            "Precio Prov. C": producto["proveedor_C"]["precio"],
            "Entrega C (días)": producto["proveedor_C"]["entrega_dias"],
            "MEJOR PRECIO": producto["menor_precio"],
            "Precio Mínimo ($)": producto["precio_minimo"],
            "Ahorro vs. más caro ($)": producto["ahorro_vs_mas_caro"],
        }
        filas.append(fila)

    df_reporte = pd.DataFrame(filas)

    # Mostrar tabla en consola
    print("\n" + "="*80)
    print("TABLA COMPARATIVA DE PRECIOS — PRODUCTOS FERRETEROS")
    print("="*80)
    print(df_reporte.to_string(index=False))

    # Mostrar resumen
    resumen = resultado["resumen"]
    print("\n" + "-"*80)
    print(f"RECOMENDACIÓN GENERAL: {resumen['proveedor_recomendado_general']}")
    print(f"CRITERIO: {resumen['criterio']}")
    print(f"AHORRO TOTAL ESTIMADO: ${resumen['ahorro_total_estimado']:.2f}")
    print("-"*80)

    # Guardar en Excel si se solicita
    if guardar_excel:
        nombre_archivo = "reporte_comparacion_precios.xlsx"
        with pd.ExcelWriter(nombre_archivo, engine="openpyxl") as writer:
            df_reporte.to_excel(writer, sheet_name="Comparacion de Precios", index=False)
            # Hoja de resumen
            df_resumen = pd.DataFrame([resumen])
            df_resumen.to_excel(writer, sheet_name="Resumen", index=False)
        print(f"\nReporte guardado en: {nombre_archivo}")

    return df_reporte


# =============================================================================
# MÓDULO 6: MODO DEMO (sin API key)
# Para probar el script sin necesidad de una clave de Anthropic.
# Simula una respuesta del modelo con datos realistas.
# =============================================================================

def demo_sin_api() -> dict:
    """
    Simula la respuesta del modelo de IA para pruebas sin API key.
    Útil para verificar que el script compila y corre correctamente.
    
    Returns:
        dict: Respuesta simulada con el mismo formato que devolvería el modelo
    """
    return {
        "productos": [
            {
                "descripcion_estandar": "Tornillo hexagonal grado 5 de 1/2x2 pulgadas (caja)",
                "proveedor_A": {"precio": 185.00, "unidad": "caja", "entrega_dias": 2},
                "proveedor_B": {"precio": 179.00, "unidad": "caja", "entrega_dias": 3},
                "proveedor_C": {"precio": 192.00, "unidad": "caja", "entrega_dias": 1},
                "menor_precio": "Proveedor_B",
                "precio_minimo": 179.00,
                "ahorro_vs_mas_caro": 13.00
            },
            {
                "descripcion_estandar": "Clavo con cabeza 2 pulgadas (kg)",
                "proveedor_A": {"precio": 42.50, "unidad": "kg", "entrega_dias": 1},
                "proveedor_B": {"precio": 39.00, "unidad": "kg", "entrega_dias": 2},
                "proveedor_C": {"precio": 44.00, "unidad": "kg", "entrega_dias": 1},
                "menor_precio": "Proveedor_B",
                "precio_minimo": 39.00,
                "ahorro_vs_mas_caro": 5.00
            },
            {
                "descripcion_estandar": "Varilla corrugada 3/8 x 12m (pieza)",
                "proveedor_A": {"precio": 310.00, "unidad": "pieza", "entrega_dias": 3},
                "proveedor_B": {"precio": 295.00, "unidad": "pieza", "entrega_dias": 2},
                "proveedor_C": {"precio": 305.00, "unidad": "pieza", "entrega_dias": 2},
                "menor_precio": "Proveedor_B",
                "precio_minimo": 295.00,
                "ahorro_vs_mas_caro": 15.00
            },
            {
                "descripcion_estandar": "Cemento Portland gris 50kg (saco)",
                "proveedor_A": {"precio": 198.00, "unidad": "saco", "entrega_dias": 1},
                "proveedor_B": {"precio": 205.00, "unidad": "saco", "entrega_dias": 2},
                "proveedor_C": {"precio": 195.00, "unidad": "saco", "entrega_dias": 1},
                "menor_precio": "Proveedor_C",
                "precio_minimo": 195.00,
                "ahorro_vs_mas_caro": 10.00
            },
            {
                "descripcion_estandar": "Disco de corte 4.5 pulgadas metal (pieza)",
                "proveedor_A": {"precio": 28.50, "unidad": "pieza", "entrega_dias": 1},
                "proveedor_B": {"precio": 31.00, "unidad": "pieza", "entrega_dias": 2},
                "proveedor_C": {"precio": 27.00, "unidad": "pieza", "entrega_dias": 1},
                "menor_precio": "Proveedor_C",
                "precio_minimo": 27.00,
                "ahorro_vs_mas_caro": 4.00
            },
        ],
        "resumen": {
            "proveedor_recomendado_general": "Proveedor_B",
            "criterio": "Ofrece el menor precio en la mayoria de los productos analizados (3 de 5 en muestra)",
            "ahorro_total_estimado": 47.00
        }
    }


# =============================================================================
# PUNTO DE ENTRADA PRINCIPAL
# Ejecuta el pipeline completo de comparación de precios.
# =============================================================================

if __name__ == "__main__":

    print("="*60)
    print("  COMPARADOR DE PRECIOS FERRETEROS CON IA")
    print("="*60)

    # PASO 1: Ingesta de datos de muestra
    print("\n[1/4] Cargando datos de cotizaciones de muestra...")
    proveedores = generar_datos_muestra()
    for nombre, df in proveedores.items():
        print(f"      {nombre}: {len(df)} productos cargados")

    # PASO 2: Pre-procesamiento y anonimización
    print("\n[2/4] Pre-procesando y estandarizando datos...")
    datos_texto = preprocesar_datos(proveedores)
    print("      Datos listos para enviar al modelo de IA")

    # PASO 3: Procesamiento con IA
    # Lee la API key de la variable de entorno ANTHROPIC_API_KEY
    api_key = os.environ.get("ANTHROPIC_API_KEY")

    if api_key:
        print("\n[3/4] Enviando datos al modelo de IA (Claude)...")
        resultado = comparar_con_ia(datos_texto, api_key=api_key)
        print("      Analisis completado por el modelo")
    else:
        # Modo demo: corre sin API key para validar que el script compila
        print("\n[3/4] MODO DEMO (sin API key): usando respuesta simulada...")
        print("      Para usar IA real: export ANTHROPIC_API_KEY='tu-clave'")
        resultado = demo_sin_api()

    # PASO 4: Generación del reporte
    print("\n[4/4] Generando reporte comparativo...")
    df_reporte = generar_reporte(resultado, guardar_excel=True)

    print("\n✓ Pipeline completado exitosamente.")
