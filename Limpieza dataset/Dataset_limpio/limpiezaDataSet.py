import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ================================================================================
# PASO 1: CARGA Y EXPLORACIÓN INICIAL DEL DATASET
# ================================================================================

def cargar_y_explorar_dataset(ruta_archivo):
    """
    Carga el dataset y hace una exploración inicial
    """
    print("🔍 PASO 1: CARGANDO Y EXPLORANDO DATASET")
    print("=" * 50)
    
    # Cargar datos con separador y codificación específicos
    df = pd.read_csv(ruta_archivo, sep=';', encoding='utf-8')
    
    # Información básica
    print(f"📊 Dimensiones del dataset: {df.shape}")
    print(f"📋 Columnas: {list(df.columns)}")
    print(f"🔢 Tipos de datos:\n{df.dtypes}")
    
    # Primeras filas
    print(f"\n📄 Primeras 5 filas:")
    print(df.head())
    
    return df

# ================================================================================
# PASO 2: ANÁLISIS DE VALORES FALTANTES
# ================================================================================

def analizar_valores_faltantes(df):
    """
    Analiza los valores faltantes del dataset
    """
    print("\n🔍 PASO 2: ANÁLISIS DE VALORES FALTANTES")
    print("=" * 50)
    
    # Conteo general de valores faltantes
    missing_data = df.isnull().sum()
    missing_pct = (missing_data / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Columna': missing_data.index,
        'Valores_Faltantes': missing_data.values,
        'Porcentaje': missing_pct.values
    })
    
    # Solo mostrar columnas con valores faltantes
    missing_df = missing_df[missing_df['Valores_Faltantes'] > 0].sort_values('Porcentaje', ascending=False)
    
    print("📊 VALORES FALTANTES POR COLUMNA:")
    print(missing_df.to_string(index=False))
    
    # Análisis específico por modalidad (p1)
    print(f"\n📊 DISTRIBUCIÓN POR MODALIDAD (p1):")
    modalidad_counts = df['p1'].value_counts()
    print(modalidad_counts)
    
    # Análisis de valores faltantes por modalidad
    print(f"\n🔍 VALORES FALTANTES EN INFRAESTRUCTURA POR MODALIDAD:")
    infraestructura_cols = [f'p{i}' for i in range(20, 35)]
    
    for modalidad in df['p1'].unique():
        if pd.notna(modalidad):
            subset = df[df['p1'] == modalidad]
            missing_infra = subset[infraestructura_cols].isnull().sum().sum()
            total_infra = len(subset) * len(infraestructura_cols)
            pct_missing = (missing_infra / total_infra) * 100
            print(f"  {modalidad}: {missing_infra}/{total_infra} ({pct_missing:.1f}%)")
    
    return missing_df

# ================================================================================
# PASO 3: LIMPIEZA DE VARIABLES DEMOGRÁFICAS
# ================================================================================

def limpiar_variables_demograficas(df):
    """
    Limpia las variables demográficas principales
    """
    print("\n🧹 PASO 3: LIMPIEZA DE VARIABLES DEMOGRÁFICAS")
    print("=" * 50)
    
    df_clean = df.copy()
    
    # 3.1 Limpiar espacios en blanco (incluyendo nombres de columnas)
    print("📝 3.1 Limpiando espacios en blanco...")
    
    # Primero limpiar nombres de columnas
    df_clean.columns = df_clean.columns.str.strip()
    print(f"  ✅ Nombres de columnas limpiados")
    
    # Luego limpiar contenido de columnas de texto
    text_columns = ['sede', 'periodo', 'facultad', 'carrera', 'nivel', 'centro']
    for col in text_columns:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].str.strip()
            print(f"  ✅ {col}: contenido limpiado")
    
    # 3.2 Convertir variables binarias
    print("\n🔄 3.2 Convirtiendo variables binarias...")
    
    # Sexo
    if 'sexo' in df_clean.columns:
        df_clean['sexo'] = df_clean['sexo'].map({'M': 1, 'F': 0})
        print(f"  ✅ sexo: M=1, F=0")
    
    # Turno
    if 'turno' in df_clean.columns:
        df_clean['turno'] = df_clean['turno'].map({'D': 1, 'N': 0})
        print(f"  ✅ turno: D=1, N=0")
    
    # Variables de participación (p35, p39)
    participacion_vars = ['p35', 'p39']
    for var in participacion_vars:
        if var in df_clean.columns:
            df_clean[var] = df_clean[var].map={'Si': 1, 'No': 0}
            print(f"  ✅ {var}: Si=1, No=0")
    
    # 3.3 Crear variables indicadoras de modalidad
    print("\n🏷️ 3.3 Creando indicadores de modalidad...")
    if 'p1' in df_clean.columns:
        df_clean['es_presencial'] = (df_clean['p1'] == 'Presencial 01').astype(int)      # Presencial físico
        df_clean['es_virtual'] = (df_clean['p1'] == 'Presencial 02').astype(int)        # Virtual
        df_clean['es_mixto'] = (df_clean['p1'] == 'Mixto').astype(int)                  # Híbrido
        
        # También mapear nombres más claros
        df_clean['modalidad_nombre'] = df_clean['p1'].map({
            'Presencial 01': 'Presencial',
            'Presencial 02': 'Virtual', 
            'Mixto': 'Mixto'
        })
        print(f"  ✅ Indicadores de modalidad creados: Presencial(físico), Virtual, Mixto")
    
    print(f"\n📊 Resumen después de limpieza demográfica:")
    print(f"  Dimensiones: {df_clean.shape}")
    
    return df_clean

# ================================================================================
# PASO 4: CONVERSIÓN DE VARIABLES DE SATISFACCIÓN
# ================================================================================

def convertir_variables_satisfaccion(df):
    """
    Convierte las variables de satisfacción de texto a números
    """
    print("\n🔢 PASO 4: CONVERSIÓN DE VARIABLES DE SATISFACCIÓN")
    print("=" * 50)
    
    df_clean = df.copy()
    
    # Mapeo de satisfacción
    satisfaccion_map = {
        'Muy Satisfecho': 4,
        'Satisfecho': 3,
        'Poco Satisfecho': 2,
        'Insatisfecho': 1
    }
    
    # Identificar preguntas de satisfacción (excluyendo p35, p39 que son Si/No)
    preguntas_satisfaccion = [f'p{i}' for i in range(2, 43) if f'p{i}' not in ['p35', 'p39']]
    
    print(f"🔄 Convirtiendo {len(preguntas_satisfaccion)} variables de satisfacción...")
    
    converted_count = 0
    for col in preguntas_satisfaccion:
        if col in df_clean.columns:
            # Verificar valores únicos antes de convertir
            unique_vals = df_clean[col].dropna().unique()
            print(f"  {col}: {len(unique_vals)} valores únicos")
            
            # Aplicar mapeo (los NaN se mantienen como NaN automáticamente)
            df_clean[col] = df_clean[col].map(satisfaccion_map)
            converted_count += 1
    
    print(f"  ✅ {converted_count} variables convertidas exitosamente")
    
    # Verificar conversión
    print(f"\n📊 Verificación de conversión:")
    sample_cols = preguntas_satisfaccion[:3]  # Primeras 3 columnas como muestra
    for col in sample_cols:
        if col in df_clean.columns:
            print(f"  {col}: {df_clean[col].value_counts().sort_index().to_dict()}")
    
    return df_clean

# ================================================================================
# PASO 5: MANEJO INTELIGENTE DE VALORES FALTANTES
# ================================================================================

def manejar_valores_faltantes(df):
    """
    Maneja los valores faltantes siguiendo la lógica del dataset de referencia
    """
    print("\n🎯 PASO 5: MANEJO INTELIGENTE DE VALORES FALTANTES")
    print("=" * 50)
    
    df_clean = df.copy()
    
    # 5.1 Identificar patrones de valores faltantes por modalidad
    print("🔍 5.1 Analizando patrones de valores faltantes...")
    
    # Variables de infraestructura (p20-p34)
    infraestructura_cols = [f'p{i}' for i in range(20, 35) if f'p{i}' in df_clean.columns]
    
    print(f"\n📊 Análisis de infraestructura por modalidad:")
    for modalidad in df_clean['p1'].unique():
        if pd.notna(modalidad):
            subset = df_clean[df_clean['p1'] == modalidad]
            missing_infra = subset[infraestructura_cols].isnull().sum().sum()
            total_possible = len(subset) * len(infraestructura_cols)
            pct_missing = (missing_infra / total_possible) * 100
            print(f"  {modalidad}: {pct_missing:.1f}% valores faltantes en infraestructura")
    
    # 5.2 Estrategias de imputación basadas en el dataset de referencia
    print(f"\n🔧 5.2 Aplicando estrategias según lógica de referencia...")
    
    # Para variables de servicios (p2-p19): TODOS deben tener valores
    # Si hay NaN aquí, imputar con mediana por facultad
    servicios_cols = [f'p{i}' for i in range(2, 20) if f'p{i}' in df_clean.columns]
    
    for col in servicios_cols:
        if df_clean[col].isnull().sum() > 0:
            # Imputar con mediana por facultad
            df_clean[col] = df_clean.groupby('facultad')[col].transform(
                lambda x: x.fillna(x.median())
            )
            # Si aún quedan NaN, usar mediana general
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    
    print(f"  ✅ Variables de servicios (p2-p19): valores faltantes imputados")
    
    # Para infraestructura (p20-p34): DEPENDE DE LA MODALIDAD
    # Virtual (Presencial 02) → NaN permanece (no evalúan infraestructura física)
    # Presencial y Mixto → Imputar valores faltantes
    
    for col in infraestructura_cols:
        if col in df_clean.columns:
            # Para estudiantes NO virtuales, imputar valores faltantes
            mask_no_virtual = df_clean['p1'] != 'Presencial 02'
            
            # Imputar solo para presenciales y mixtos
            valores_a_imputar = df_clean.loc[mask_no_virtual, col].isnull()
            if valores_a_imputar.sum() > 0:
                # Usar mediana por facultad para no virtuales
                mediana_por_facultad = df_clean[mask_no_virtual].groupby('facultad')[col].transform('median')
                df_clean.loc[mask_no_virtual, col] = df_clean.loc[mask_no_virtual, col].fillna(mediana_por_facultad)
                
                # Si aún quedan NaN, usar mediana general de no virtuales
                mediana_general = df_clean.loc[mask_no_virtual, col].median()
                df_clean.loc[mask_no_virtual, col] = df_clean.loc[mask_no_virtual, col].fillna(mediana_general)
    
    print(f"  ✅ Variables de infraestructura (p20-p34): imputadas solo para presenciales/mixtos")
    
    # 5.3 Variables de investigación/extensión: LÓGICA CONDICIONAL
    # Si p35='No' → p36, p37, p38 quedan como NaN
    # Si p39='No' → p40, p41, p42 quedan como NaN
    # Solo imputar si participan pero tienen valores faltantes
    
    # Investigación (p36-p38)
    investigacion_cols = ['p36', 'p37', 'p38']
    for col in investigacion_cols:
        if col in df_clean.columns:
            # Solo imputar para quienes SÍ participan en investigación
            mask_participa_inv = df_clean['p35'] == 1  # Si=1
            valores_a_imputar = df_clean.loc[mask_participa_inv, col].isnull()
            
            if valores_a_imputar.sum() > 0:
                mediana_participantes = df_clean.loc[mask_participa_inv, col].median()
                df_clean.loc[mask_participa_inv, col] = df_clean.loc[mask_participa_inv, col].fillna(mediana_participantes)
    
    # Extensión (p40-p42)  
    extension_cols = ['p40', 'p41', 'p42']
    for col in extension_cols:
        if col in df_clean.columns:
            # Solo imputar para quienes SÍ participan en extensión
            mask_participa_ext = df_clean['p39'] == 1  # Si=1
            valores_a_imputar = df_clean.loc[mask_participa_ext, col].isnull()
            
            if valores_a_imputar.sum() > 0:
                mediana_participantes = df_clean.loc[mask_participa_ext, col].median()
                df_clean.loc[mask_participa_ext, col] = df_clean.loc[mask_participa_ext, col].fillna(mediana_participantes)
    
    print(f"  ✅ Variables de investigación/extensión: imputadas solo para participantes")
    
    # 5.4 Los #N/A en 'sede' se mantienen (parece ser dato faltante legítimo)
    print(f"  ℹ️ Valores #N/A en 'sede' se mantienen como están")
    
    return df_clean

# ================================================================================
# PASO 6: VALIDACIÓN Y CONTROL DE CALIDAD
# ================================================================================

def validar_limpieza(df_original, df_clean):
    """
    Valida que la limpieza se haya realizado correctamente
    """
    print("\n✅ PASO 6: VALIDACIÓN Y CONTROL DE CALIDAD")
    print("=" * 50)
    
    # 6.1 Comparar dimensiones
    print(f"📊 Comparación de dimensiones:")
    print(f"  Original: {df_original.shape}")
    print(f"  Limpio: {df_clean.shape}")
    
    # 6.2 Verificar valores faltantes
    print(f"\n🔍 Valores faltantes después de limpieza:")
    missing_after = df_clean.isnull().sum()
    missing_cols = missing_after[missing_after > 0]
    
    if len(missing_cols) == 0:
        print("  ✅ No hay valores faltantes")
    else:
        print(f"  ⚠️ Aún hay {len(missing_cols)} columnas con valores faltantes:")
        for col, count in missing_cols.items():
            pct = (count / len(df_clean)) * 100
            print(f"    {col}: {count} ({pct:.1f}%)")
    
    # 6.3 Verificar rangos de valores
    print(f"\n🎯 Verificación de rangos en variables de satisfacción:")
    satisfaccion_cols = [f'p{i}' for i in range(2, 35) if f'p{i}' in df_clean.columns]
    
    for col in satisfaccion_cols[:5]:  # Solo primeras 5 como muestra
        min_val = df_clean[col].min()
        max_val = df_clean[col].max()
        print(f"  {col}: rango [{min_val}, {max_val}]")
    
    # 6.4 Verificar distribuciones
    print(f"\n📈 Distribuciones de variables clave:")
    key_vars = ['sexo', 'turno', 'es_presencial', 'es_virtual', 'es_mixto']
    
    for var in key_vars:
        if var in df_clean.columns:
            print(f"  {var}: {df_clean[var].value_counts().to_dict()}")
    
    return True

# ================================================================================
# PASO 7: FUNCIÓN PRINCIPAL DE LIMPIEZA
# ================================================================================

def limpiar_dataset_completo(ruta_archivo, guardar_resultado=True):
    """
    Función principal que ejecuta todo el proceso de limpieza
    """
    print("🚀 INICIANDO PROCESO COMPLETO DE LIMPIEZA DEL DATASET")
    print("=" * 60)
    
    # Ejecutar todos los pasos
    df_original = cargar_y_explorar_dataset(ruta_archivo)
    missing_info = analizar_valores_faltantes(df_original)
    
    df_step1 = limpiar_variables_demograficas(df_original)
    df_step2 = convertir_variables_satisfaccion(df_step1)
    df_final = manejar_valores_faltantes(df_step2)
    
    # Validar resultado
    validar_limpieza(df_original, df_final)
    
    # Guardar resultado si se solicita
    if guardar_resultado:
        output_file = ruta_archivo.replace('.csv', '_limpio.csv')
        df_final.to_csv(output_file, index=False)
        print(f"\n💾 Dataset limpio guardado como: {output_file}")
    
    print(f"\n🎉 PROCESO DE LIMPIEZA COMPLETADO EXITOSAMENTE")
    print(f"📊 Dataset final: {df_final.shape}")
    
    return df_final

# ================================================================================
# EJEMPLO DE USO
# ================================================================================

# Para usar este código con tu archivo específico:
df_limpio = limpiar_dataset_completo('Base de datos - Encuesta de Satisfacción Estudiantil 2017-2019.csv')

# Si ya tienes el dataframe cargado:
df = pd.read_csv('Base de datos - Encuesta de Satisfacción Estudiantil 2017-2019.csv', sep=';', encoding='utf-8')
# df_limpio = limpiar_variables_demograficas(df)
# df_limpio = convertir_variables_satisfaccion(df_limpio)
# df_limpio = manejar_valores_faltantes(df_limpio)