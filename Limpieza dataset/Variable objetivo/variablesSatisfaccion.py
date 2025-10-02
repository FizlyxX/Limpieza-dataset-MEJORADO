import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ================================================================================
# PASO 1: IDENTIFICACIÓN DE VARIABLES PARA SATISFACCIÓN GENERAL
# ================================================================================

def identificar_variables_satisfaccion(df):
    """
    Identifica y agrupa las variables que conformarán la satisfacción general
    """
    print("🎯 PASO 1: IDENTIFICACIÓN DE VARIABLES PARA SATISFACCIÓN GENERAL")
    print("=" * 65)
    
    # Definir grupos de variables de satisfacción
    grupos_satisfaccion = {
        'servicios_academicos': {
            'variables': ['p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9'],
            'descripcion': 'Servicios académicos y docencia'
        },
        'servicios_estudiantiles': {
            'variables': ['p10', 'p11', 'p12', 'p13', 'p14', 'p15', 'p16', 'p17', 'p18', 'p19'],
            'descripcion': 'Servicios estudiantiles y bienestar'
        },
        'infraestructura': {
            'variables': [f'p{i}' for i in range(20, 35)],
            'descripcion': 'Infraestructura física (solo presencial/mixto)'
        },
        'investigacion': {
            'variables': ['p36', 'p37', 'p38'],
            'descripcion': 'Actividades de investigación (condicional)'
        },
        'extension': {
            'variables': ['p40', 'p41', 'p42'],
            'descripcion': 'Actividades de extensión (condicional)'
        }
    }
    
    print("📊 GRUPOS DE VARIABLES IDENTIFICADOS:")
    for grupo, info in grupos_satisfaccion.items():
        variables_existentes = [v for v in info['variables'] if v in df.columns]
        print(f"\n🔹 {grupo.upper()}:")
        print(f"   Descripción: {info['descripcion']}")
        print(f"   Variables: {variables_existentes}")
        print(f"   Total: {len(variables_existentes)} variables")
    
    return grupos_satisfaccion

# ================================================================================
# PASO 2: ANÁLISIS DE COMPLETITUD POR MODALIDAD
# ================================================================================

def analizar_completitud_modalidad(df, grupos_satisfaccion):
    """
    Analiza la completitud de datos por modalidad de estudio
    """
    print("\n🔍 PASO 2: ANÁLISIS DE COMPLETITUD POR MODALIDAD")
    print("=" * 55)
    
    modalidades = df['modalidad_nombre'].value_counts()
    print(f"📊 Distribución por modalidad:")
    for modalidad, count in modalidades.items():
        pct = (count / len(df)) * 100
        print(f"   {modalidad}: {count} estudiantes ({pct:.1f}%)")
    
    # Análisis por grupo de variables
    print(f"\n🔍 Completitud por modalidad y grupo de variables:")
    
    for grupo, info in grupos_satisfaccion.items():
        print(f"\n📋 {grupo.upper()}:")
        variables_grupo = [v for v in info['variables'] if v in df.columns]
        
        for modalidad in df['modalidad_nombre'].unique():
            if pd.notna(modalidad):
                subset = df[df['modalidad_nombre'] == modalidad]
                
                # Calcular completitud
                total_posible = len(subset) * len(variables_grupo)
                valores_no_nulos = subset[variables_grupo].notna().sum().sum()
                completitud = (valores_no_nulos / total_posible) * 100 if total_posible > 0 else 0
                
                print(f"   {modalidad}: {completitud:.1f}% completitud")
    
    return True

# ================================================================================
# PASO 2.5: ANÁLISIS DE PARTICIPACIÓN EN INVESTIGACIÓN Y EXTENSIÓN
# ================================================================================

def analizar_participacion_actividades(df):
    """
    Analiza la participación en actividades de investigación y extensión
    """
    print("\n🔬 ANÁLISIS DE PARTICIPACIÓN EN ACTIVIDADES ESPECIALES")
    print("=" * 60)
    
    # Verificar variables de participación disponibles
    posibles_vars_participacion = ['p35', 'p39']  # Variables originales esperadas
    vars_encontradas = [v for v in posibles_vars_participacion if v in df.columns]
    
    print(f"📋 Variables de participación disponibles: {vars_encontradas}")
    
    # Análisis para investigación
    print(f"\n🔬 INVESTIGACIÓN (p36, p37, p38):")
    vars_investigacion = ['p36', 'p37', 'p38']
    vars_inv_disponibles = [v for v in vars_investigacion if v in df.columns]
    
    if vars_inv_disponibles:
        # Contar estudiantes con al menos una respuesta en investigación
        participantes_inv = df[vars_inv_disponibles].notna().any(axis=1).sum()
        print(f"   Estudiantes con respuestas en investigación: {participantes_inv}")
        
        # Mostrar distribución de respuestas
        for var in vars_inv_disponibles:
            respuestas_var = df[var].notna().sum()
            print(f"   {var}: {respuestas_var} respuestas")
    else:
        print("   ⚠️ No se encontraron variables de investigación")
    
    # Análisis para extensión
    print(f"\n🎭 EXTENSIÓN (p40, p41, p42):")
    vars_extension = ['p40', 'p41', 'p42']
    vars_ext_disponibles = [v for v in vars_extension if v in df.columns]
    
    if vars_ext_disponibles:
        # Contar estudiantes con al menos una respuesta en extensión
        participantes_ext = df[vars_ext_disponibles].notna().any(axis=1).sum()
        print(f"   Estudiantes con respuestas en extensión: {participantes_ext}")
        
        # Mostrar distribución de respuestas
        for var in vars_ext_disponibles:
            respuestas_var = df[var].notna().sum()
            print(f"   {var}: {respuestas_var} respuestas")
    else:
        print("   ⚠️ No se encontraron variables de extensión")
    
    return vars_inv_disponibles, vars_ext_disponibles

# ================================================================================
# PASO 3: CONSTRUCCIÓN DE ÍNDICES PARCIALES (CORREGIDO)
# ================================================================================

def construir_indices_parciales(df, grupos_satisfaccion):
    """
    Construye índices parciales para cada grupo de variables
    """
    print("\n🔧 PASO 3: CONSTRUCCIÓN DE ÍNDICES PARCIALES")
    print("=" * 50)
    
    df_indices = df.copy()
    
    # Primero, analizar participación en actividades especiales
    vars_inv_disponibles, vars_ext_disponibles = analizar_participacion_actividades(df)
    
    for grupo, info in grupos_satisfaccion.items():
        print(f"\n📊 Procesando {grupo.upper()}...")
        
        variables_grupo = [v for v in info['variables'] if v in df.columns]
        
        if not variables_grupo:
            print(f"   ⚠️ No se encontraron variables para {grupo}")
            continue
        
        # Estrategia diferenciada por grupo
        if grupo == 'infraestructura':
            # Solo para estudiantes NO virtuales
            mask_evalua_infra = df['modalidad_nombre'] != 'Virtual'
            
            # Calcular promedio solo para quienes evalúan infraestructura
            df_indices[f'indice_{grupo}'] = np.nan
            df_indices.loc[mask_evalua_infra, f'indice_{grupo}'] = (
                df_indices.loc[mask_evalua_infra, variables_grupo].mean(axis=1)
            )
            
            completitud = df_indices.loc[mask_evalua_infra, f'indice_{grupo}'].notna().sum()
            total_evalua = mask_evalua_infra.sum()
            print(f"   ✅ Índice creado para {completitud}/{total_evalua} estudiantes no virtuales")
            
        elif grupo == 'investigacion':
            # MÉTODO CORREGIDO: Usar estudiantes con al menos una respuesta válida
            if variables_grupo:
                # Identificar estudiantes que respondieron al menos una pregunta de investigación
                mask_participa = df[variables_grupo].notna().any(axis=1)
                
                df_indices[f'indice_{grupo}'] = np.nan
                # Calcular el promedio de las respuestas disponibles para cada estudiante
                df_indices.loc[mask_participa, f'indice_{grupo}'] = (
                    df_indices.loc[mask_participa, variables_grupo].mean(axis=1)
                )
                
                completitud = df_indices.loc[mask_participa, f'indice_{grupo}'].notna().sum()
                total_participa = mask_participa.sum()
                print(f"   ✅ Índice creado para {completitud}/{total_participa} estudiantes con respuestas en investigación")
            else:
                print(f"   ⚠️ No se encontraron variables de investigación")
                
        elif grupo == 'extension':
            # MÉTODO CORREGIDO: Usar estudiantes con al menos una respuesta válida
            if variables_grupo:
                # Identificar estudiantes que respondieron al menos una pregunta de extensión
                mask_participa = df[variables_grupo].notna().any(axis=1)
                
                df_indices[f'indice_{grupo}'] = np.nan
                # Calcular el promedio de las respuestas disponibles para cada estudiante
                df_indices.loc[mask_participa, f'indice_{grupo}'] = (
                    df_indices.loc[mask_participa, variables_grupo].mean(axis=1)
                )
                
                completitud = df_indices.loc[mask_participa, f'indice_{grupo}'].notna().sum()
                total_participa = mask_participa.sum()
                print(f"   ✅ Índice creado para {completitud}/{total_participa} estudiantes con respuestas en extensión")
            else:
                print(f"   ⚠️ No se encontraron variables de extensión")
        
        else:
            # Para servicios académicos y estudiantiles (todos los estudiantes)
            df_indices[f'indice_{grupo}'] = df_indices[variables_grupo].mean(axis=1)
            
            completitud = df_indices[f'indice_{grupo}'].notna().sum()
            print(f"   ✅ Índice creado para {completitud}/{len(df)} estudiantes")
    
    return df_indices

# ================================================================================
# PASO 4: CONSTRUCCIÓN DEL ÍNDICE GENERAL PONDERADO
# ================================================================================

def construir_indice_general(df_indices):
    """
    Construye el índice general de satisfacción con ponderación inteligente
    """
    print("\n⚖️ PASO 4: CONSTRUCCIÓN DEL ÍNDICE GENERAL PONDERADO")
    print("=" * 58)
    
    df_general = df_indices.copy()
    
    # Definir pesos por importancia y universalidad
    pesos_base = {
        'servicios_academicos': 0.35,      # Muy importante, todos evalúan
        'servicios_estudiantiles': 0.25,   # Importante, todos evalúan
        'infraestructura': 0.25,           # Importante, solo presencial/mixto
        'investigacion': 0.08,             # Menor peso, pocos participan
        'extension': 0.07                  # Menor peso, pocos participan
    }
    
    print("📊 PESOS DEFINIDOS:")
    for componente, peso in pesos_base.items():
        print(f"   {componente}: {peso:.2f}")
    
    # Calcular índice general con ponderación adaptativa
    print(f"\n🔧 Calculando índice general...")
    
    # Inicializar columnas
    df_general['satisfaccion_ponderada'] = 0.0
    df_general['peso_total'] = 0.0
    
    # Sumar componentes disponibles para cada estudiante
    for componente, peso_base in pesos_base.items():
        col_indice = f'indice_{componente}'
        
        if col_indice in df_general.columns:
            # Máscara de valores disponibles
            mask_disponible = df_general[col_indice].notna()
            
            # Sumar al índice ponderado
            df_general.loc[mask_disponible, 'satisfaccion_ponderada'] += (
                df_general.loc[mask_disponible, col_indice] * peso_base
            )
            
            # Sumar al peso total
            df_general.loc[mask_disponible, 'peso_total'] += peso_base
            
            estudiantes_con_componente = mask_disponible.sum()
            print(f"   ✅ {componente}: {estudiantes_con_componente} estudiantes")
    
    # Normalizar por peso total (para mantener escala 1-4)
    mask_valido = df_general['peso_total'] > 0
    df_general.loc[mask_valido, 'satisfaccion_general'] = (
        df_general.loc[mask_valido, 'satisfaccion_ponderada'] / 
        df_general.loc[mask_valido, 'peso_total']
    )
    
    # Verificar resultado
    estudiantes_con_indice = df_general['satisfaccion_general'].notna().sum()
    print(f"\n📊 RESULTADO:")
    print(f"   Estudiantes con índice general: {estudiantes_con_indice}/{len(df_general)}")
    
    if estudiantes_con_indice > 0:
        print(f"   Rango del índice: [{df_general['satisfaccion_general'].min():.2f}, {df_general['satisfaccion_general'].max():.2f}]")
        print(f"   Promedio general: {df_general['satisfaccion_general'].mean():.2f}")
    
    return df_general

# ================================================================================
# PASO 5: CATEGORIZACIÓN EN NIVELES (ALTA, MEDIA, BAJA)
# ================================================================================

def categorizar_satisfaccion(df_general, metodo='cuartiles'):
    """
    Categoriza la satisfacción general en niveles: Alta, Media, Baja
    """
    print(f"\n🏷️ PASO 5: CATEGORIZACIÓN EN NIVELES ({metodo.upper()})")
    print("=" * 55)
    
    df_categorizado = df_general.copy()
    
    # Obtener valores válidos
    valores_validos = df_categorizado['satisfaccion_general'].dropna()
    
    if metodo == 'cuartiles':
        # Método basado en cuartiles (más balanceado)
        q1 = valores_validos.quantile(0.33)
        q3 = valores_validos.quantile(0.67)
        
        print(f"📊 Puntos de corte (cuartiles):")
        print(f"   Baja satisfacción: ≤ {q1:.2f}")
        print(f"   Media satisfacción: {q1:.2f} < x ≤ {q3:.2f}")
        print(f"   Alta satisfacción: > {q3:.2f}")
        
        # Aplicar categorización
        df_categorizado['nivel_satisfaccion'] = pd.cut(
            df_categorizado['satisfaccion_general'],
            bins=[-np.inf, q1, q3, np.inf],
            labels=['Baja', 'Media', 'Alta']
        )
        
    elif metodo == 'fijo':
        # Método con puntos fijos basados en escala 1-4
        corte_bajo = 2.5   # Por debajo de 2.5 = Baja
        corte_alto = 3.2   # Por encima de 3.2 = Alta
        
        print(f"📊 Puntos de corte (fijos):")
        print(f"   Baja satisfacción: ≤ {corte_bajo}")
        print(f"   Media satisfacción: {corte_bajo} < x ≤ {corte_alto}")
        print(f"   Alta satisfacción: > {corte_alto}")
        
        # Aplicar categorización
        df_categorizado['nivel_satisfaccion'] = pd.cut(
            df_categorizado['satisfaccion_general'],
            bins=[-np.inf, corte_bajo, corte_alto, np.inf],
            labels=['Baja', 'Media', 'Alta']
        )
    
    # Crear variable numérica para modelos
    df_categorizado['nivel_satisfaccion_num'] = df_categorizado['nivel_satisfaccion'].map({
        'Baja': 0,
        'Media': 1, 
        'Alta': 2
    })
    
    # Mostrar distribución
    print(f"\n📊 DISTRIBUCIÓN DE NIVELES:")
    distribucion = df_categorizado['nivel_satisfaccion'].value_counts().sort_index()
    total_categorizados = distribucion.sum()
    
    for nivel, count in distribucion.items():
        pct = (count / total_categorizados) * 100
        print(f"   {nivel}: {count} estudiantes ({pct:.1f}%)")
    
    return df_categorizado

# ================================================================================
# PASO 6: ANÁLISIS Y VALIDACIÓN DE LA VARIABLE OBJETIVO
# ================================================================================

def analizar_variable_objetivo(df_categorizado):
    """
    Analiza y valida la variable objetivo creada
    """
    print(f"\n📈 PASO 6: ANÁLISIS Y VALIDACIÓN DE LA VARIABLE OBJETIVO")
    print("=" * 60)
    
    # Estadísticas descriptivas
    print(f"📊 ESTADÍSTICAS DEL ÍNDICE GENERAL:")
    satisfaccion_stats = df_categorizado['satisfaccion_general'].describe()
    print(satisfaccion_stats)
    
    # Análisis por modalidad
    print(f"\n🔍 ANÁLISIS POR MODALIDAD:")
    modalidad_analysis = df_categorizado.groupby('modalidad_nombre').agg({
        'satisfaccion_general': ['mean', 'std', 'count'],
        'nivel_satisfaccion': lambda x: x.value_counts().to_dict()
    }).round(3)
    
    print(modalidad_analysis)
    
    # Análisis por facultad (top 5)
    if 'facultad' in df_categorizado.columns:
        print(f"\n🏫 ANÁLISIS POR FACULTAD (Top 5):")
        facultad_analysis = (df_categorizado.groupby('facultad')['satisfaccion_general']
                           .agg(['mean', 'count'])
                           .sort_values('count', ascending=False)
                           .head(5)
                           .round(3))
        print(facultad_analysis)
    
    # Correlaciones con componentes
    print(f"\n🔗 CORRELACIONES CON COMPONENTES:")
    componentes = ['indice_servicios_academicos', 'indice_servicios_estudiantiles', 
                  'indice_infraestructura', 'indice_investigacion', 'indice_extension']
    
    correlaciones = {}
    for comp in componentes:
        if comp in df_categorizado.columns:
            corr = df_categorizado['satisfaccion_general'].corr(df_categorizado[comp])
            correlaciones[comp] = corr
            if pd.notna(corr):
                print(f"   {comp}: {corr:.3f}")
            else:
                print(f"   {comp}: No disponible (sin datos)")
    
    return correlaciones

# ================================================================================
# PASO 7: VISUALIZACIÓN DE LA VARIABLE OBJETIVO
# ================================================================================

def visualizar_variable_objetivo(df_categorizado):
    """
    Crea visualizaciones de la variable objetivo
    """
    print(f"\n📊 PASO 7: VISUALIZACIÓN DE LA VARIABLE OBJETIVO")
    print("=" * 52)
    
    # Configurar estilo
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Análisis de la Variable Objetivo: Satisfacción General', fontsize=16, fontweight='bold')
    
    # 1. Distribución del índice general
    axes[0,0].hist(df_categorizado['satisfaccion_general'].dropna(), 
                   bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0,0].axvline(df_categorizado['satisfaccion_general'].mean(), 
                      color='red', linestyle='--', label=f'Media = {df_categorizado["satisfaccion_general"].mean():.2f}')
    axes[0,0].set_title('Distribución del Índice General')
    axes[0,0].set_xlabel('Satisfacción General')
    axes[0,0].set_ylabel('Frecuencia')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Distribución por niveles
    nivel_counts = df_categorizado['nivel_satisfaccion'].value_counts()
    axes[0,1].pie(nivel_counts.values, labels=nivel_counts.index, autopct='%1.1f%%',
                  colors=['#ff9999', '#ffcc99', '#99ff99'])
    axes[0,1].set_title('Distribución por Niveles de Satisfacción')
    
    # 3. Boxplot por modalidad
    modalidades = df_categorizado['modalidad_nombre'].unique()
    modalidad_data = [df_categorizado[df_categorizado['modalidad_nombre'] == mod]['satisfaccion_general'].dropna() 
                     for mod in modalidades if pd.notna(mod)]
    
    axes[1,0].boxplot(modalidad_data, labels=[mod for mod in modalidades if pd.notna(mod)])
    axes[1,0].set_title('Satisfacción por Modalidad')
    axes[1,0].set_ylabel('Satisfacción General')
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. Matriz de correlación con componentes
    componentes = ['satisfaccion_general', 'indice_servicios_academicos', 
                  'indice_servicios_estudiantiles', 'indice_infraestructura']
    
    componentes_existentes = [c for c in componentes if c in df_categorizado.columns]
    if len(componentes_existentes) > 1:
        corr_matrix = df_categorizado[componentes_existentes].corr()
        
        im = axes[1,1].imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        axes[1,1].set_xticks(range(len(componentes_existentes)))
        axes[1,1].set_yticks(range(len(componentes_existentes)))
        axes[1,1].set_xticklabels([c.replace('indice_', '').replace('_', ' ').title() for c in componentes_existentes], rotation=45)
        axes[1,1].set_yticklabels([c.replace('indice_', '').replace('_', ' ').title() for c in componentes_existentes])
        axes[1,1].set_title('Correlaciones entre Componentes')
        
        # Añadir valores de correlación
        for i in range(len(componentes_existentes)):
            for j in range(len(componentes_existentes)):
                axes[1,1].text(j, i, f'{corr_matrix.iloc[i,j]:.2f}', 
                              ha='center', va='center', fontweight='bold')
        
        plt.colorbar(im, ax=axes[1,1])
    else:
        axes[1,1].text(0.5, 0.5, 'Insuficientes componentes\npara matriz de correlación', 
                       ha='center', va='center', transform=axes[1,1].transAxes)
        axes[1,1].set_title('Correlaciones entre Componentes')
    
    plt.tight_layout()
    plt.show()
    
    print("✅ Visualizaciones generadas exitosamente")

# ================================================================================
# FUNCIÓN PRINCIPAL
# ================================================================================

df_limpio = pd.read_csv(r'C:\Users\panko\Downloads\Limpieza dataset MEJORADO xD\Limpieza dataset\Dataset_limpio\Base_de_datos-Encuesta_de_Satisfacción_Estudiantil_2017-2019_limpio.csv', encoding='utf-8')

def construir_variable_objetivo_completa(df_limpio, metodo_categorizacion='cuartiles', mostrar_visualizaciones=True):
    """
    Función principal que ejecuta todo el proceso de construcción de la variable objetivo
    """
    print("🎯 CONSTRUCCIÓN DE VARIABLE OBJETIVO - SATISFACCIÓN GENERAL")
    print("=" * 70)
    print(f"Dataset de entrada: {df_limpio.shape}")
    print(f"Método de categorización: {metodo_categorizacion}")
    
    # Ejecutar todos los pasos
    grupos = identificar_variables_satisfaccion(df_limpio)
    analizar_completitud_modalidad(df_limpio, grupos)
    
    df_con_indices = construir_indices_parciales(df_limpio, grupos)
    df_con_general = construir_indice_general(df_con_indices)
    df_final = categorizar_satisfaccion(df_con_general, metodo=metodo_categorizacion)
    
    correlaciones = analizar_variable_objetivo(df_final)
    
    if mostrar_visualizaciones:
        visualizar_variable_objetivo(df_final)
    
    # Resumen final
    print(f"\n🎉 CONSTRUCCIÓN DE VARIABLE OBJETIVO COMPLETADA")
    print("=" * 50)
    print(f"✅ Índices parciales creados: {len(grupos)}")
    print(f"✅ Índice general: satisfaccion_general")
    print(f"✅ Variable objetivo categórica: nivel_satisfaccion")
    print(f"✅ Variable objetivo numérica: nivel_satisfaccion_num")
    print(f"✅ Estudiantes con variable objetivo: {df_final['nivel_satisfaccion'].notna().sum()}")
    
    # Columnas añadidas
    nuevas_columnas = [col for col in df_final.columns if col not in df_limpio.columns]
    print(f"\n📋 Nuevas columnas creadas: {len(nuevas_columnas)}")
    for col in nuevas_columnas:
        print(f"   - {col}")
    
    return df_final

# ================================================================================
# EJEMPLO DE USO
# ================================================================================

# Supongamos que ya tienes el dataset limpio
df_con_objetivo = construir_variable_objetivo_completa(df_limpio)

# Para probar diferentes métodos de categorización:
#df_cuartiles = construir_variable_objetivo_completa(df_limpio, metodo_categorizacion='cuartiles')
#df_fijo = construir_variable_objetivo_completa(df_limpio, metodo_categorizacion='fijo')

# Para guardar el resultado:
df_con_objetivo.to_csv('dataset_con_variable_objetivo.csv', index=False)