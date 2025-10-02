import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --- CONFIGURACIÓN ---
MODEL_FILENAME = 'Limpieza dataset/pruebaModelo/modelo_arbol_satisfaccion.pkl'
# Ruta al dataset original CON LA VARIABLE OBJETIVO Y LOS ÍNDICES PARCIALES
# Este es el dataset completo antes de dividir en train/test, con todas las columnas
# de características originales y las nuevas variables de satisfacción y sus índices.
FULL_PROCESSED_DATA_FILE = 'Limpieza dataset/dataset_con_variable_objetivo.csv'

print("📊 INICIANDO ANÁLISIS INTERPRETATIVO DEL MODELO PREDICTIVO")
print("=" * 70)

# --- 1. Cargar el modelo entrenado ---
print(f"\n📁 Paso 1: Cargando el modelo desde '{MODEL_FILENAME}'")
print("-" * 50)
try:
    loaded_model = joblib.load(MODEL_FILENAME)
    print("✅ Modelo cargado exitosamente.")
except FileNotFoundError:
    print(f"❌ Error: El archivo '{MODEL_FILENAME}' no se encontró. Asegúrate de la ruta.")
    exit()
except Exception as e:
    print(f"❌ Ocurrió un error al cargar el modelo: {e}")
    exit()

# --- 2. Cargar el dataset completo (ya preprocesado con variable objetivo e índices) ---
print(f"\n📁 Paso 2: Cargando el dataset completo desde '{FULL_PROCESSED_DATA_FILE}'")
print("-" * 50)
try:
    df_full = pd.read_csv(FULL_PROCESSED_DATA_FILE)
    print(f"✅ Dataset completo cargado exitosamente: {df_full.shape}")
    
    # Asegurarse de que 'modalidad_nombre' y 'sexo' sean reconocidos correctamente
    if 'modalidad_nombre' not in df_full.columns or 'sexo' not in df_full.columns:
        print("❌ Error: Columnas 'modalidad_nombre' o 'sexo' no encontradas en el dataset completo.")
        print("   Asegúrate de que 'variablesSatisfaccion.py' las haya creado.")
        exit()

except FileNotFoundError:
    print(f"❌ Error: El archivo '{FULL_PROCESSED_DATA_FILE}' no se encontró. Asegúrate de la ruta.")
    print("   Este archivo es generado por 'variablesSatisfaccion.py'.")
    exit()
except Exception as e:
    print(f"❌ Ocurrió un error al cargar el dataset completo: {e}")
    exit()

# --- 3. Preparar los datos para la predicción del modelo (One-Hot Encoding consistente) ---
print("\n⚙️ Paso 3: Preparando el dataset completo para la predicción del modelo.")
print("-" * 50)

# Obtener las columnas esperadas por el modelo directamente del modelo cargado
try:
    if hasattr(loaded_model, 'feature_names_in_'):
        expected_feature_columns_for_model = loaded_model.feature_names_in_.tolist()
    else:
        raise AttributeError("El modelo cargado no tiene 'feature_names_in_'. No se pueden obtener las columnas esperadas.")
    
    # Identificar las columnas categóricas ORIGINALES que fueron sometidas a One-Hot Encoding.
    # Esta lista debe ser consistente con la que usaste en entrenar_arbol.py (PASO 1.5).
    original_categorical_cols_for_ohe = [
        'periodo', 'centro', 'sede', 'facultad', 'carrera', 'nivel', 'p1',
        'es_presencial', 'es_virtual', 'es_mixto', 'modalidad_nombre'
    ]

    # Preprocesar el DataFrame completo para que tenga el formato que el modelo espera
    # Asegúrate de que df_full tenga todas las columnas que raw_data_df esperaría en preprocess_new_data
    # antes de aplicar el OHE. Puedes inspeccionar df_full.columns para verificar.
    
    # Asumimos que df_full ya tiene todas las columnas originales y las binarias es_presencial/virtual/mixto
    # y modalidad_nombre como en tu output de X_train.csv
    
    # Ajustar tipos de datos antes del OHE si no lo están correctamente
    for col in ['año', 'Id', 'sexo', 'turno', 'p35', 'p39']:
        if col in df_full.columns:
            df_full[col] = df_full[col].astype(pd.Int64Dtype(), errors='ignore') # Usar errors='ignore' para evitar fallos si ya es int
    for col in [f'p{i}' for i in range(2, 43) if f'p{i}' not in ['p35', 'p39']]: # Todas las p_numéricas
        if col in df_full.columns:
            df_full[col] = df_full[col].astype(float, errors='ignore')
    
    # Rellenar NaNs en columnas numéricas (si aún hay, replicando el comportamiento de entrenamiento)
    # Por ejemplo, las p36-p38 y p40-p42 si p35/p39 son 0.
    # En entrenamiento se rellenaron con 0 o la media. Aquí para predicción, necesitamos los valores finales que espera el modelo.
    # La imputación debería haber ocurrido en 'variablesSatisfaccion.py'. Si quedaron NaNs, asegúrate de un manejo consistente.
    for col in df_full.select_dtypes(include=np.number).columns:
        if df_full[col].isnull().any():
            df_full[col] = df_full[col].fillna(0) # Esto es una simplificación. Lo ideal es usar la misma lógica de imputación que en limpiezaDataSet.py.

    # Aplicar One-Hot Encoding al DataFrame completo
    df_full_processed = pd.get_dummies(df_full, columns=original_categorical_cols_for_ohe, drop_first=True, dtype=int)

    # Asegurar que el DataFrame procesado tenga EXACTAMENTE las mismas columnas y orden que el modelo espera
    final_df_for_prediction = pd.DataFrame(0, index=df_full_processed.index, columns=expected_feature_columns_for_model)
    for col in df_full_processed.columns:
        if col in final_df_for_prediction.columns:
            final_df_for_prediction[col] = df_full_processed[col]
    final_df_for_prediction = final_df_for_prediction[expected_feature_columns_for_model]

    print(f"✅ Dataset listo para predicción: {final_df_for_prediction.shape}")

except Exception as e:
    print(f"❌ Ocurrió un error al preparar el dataset para predicción: {e}")
    print(f"  Detalle del error: {e}")
    exit()


# --- 4. Generar predicciones para todo el dataset ---
print("\n🔮 Paso 4: Generando predicciones de satisfacción para todo el dataset.")
print("-" * 50)
try:
    df_full['nivel_satisfaccion_predicho'] = loaded_model.predict(final_df_for_prediction)
    print("✅ Predicciones de satisfacción generadas exitosamente.")
    print(df_full[['nivel_satisfaccion', 'nivel_satisfaccion_predicho']].head())

except Exception as e:
    print(f"❌ Ocurrió un error al generar predicciones para el dataset completo: {e}")
    print(f"  Detalle del error: {e}")
    # Para depuración, comparar columnas de df_full_processed y loaded_model.feature_names_in_
    # print(f"  Columnas en df_full_processed: {final_df_for_prediction.columns.tolist()}")
    # print(f"  Columnas esperadas por el modelo: {loaded_model.feature_names_in_.tolist()}")
    exit()

# --- 5. Realizar los análisis interpretativos solicitados ---
print("\n📊 Paso 5: Realizando análisis interpretativos.")
print("-" * 50)

# A. Nivel de Satisfacción Predicha por Modalidad
print("\n--- A. Nivel de Satisfacción Predicha por Modalidad ---")
satisfaction_by_modalidad = df_full.groupby('modalidad_nombre')['nivel_satisfaccion_predicho'].value_counts(normalize=True).unstack(fill_value=0) * 100
print(satisfaction_by_modalidad.round(1))

plt.figure(figsize=(10, 6))
ax = satisfaction_by_modalidad.plot(kind='bar', stacked=True, colormap='viridis') # Guardar el objeto Axes
plt.title('Distribución de Nivel de Satisfacción Predicha por Modalidad')
plt.xlabel('Modalidad')
plt.ylabel('Porcentaje de Estudiantes (%)')
plt.xticks(rotation=45)
plt.legend(title='Nivel de Satisfacción')
plt.tight_layout()

# Añadir etiquetas de porcentaje a las barras apiladas
for c in ax.containers:
    labels = [f'{v.get_height():.1f}%' if v.get_height() > 0 else '' for v in c] # Solo mostrar si > 0
    ax.bar_label(c, labels=labels, label_type='center', fontsize=8, color='black') # Añadir etiquetas en el centro

plt.savefig('satisfaccion_por_modalidad.png')
plt.show()
print("  ✅ Gráfico 'satisfaccion_por_modalidad.png' generado.")

# B. Nivel de Satisfacción Predicha por Género
print("\n--- B. Nivel de Satisfacción Predicha por Género ---")
df_full['sexo_nombre'] = df_full['sexo'].map({0: 'Femenino', 1: 'Masculino'})
satisfaction_by_sexo = df_full.groupby('sexo_nombre')['nivel_satisfaccion_predicho'].value_counts(normalize=True).unstack(fill_value=0) * 100
print(satisfaction_by_sexo.round(1))

plt.figure(figsize=(8, 5))
ax = satisfaction_by_sexo.plot(kind='bar', stacked=True, colormap='plasma') # Guardar el objeto Axes
plt.title('Distribución de Nivel de Satisfacción Predicha por Género')
plt.xlabel('Género')
plt.ylabel('Porcentaje de Estudiantes (%)')
plt.xticks(rotation=0)
plt.legend(title='Nivel de Satisfacción')
plt.tight_layout()

# Añadir etiquetas de porcentaje a las barras apiladas
for c in ax.containers:
    labels = [f'{v.get_height():.1f}%' if v.get_height() > 0 else '' for v in c]
    ax.bar_label(c, labels=labels, label_type='center', fontsize=8, color='white') # Color blanco para mejor contraste en plasma

plt.savefig('satisfaccion_por_genero.png')
plt.show()
print("  ✅ Gráfico 'satisfaccion_por_genero.png' generado.")


# C. Promedio de Satisfacción por Área
print("\n--- C. Promedio de Satisfacción por Área ---")
area_indices = [
    'indice_servicios_academicos',
    'indice_servicios_estudiantiles',
    'indice_infraestructura',
    'indice_investigacion',
    'indice_extension'
]
existing_area_indices = [idx for idx in area_indices if idx in df_full.columns]

if existing_area_indices:
    average_satisfaction_by_area = df_full[existing_area_indices].mean().sort_values(ascending=False)
    print(average_satisfaction_by_area.round(2))

    plt.figure(figsize=(10, 6))
    ax = average_satisfaction_by_area.plot(kind='bar', color=sns.color_palette("coolwarm", len(existing_area_indices))) # Guardar el objeto Axes
    plt.title('Promedio de Satisfacción por Área Temática (Escala 1-4)')
    plt.xlabel('Área de Satisfacción')
    plt.ylabel('Puntuación Promedio')
    plt.ylim(0, 4.2) # Ajustar el límite inferior a 0 para ver las barras pequeñas
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    # Añadir etiquetas de valor a las barras
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', fontsize=9) # Mostrar el valor promedio con 2 decimales
    
    plt.savefig('satisfaccion_promedio_por_area.png')
    plt.show()
    print("  ✅ Gráfico 'satisfaccion_promedio_por_area.png' generado.")
else:
    print("  ⚠️ No se encontraron columnas de índices de área para el análisis.")

# D. Análisis de variables más influyentes (ya hecho por entrenar_arbol.py, pero se puede reforzar)
print("\n--- D. Variables Más Influyentes en la Satisfacción General ---")
print("  Este análisis ya se realizó en 'entrenar_arbol.py' (Paso 5) y se guarda como 'importancia_caracteristicas_arbol_decision.png'.")
print("  Resume qué factores (preguntas de la encuesta o datos demográficos) el modelo considera más importantes para predecir la satisfacción.")

# --- E. Sugerencias de Preguntas Adicionales (para análisis cualitativo o futuras exploraciones) ---
print("\n--- E. Otras Preguntas para Futuras Exploraciones ---")
print("  1. ¿Existen diferencias significativas en la satisfacción predicha entre facultades o carreras?")
print("     (Puedes replicar el análisis A y B, agrupando por 'facultad' o 'carrera').")
print("  2. ¿Qué perfiles de estudiantes (combinación de modalidad, género, facultad, etc.) tienen la mayor/menor probabilidad de satisfacción 'Baja' o 'Alta'?")
print("     (Esto requeriría un análisis de segmentación o reglas de asociación sobre el dataset predicho).")
print("  3. ¿Cómo se comparan los resultados de satisfacción predicha con los resultados de satisfacción real (si tienes encuestas posteriores o grupos de control)?")
print("  4. ¿Qué 'p' específicas dentro de cada área (ej. 'p31' - Internet WiFi) tienen el promedio más bajo, indicando áreas de mejora concretas?")
print("     (Puedes calcular el promedio de cada 'p' numérica para la clase 'Baja' en tu dataset original).")
print("  5. ¿Cómo cambian las predicciones de satisfacción para un estudiante si mejoramos hipotéticamente un servicio particular (ej. p3 a 4)?")
print("     (Requiere simulación con el modelo cargado, cambiando un solo valor y prediciendo de nuevo).")


print(f"\n🎉 ANÁLISIS INTERPRETATIVO COMPLETADO EXITOSAMENTE!")
print("=" * 70)
print("  Revisa los archivos PNG generados para las visualizaciones.")