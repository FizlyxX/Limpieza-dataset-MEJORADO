import joblib
import pandas as pd
import numpy as np

# --- CONFIGURACIÓN ---
MODEL_FILENAME = 'Limpieza dataset/pruebaModelo/modelo_arbol_satisfaccion.pkl'
# NO NECESITAMOS TRAINED_X_TRAIN_FILE AQUÍ. Obtendremos las columnas del modelo.

print("🚀 INICIANDO PREDICCIONES CON MODELO CARGADO")
print("=" * 70)

# --- 1. Cargar el modelo ---
print(f"\n📁 Paso 1: Cargando el modelo desde '{MODEL_FILENAME}'")
print("-" * 50)
try:
    loaded_model = joblib.load(MODEL_FILENAME)
    print("✅ Modelo cargado exitosamente.")
except FileNotFoundError:
    print(f"❌ Error: El archivo '{MODEL_FILENAME}' no se encontró en la ruta especificada.")
    print("   Asegúrate de que la ruta sea correcta y el modelo haya sido guardado.")
    exit()
except Exception as e:
    print(f"❌ Ocurrió un error al cargar el modelo: {e}")
    exit()

# --- 2. Obtener las columnas exactas que el modelo espera directamente del modelo cargado ---
# Esto es crucial para asegurar que los nuevos datos tengan el mismo formato que los datos de entrenamiento.
print("\n⚙️ Paso 2: Obteniendo la estructura de columnas esperadas directamente del modelo.")
print("-" * 50)
try:
    if hasattr(loaded_model, 'feature_names_in_'):
        expected_feature_columns = loaded_model.feature_names_in_.tolist()
    else:
        # Fallback si la versión de scikit-learn es muy antigua o el modelo no tiene este atributo
        # En este caso, tendrías que volver a la estrategia de cargar el X_train.csv
        # y aplicar OHE para obtener los nombres de las columnas.
        print("⚠️ Advertencia: El modelo cargado no tiene 'feature_names_in_'.")
        print("   Considera actualizar scikit-learn o usar un método alternativo para obtener las columnas.")
        # Aquí podrías reintroducir la lógica de cargar el X_train.csv y codificarlo
        # si es absolutamente necesario para tu versión de scikit-learn.
        # Por ahora, vamos a asumir que feature_names_in_ existe o fallará.
        raise AttributeError("El modelo no tiene 'feature_names_in_'. No se pueden obtener las columnas esperadas.")

    print(f"  Total de columnas esperadas por el modelo: {len(expected_feature_columns)}")
    print(f"  Ejemplo de columnas esperadas: {expected_feature_columns[:5]} ... {expected_feature_columns[-5:]}")
    
    # Identificar las columnas categóricas ORIGINALES que fueron sometidas a One-Hot Encoding.
    # Esta lista es la misma que usaste en tu script de entrenamiento para el OHE inicial.
    original_categorical_cols = [
        'periodo', 'centro', 'sede', 'facultad', 'carrera', 'nivel', 'p1',
        'es_presencial', 'es_virtual', 'es_mixto', 'modalidad_nombre'
    ]

except Exception as e:
    print(f"❌ Ocurrió un error al obtener la estructura de columnas del modelo: {e}")
    exit()

# --- Función para preprocesar nuevos datos ---
def preprocess_new_data(raw_data_df, original_cat_cols, model_expected_cols):
    """
    Aplica las mismas transformaciones (One-Hot Encoding) a los nuevos datos
    para que coincidan con el formato de entrenamiento del modelo.

    Args:
        raw_data_df (pd.DataFrame): DataFrame con los datos brutos del nuevo estudiante(s).
        original_cat_cols (list): Lista de nombres de columnas categóricas originales a codificar.
        model_expected_cols (list): Lista de nombres de columnas que el modelo espera,
                                  en el orden correcto, después de todas las transformaciones.

    Returns:
        pd.DataFrame: DataFrame preprocesado listo para la predicción.
    """
    # Rellenar NaN en columnas numéricas.
    # Esto es una simplificación. Lo IDEAL es que los datos de entrada pasen por
    # todo el pipeline de limpieza y manejo de NaNs de tu `limpiezaDataSet.py`
    # y `variablesSatisfaccion.py` antes de llegar aquí.
    for col in raw_data_df.select_dtypes(include=np.number).columns:
        raw_data_df[col] = raw_data_df[col].fillna(0) # O con la media/mediana global si aplica

    # Aplicar One-Hot Encoding a los datos brutos
    processed_df = pd.get_dummies(raw_data_df, columns=original_cat_cols, drop_first=True, dtype=int)

    # Asegurarse de que el DataFrame procesado tenga EXACTAMENTE las mismas columnas
    # que el modelo espera, rellenando con 0 si faltan o eliminando si sobran.
    final_df = pd.DataFrame(0, index=processed_df.index, columns=model_expected_cols)

    for col in processed_df.columns:
        if col in final_df.columns:
            final_df[col] = processed_df[col]
            
    final_df = final_df[model_expected_cols] # Asegurar el orden correcto
    
    return final_df

# --- 3. Preparar nuevos datos para la predicción (ejemplo de estudiante manual) ---
print("\n📊 Paso 3: Preparando datos de ejemplo para la predicción")
print("-" * 50)

# Definir la estructura de las columnas originales que se esperarían en la entrada bruta.
# Esto incluye TODAS las columnas que tu `X_train` (antes del OHE) pudo haber tenido.
# Lista de columnas de tu encabezado de X_train.csv
original_raw_columns_full = [
    'año', 'periodo', 'Id', 'centro', 'sede', 'facultad', 'carrera', 'nivel', 'sexo', 'turno', 'p1',
    'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9', 'p10', 'p11', 'p12', 'p13', 'p14', 'p15', 'p16', 'p17', 'p18', 'p19',
    'p20', 'p21', 'p22', 'p23', 'p24', 'p25', 'p26', 'p27', 'p28', 'p29', 'p30', 'p31', 'p32', 'p33', 'p34',
    'p35', 'p36', 'p37', 'p38', 'p39', 'p40', 'p41', 'p42',
    'es_presencial', 'es_virtual', 'es_mixto', 'modalidad_nombre'
]


new_student_raw_data_dict = {
    'año': 2024,
    'periodo': 'PRIMER SEMESTRE',
    'Id': 100000,
    'centro': 'AGRUPACIÓN SEDE 1',
    'sede': 'SEDE 1',
    'facultad': 'FACULTAD 1',
    'carrera': 'LICENCIATURA 01', # ASEGURATE QUE ESTA CARRERA EXISTIO EN EL DATASET DE ENTRENAMIENTO
    'nivel': 'I',
    'sexo': 1, # 0 para F, 1 para M
    'turno': 0, # 0 para D, 1 para N
    'p1': 'Presencial 01', # Tipo de clases original (String)
    # Rellenar todas las p2 a p42 con valores (ej. 3.0) o NaN si aplica
    **{f'p{i}': 3.0 for i in range(2, 35)}, # Servicios e infraestructura
    'p35': 0, # No participa en investigación
    'p36': np.nan, 'p37': np.nan, 'p38': np.nan,
    'p39': 0, # No participa en extensión
    'p40': np.nan, 'p41': np.nan, 'p42': np.nan,
    # Estas variables binarias/categóricas son el resultado de un preprocesamiento anterior
    # pero deben incluirse aquí si también están en original_categorical_cols
    'es_presencial': 1,
    'es_virtual': 0,
    'es_mixto': 0,
    'modalidad_nombre': 'Presencial' # Nombre de modalidad original (String)
}

# Creamos el DataFrame `df_new_student_raw` asegurando que tenga todas estas columnas.
df_new_student_raw = pd.DataFrame(columns=original_raw_columns_full)
df_new_student_raw = pd.concat([df_new_student_raw, pd.DataFrame([new_student_raw_data_dict])], ignore_index=True)

# Aseguramos que los tipos de datos sean los correctos ANTES de pasar a preprocess_new_data
for col in ['año', 'Id', 'sexo', 'turno', 'p35', 'p39', 'es_presencial', 'es_virtual', 'es_mixto']:
    if col in df_new_student_raw.columns:
        # Usar pd.Int64Dtype() para enteros que pueden contener NaN
        df_new_student_raw[col] = df_new_student_raw[col].astype(pd.Int64Dtype())

for col in [f'p{i}' for i in range(2, 35)] + [f'p{i}' for i in range(36, 39)] + [f'p{i}' for i in range(40, 43)]:
    if col in df_new_student_raw.columns:
        df_new_student_raw[col] = df_new_student_raw[col].astype(float)


print("\n  Preprocesando datos del estudiante manual...")
processed_new_student = preprocess_new_data(df_new_student_raw, original_categorical_cols, expected_feature_columns)
print("  ✅ Datos preprocesados para predicción.")
print(f"  Dimensiones de los datos preprocesados: {processed_new_student.shape}")
print(f"  Primeras 5 columnas preprocesadas: {processed_new_student.iloc[0, :5].tolist()}")
print(f"  Últimas 5 columnas preprocesadas: {processed_new_student.iloc[0, -5:].tolist()}")


# --- 4. Realizar la predicción con el modelo cargado ---
print("\n🔮 Paso 4: Realizando predicción para el estudiante manual")
print("-" * 50)

try:
    predicted_satisfaction = loaded_model.predict(processed_new_student)
    
    print(f"✅ Predicción de nivel de satisfacción para el estudiante manual: {predicted_satisfaction[0]}")
    print("\n🎉 Predicción completada.")

except Exception as e:
    print(f"❌ Ocurrió un error al realizar la predicción: {e}")
    print(f"  Error detallado: {e}")
    print(f"  Columnas de entrada a la predicción: {processed_new_student.columns.tolist()}")
    print(f"  Tipos de datos de entrada: {processed_new_student.dtypes}")
    exit()

# --- FIN DEL PROCESO DE PREDICCIÓN ---
print("\n--- FIN DEL PROCESO DE PREDICCIÓN ---")
print("=" * 70)