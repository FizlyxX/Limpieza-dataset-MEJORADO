import pandas as pd

df = pd.read_csv('Limpieza dataset/Dataset_limpio/Base_de_datos-Encuesta_de_Satisfacción_Estudiantil_2017-2019_limpio.csv', encoding='utf-8')

# 5. Ver valores únicos en variables demográficas
print("\n=== VARIABLES CATEGÓRICAS ===")

# Buscar columnas que podrían ser Sede, Facultad, etc.
posibles_categoricas = []
for col in df.columns:
    if df[col].dtype == 'object' or df[col].nunique() < 20:
        print(f"\n{col}:")
        print(f"  Valores únicos: {df[col].nunique()}")
        print(f"  Valores: {df[col].unique()[:10]}")  # Primeros 10
        posibles_categoricas.append(col)