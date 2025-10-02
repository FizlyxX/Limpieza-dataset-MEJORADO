import pandas as pd

df = pd.read_csv('C:/Users/leand/Downloads/Limpieza dataset/Dataset_limpio/Base_de_datos-Encuesta_de_Satisfacción_Estudiantil_2017-2019_limpio.csv', encoding='utf-8')

# 1. Ver información general del dataset
print("=== INFORMACIÓN GENERAL ===")
print(f"Dimensiones: {df.shape}")
print(f"Memoria utilizada: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# 2. Ver todas las columnas
print("\n=== NOMBRES DE COLUMNAS ===")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col}")

# 3. Ver los primeros registros
print("\n=== PRIMERAS 3 FILAS ===")
print(df.head(3))

# 4. Información de tipos de datos y valores faltantes
print("\n=== INFORMACIÓN DE COLUMNAS ===")
print(df.info())