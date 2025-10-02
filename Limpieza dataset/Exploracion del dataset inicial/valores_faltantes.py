import pandas as pd

df = pd.read_csv('C:/Users/leand/Downloads/Limpieza dataset/Dataset_limpio/Base_de_datos-Encuesta_de_Satisfacción_Estudiantil_2017-2019_limpio.csv', encoding='utf-8')

print(df['p1'].unique())  # Modalidades
print(df['sexo'].unique())  # Sexo
print(df['p2'].unique())   # Ejemplo de satisfacción