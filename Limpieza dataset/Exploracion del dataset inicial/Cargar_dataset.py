# Cargar y explorar el dataset
import pandas as pd
import numpy as np

df = pd.read_csv('C:/Users/leand/Downloads/Limpieza dataset/Dataset_limpio/Base_de_datos-Encuesta_de_Satisfacción_Estudiantil_2017-2019_limpio.csv', encoding='utf-8')
print(f"Dimensiones: {df.shape}")
print(df.info())
print(df.describe())