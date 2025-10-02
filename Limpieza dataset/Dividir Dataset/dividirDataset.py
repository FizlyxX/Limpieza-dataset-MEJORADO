import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

print("🔄 PASO 2: DIVISIÓN DE DATOS PARA ENTRENAMIENTO")
print("=" * 60)

# Cargar el dataset
print("📁 Cargando dataset...")
try:
    df = pd.read_csv('Limpieza dataset/dataset_con_variable_objetivo.csv')
    print(f"✅ Dataset cargado exitosamente: {df.shape}")
except FileNotFoundError:
    print("❌ Error: No se encontró el archivo 'dataset_con_variable_objetivo.csv'")
    print("   Por favor, asegúrate de que el archivo esté en el directorio actual")
    exit()

# Verificar que existe la variable objetivo
if 'nivel_satisfaccion' not in df.columns:
    print("❌ Error: No se encontró la columna 'nivel_satisfaccion'")
    print("   Columnas disponibles:", list(df.columns))
    exit()

print(f"📊 Estudiantes totales: {len(df)}")
print(f"🎯 Variable objetivo: nivel_satisfaccion")

# Verificar distribución de la variable objetivo
print("\n📈 DISTRIBUCIÓN DE LA VARIABLE OBJETIVO:")
print("-" * 50)
distribucion_objetivo = df['nivel_satisfaccion'].value_counts().sort_index()
print(distribucion_objetivo)
print(f"\nPorcentajes:")
for categoria, cantidad in distribucion_objetivo.items():
    porcentaje = (cantidad / len(df)) * 100
    print(f"  {categoria}: {cantidad} ({porcentaje:.1f}%)")

# Identificar variables predictoras (features)
print("\n🔍 IDENTIFICACIÓN DE VARIABLES PREDICTORAS:")
print("-" * 50)

# Excluir variables que no deben usarse como predictoras
columnas_excluir = [
    'nivel_satisfaccion',           # Variable objetivo categórica
    'nivel_satisfaccion_num',       # Variable objetivo numérica
    'satisfaccion_general',         # Índice general (es la base de la variable objetivo)
    'satisfaccion_ponderada',       # Satisfacción ponderada
    'peso_total',                   # Peso total
    # Índices parciales (podrían considerarse como variables derivadas)
    'indice_servicios_academicos',
    'indice_servicios_estudiantiles', 
    'indice_infraestructura',
    'indice_investigacion',
    'indice_extension'
]

# Variables predictoras (features)
variables_predictoras = [col for col in df.columns if col not in columnas_excluir]
print(f"📊 Variables predictoras identificadas: {len(variables_predictoras)}")
print("Variables excluidas:")
for var in columnas_excluir:
    if var in df.columns:
        print(f"  - {var}")

print(f"\nPrimeras 10 variables predictoras:")
for i, var in enumerate(variables_predictoras[:10]):
    print(f"  {i+1}. {var}")
if len(variables_predictoras) > 10:
    print(f"  ... y {len(variables_predictoras) - 10} más")

# Preparar datos para la división
print("\n🔧 PREPARACIÓN DE DATOS PARA DIVISIÓN:")
print("-" * 50)

# Verificar valores faltantes en variables predictoras
print("Verificando valores faltantes...")
valores_faltantes = df[variables_predictoras].isnull().sum()
vars_con_faltantes = valores_faltantes[valores_faltantes > 0]

if len(vars_con_faltantes) > 0:
    print(f"⚠️  Variables con valores faltantes:")
    for var, cantidad in vars_con_faltantes.items():
        porcentaje = (cantidad / len(df)) * 100
        print(f"  - {var}: {cantidad} ({porcentaje:.1f}%)")
else:
    print("✅ No hay valores faltantes en las variables predictoras")

# Definir X (variables predictoras) y y (variable objetivo)
X = df[variables_predictoras].copy()
y = df['nivel_satisfaccion'].copy()

print(f"\n📊 RESUMEN DE DATOS:")
print(f"  - Características (X): {X.shape}")
print(f"  - Variable objetivo (y): {y.shape}")

# DIVISIÓN DE DATOS
print("\n🔀 DIVISIÓN DE DATOS:")
print("-" * 50)

# Configuración de la división
test_size = 0.25  # 25% para prueba, 75% para entrenamiento
random_state = 42  # Para reproducibilidad

print(f"📊 Configuración de división:")
print(f"  - Entrenamiento: {(1-test_size)*100:.0f}%")
print(f"  - Prueba: {test_size*100:.0f}%")
print(f"  - Semilla aleatoria: {random_state}")

# Realizar la división estratificada (mantiene las proporciones de cada clase)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=test_size, 
    random_state=random_state,
    stratify=y  # Mantiene las proporciones de cada categoría
)

print(f"\n✅ DIVISIÓN COMPLETADA:")
print(f"📚 Conjunto de ENTRENAMIENTO:")
print(f"  - Características: {X_train.shape}")
print(f"  - Etiquetas: {y_train.shape}")

print(f"🧪 Conjunto de PRUEBA:")
print(f"  - Características: {X_test.shape}")
print(f"  - Etiquetas: {y_test.shape}")

# Verificar que las proporciones se mantuvieron
print(f"\n📈 VERIFICACIÓN DE DISTRIBUCIONES:")
print("-" * 50)

print("CONJUNTO DE ENTRENAMIENTO:")
dist_train = y_train.value_counts().sort_index()
for categoria, cantidad in dist_train.items():
    porcentaje = (cantidad / len(y_train)) * 100
    print(f"  {categoria}: {cantidad} ({porcentaje:.1f}%)")

print("\nCONJUNTO DE PRUEBA:")
dist_test = y_test.value_counts().sort_index()
for categoria, cantidad in dist_test.items():
    porcentaje = (cantidad / len(y_test)) * 100
    print(f"  {categoria}: {cantidad} ({porcentaje:.1f}%)")

# Guardar los conjuntos divididos
print(f"\n💾 GUARDANDO CONJUNTOS DE DATOS:")
print("-" * 50)

# Guardar características de entrenamiento
X_train.to_csv('X_train.csv', index=False)
print("✅ X_train.csv guardado")

# Guardar características de prueba
X_test.to_csv('X_test.csv', index=False)
print("✅ X_test.csv guardado")

# Guardar etiquetas de entrenamiento
y_train.to_csv('y_train.csv', index=False)
print("✅ y_train.csv guardado")

# Guardar etiquetas de prueba
y_test.to_csv('y_test.csv', index=False)
print("✅ y_test.csv guardado")

# Crear un archivo de resumen - SECCIÓN CORREGIDA
resumen = {
    'total_estudiantes': int(len(df)),
    'variables_predictoras': int(len(variables_predictoras)),
    'entrenamiento_size': int(len(X_train)),
    'prueba_size': int(len(X_test)),
    'porcentaje_entrenamiento': float((len(X_train) / len(df)) * 100),
    'porcentaje_prueba': float((len(X_test) / len(df)) * 100),
    'distribucion_original': {str(k): int(v) for k, v in distribucion_objetivo.items()},
    'distribucion_entrenamiento': {str(k): int(v) for k, v in dist_train.items()},
    'distribucion_prueba': {str(k): int(v) for k, v in dist_test.items()},
    'variables_excluidas': columnas_excluir,
    'random_state': int(random_state)
}

# Guardar resumen en formato JSON
import json
with open('resumen_division_datos.json', 'w', encoding='utf-8') as f:
    json.dump(resumen, f, indent=2, ensure_ascii=False)
print("✅ resumen_division_datos.json guardado")

# Crear visualización de la división
print(f"\n📊 CREANDO VISUALIZACIONES:")
print("-" * 50)

plt.figure(figsize=(15, 10))

# 1. Distribución original vs dividida
plt.subplot(2, 3, 1)
categorias = list(distribucion_objetivo.index)
valores_original = list(distribucion_objetivo.values)
valores_train = [dist_train[cat] for cat in categorias]
valores_test = [dist_test[cat] for cat in categorias]

x = np.arange(len(categorias))
width = 0.25

plt.bar(x - width, valores_original, width, label='Original', alpha=0.8)
plt.bar(x, valores_train, width, label='Entrenamiento', alpha=0.8)
plt.bar(x + width, valores_test, width, label='Prueba', alpha=0.8)

plt.xlabel('Nivel de Satisfacción')
plt.ylabel('Cantidad de Estudiantes')
plt.title('Distribución por Conjuntos')
plt.xticks(x, categorias)
plt.legend()
plt.grid(axis='y', alpha=0.3)

# 2. Porcentajes de división
plt.subplot(2, 3, 2)
sizes = [len(X_train), len(X_test)]
labels = [f'Entrenamiento\n({len(X_train):,})', f'Prueba\n({len(X_test):,})']
colors = ['lightblue', 'lightcoral']
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
plt.title('División de Datos')

# 3. Distribución por modalidad en entrenamiento
if 'modalidad_nombre' in df.columns:
    plt.subplot(2, 3, 3)
    modalidad_train = df.loc[X_train.index, 'modalidad_nombre'].value_counts()
    plt.bar(modalidad_train.index, modalidad_train.values, alpha=0.8)
    plt.xlabel('Modalidad')
    plt.ylabel('Estudiantes')
    plt.title('Modalidad en Entrenamiento')
    plt.xticks(rotation=45)

# 4. Distribución por modalidad en prueba
if 'modalidad_nombre' in df.columns:
    plt.subplot(2, 3, 4)
    modalidad_test = df.loc[X_test.index, 'modalidad_nombre'].value_counts()
    plt.bar(modalidad_test.index, modalidad_test.values, alpha=0.8, color='coral')
    plt.xlabel('Modalidad')
    plt.ylabel('Estudiantes')
    plt.title('Modalidad en Prueba')
    plt.xticks(rotation=45)

# 5. Comparación de proporciones
plt.subplot(2, 3, 5)
prop_original = [v/len(df)*100 for v in distribucion_objetivo.values]
prop_train = [v/len(y_train)*100 for v in valores_train]
prop_test = [v/len(y_test)*100 for v in valores_test]

x = np.arange(len(categorias))
plt.plot(x, prop_original, 'o-', label='Original', linewidth=2, markersize=8)
plt.plot(x, prop_train, 's-', label='Entrenamiento', linewidth=2, markersize=8)
plt.plot(x, prop_test, '^-', label='Prueba', linewidth=2, markersize=8)

plt.xlabel('Nivel de Satisfacción')
plt.ylabel('Porcentaje (%)')
plt.title('Comparación de Proporciones')
plt.xticks(x, categorias)
plt.legend()
plt.grid(True, alpha=0.3)

# 6. Información de variables
plt.subplot(2, 3, 6)
info_vars = [
    f'Total variables: {len(variables_predictoras)}',
    f'Variables excluidas: {len(columnas_excluir)}',
    f'Estudiantes: {len(df):,}',
    f'Entrenamiento: {len(X_train):,}',
    f'Prueba: {len(X_test):,}'
]
plt.text(0.1, 0.5, '\n'.join(info_vars), fontsize=12, verticalalignment='center')
plt.xlim(0, 1)
plt.ylim(0, 1)
plt.axis('off')
plt.title('Resumen de División')

plt.tight_layout()
plt.savefig('division_datos_visualizacion.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Visualización guardada como 'division_datos_visualizacion.png'")

print(f"\n🎉 PASO 2 COMPLETADO EXITOSAMENTE!")
print("=" * 60)
print("📁 Archivos generados:")
print("  - X_train.csv (características de entrenamiento)")
print("  - X_test.csv (características de prueba)")  
print("  - y_train.csv (etiquetas de entrenamiento)")
print("  - y_test.csv (etiquetas de prueba)")
print("  - resumen_division_datos.json (resumen detallado)")
print("  - division_datos_visualizacion.png (gráficos)")

print(f"\n🔜 PRÓXIMO PASO:")
print("   Paso 3: Selección y entrenamiento de modelos de Machine Learning")
print("   ¡Ahora puedes proceder a entrenar diferentes algoritmos!")