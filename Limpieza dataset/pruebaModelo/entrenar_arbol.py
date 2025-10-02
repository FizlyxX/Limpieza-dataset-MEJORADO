import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib

# --- CONFIGURACIÓN GENERAL ---
RANDOM_STATE = 42
MODEL_FILENAME = 'modelo_arbol_satisfaccion.pkl'
VIZ_CONFUSION_MATRIX_FILENAME = 'matriz_conf_arbol_decision.png'
VIZ_FEATURE_IMPORTANCE_FILENAME = 'importancia_caracteristicas_arbol_decision.png'
VIZ_DECISION_TREE_FILENAME = 'arbol_decision_estructura.png'

print("🚀 INICIANDO ENTRENAMIENTO Y EVALUACIÓN DEL ÁRBOL DE DECISIÓN")
print("=" * 70)

# --- 1. Cargar los Datos Divididos ---
print("\n📁 PASO 1: CARGANDO CONJUNTOS DE DATOS")
print("-" * 50)
try:
    X_train = pd.read_csv('Limpieza dataset/Dividir Dataset/X_train.csv')
    X_test = pd.read_csv('Limpieza dataset/Dividir Dataset/X_test.csv')

    # Cargar y_train y y_test. Asegúrate de que no se carguen con un índice que rompa la correspondencia.
    # Leer sin index=False al guardar puede generar este problema si el índice original no se reseteó.
    # La forma más segura es resetear el índice de X_train y X_test también si no lo hiciste antes,
    # o simplemente asegurarte que y_train y y_test no tengan un índice 'residual'
    y_train = pd.read_csv('Limpieza dataset/Dividir Dataset/y_train.csv')
    y_test = pd.read_csv('Limpieza dataset/Dividir Dataset/y_test.csv')

    # Convertir a Series. Si el CSV tiene un encabezado, será la primera columna.
    # Si y_train.csv fue guardado sin index=False, podría haber cargado un índice numerado como una columna
    # o haber mantenido el índice original del DataFrame antes de la división.
    # La forma más robusta es simplemente seleccionar la única columna relevante si es un DataFrame.
    if y_train.shape[1] > 1: # Si tiene más de una columna (ej. la primera es el índice)
        y_train = y_train.iloc[:, 1] # Asumir que la segunda columna es la etiqueta
    else:
        y_train = y_train.iloc[:, 0] # Si solo tiene una columna

    if y_test.shape[1] > 1:
        y_test = y_test.iloc[:, 1]
    else:
        y_test = y_test.iloc[:, 0]


    print("✅ Conjuntos de datos cargados exitosamente.")
    print(f"  - Dimensiones X_train: {X_train.shape}")
    print(f"  - Dimensiones y_train: {y_train.shape}")
    print(f"  - Dimensiones X_test: {X_test.shape}")
    print(f"  - Dimensiones y_test: {y_test.shape}")

except FileNotFoundError:
    print("❌ Error: Asegúrate de que los archivos CSV (X_train.csv, X_test.csv, y_train.csv, y_test.csv) existan en el directorio actual.")
    print("   Primero ejecuta 'dividirDataset.py'.")
    exit()
except Exception as e:
    print(f"❌ Ocurrió un error al cargar los datos: {e}")
    exit()

# --- NUEVO PASO: Codificación de Variables Categóricas en X_train y X_test ---
# ESTE BLOQUE DE CÓDIGO PERMANECE IGUAL AL ANTERIOR
print("\n🔄 PASO 1.5: CODIFICANDO VARIABLES CATEGÓRICAS RESTANTES")
print("-" * 50)

categorical_cols_train = X_train.select_dtypes(include=['object']).columns
categorical_cols_test = X_test.select_dtypes(include=['object']).columns

all_categorical_cols = list(set(categorical_cols_train) | set(categorical_cols_test))

if not all_categorical_cols:
    print("  ✅ No se encontraron columnas categóricas tipo 'object' en X_train o X_test. Saltando codificación.")
else:
    print(f"  Columnas categóricas a codificar: {all_categorical_cols}")

    combined_X = pd.concat([X_train, X_test], ignore_index=True)

    cols_to_encode = [col for col in all_categorical_cols if col in combined_X.columns]

    if cols_to_encode:
        print(f"  Aplicando One-Hot Encoding a: {cols_to_encode}")
        combined_X_encoded = pd.get_dummies(combined_X, columns=cols_to_encode, drop_first=True, dtype=int)

        X_train = combined_X_encoded.iloc[:len(X_train)]
        X_test = combined_X_encoded.iloc[len(X_train):]

        missing_in_test = set(X_train.columns) - set(X_test.columns)
        for c in missing_in_test:
            X_test[c] = 0

        missing_in_train = set(X_test.columns) - set(X_train.columns)
        for c in missing_in_train:
            X_train[c] = 0

        X_test = X_test[X_train.columns]

        print(f"  ✅ Codificación completada. Nuevas dimensiones:")
        print(f"    - X_train (codificado): {X_train.shape}")
        print(f"    - X_test (codificado): {X_test.shape}")
        print(f"  Columnas después de codificación (primeras 5): {X_train.columns.tolist()[:5]}...")
    else:
        print("  ⚠️ No se encontraron columnas categóricas válidas para codificar.")

# --- 2. Inicializar y Entrenar el Modelo de Árbol de Decisión ---
print("\n🌳 PASO 2: ENTRENANDO EL MODELO DE ÁRBOL DE DECISIÓN")
print("-" * 50)

tree_classifier = DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5)

print(f"  - Parámetros iniciales del modelo: {tree_classifier.get_params()}")

try:
    # **VERIFICACIÓN CRÍTICA DE DIMENSIONES ANTES DE ENTRENAR**
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(f"Las dimensiones de X_train ({X_train.shape[0]}) y y_train ({y_train.shape[0]}) no coinciden. Por favor, revisa el proceso de división y guardado.")
    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError(f"Las dimensiones de X_test ({X_test.shape[0]}) y y_test ({y_test.shape[0]}) no coinciden. Por favor, revisa el proceso de división y guardado.")

    tree_classifier.fit(X_train, y_train)
    print("✅ Modelo de Árbol de Decisión entrenado exitosamente.")
except ValueError as ve: # Captura el error específico que lanzamos
    print(f"❌ Error de dimensión: {ve}")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  X_test shape: {X_test.shape}")
    print(f"  y_test shape: {y_test.shape}")
    print("  Asegúrate de que tus archivos y_train.csv y y_test.csv solo contengan la columna de etiquetas y que no haya índices adicionales.")
    exit()
except Exception as e:
    print(f"❌ Ocurrió un error inesperado durante el entrenamiento del modelo: {e}")
    print(f"  Revisa los tipos de datos en X_train antes de entrenar:")
    print(X_train.info())
    exit()

# --- 3. Realizar Predicciones ---
print("\n🔮 PASO 3: REALIZANDO PREDICCIONES EN EL CONJUNTO DE PRUEBA")
print("-" * 50)

try:
    y_pred_tree = tree_classifier.predict(X_test)
    print("✅ Predicciones realizadas exitosamente.")
    print(f"  - Primeras 5 predicciones: {y_pred_tree[:5]}")
    print(f"  - Primeras 5 etiquetas reales: {y_test.head().tolist()}")
except Exception as e:
    print(f"❌ Ocurrió un error al realizar predicciones: {e}")
    exit()

# --- 4. Evaluar el Modelo ---
print("\n📊 PASO 4: EVALUACIÓN DEL MODELO DE ÁRBOL DE DECISIÓN")
print("-" * 50)

try:
    accuracy = accuracy_score(y_test, y_pred_tree)
    precision = precision_score(y_test, y_pred_tree, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred_tree, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred_tree, average='weighted', zero_division=0)

    print(f"  - Precisión (Accuracy): {accuracy:.4f}")
    print(f"  - Precisión (Precision, Weighted): {precision:.4f}")
    print(f"  - Exhaustividad (Recall, Weighted): {recall:.4f}")
    print(f"  - Puntuación F1 (F1-Score, Weighted): {f1:.4f}")

    print("\n  Reporte de Clasificación:")
    print(classification_report(y_test, y_pred_tree, zero_division=0))

    print("\n  Matriz de Confusión:")
    cm = confusion_matrix(y_test, y_pred_tree)
    print(cm)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=np.sort(y_test.unique()), yticklabels=np.sort(y_test.unique()))
    plt.xlabel('Clase Predicha')
    plt.ylabel('Clase Verdadera')
    plt.title('Matriz de Confusión del Árbol de Decisión')
    plt.savefig(VIZ_CONFUSION_MATRIX_FILENAME, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"  ✅ Matriz de Confusión guardada como '{VIZ_CONFUSION_MATRIX_FILENAME}'")

except Exception as e:
    print(f"❌ Ocurrió un error durante la evaluación del modelo: {e}")

# --- 5. Análisis de las Variables Más Influyentes (Feature Importance) ---
print("\n🔍 PASO 5: ANÁLISIS DE LAS VARIABLES MÁS INFLUYENTES")
print("-" * 50)

try:
    feature_importances = tree_classifier.feature_importances_
    features = X_train.columns

    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': feature_importances
    }).sort_values(by='Importance', ascending=False)

    print("  Top 15 Variables Más Influyentes:")
    print(importance_df.head(15).to_string(index=False))

    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=importance_df.head(15), palette='viridis')
    plt.title('Importancia de las Características (Árbol de Decisión)')
    plt.xlabel('Importancia')
    plt.ylabel('Característica')
    plt.tight_layout()
    plt.savefig(VIZ_FEATURE_IMPORTANCE_FILENAME, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"  ✅ Gráfico de Importancia de Características guardado como '{VIZ_FEATURE_IMPORTANCE_FILENAME}'")

except Exception as e:
    print(f"❌ Ocurrió un error al analizar la importancia de las características: {e}")

# --- 6. Visualización de la Estructura del Árbol (Opcional, para árboles pequeños) ---
print("\n🌲 PASO 6: VISUALIZACIÓN DE LA ESTRUCTURA DEL ÁRBOL (PARA ÁRBOLES PEQUEÑOS)")
print("-" * 50)

if tree_classifier.max_depth <= 5:
    try:
        class_names_ordered = sorted(y_test.unique().astype(str))

        plt.figure(figsize=(25, 15))
        plot_tree(tree_classifier,
                  feature_names=X_train.columns.tolist(),
                  class_names=class_names_ordered,
                  filled=True,
                  rounded=True,
                  fontsize=10)
        plt.title(f'Estructura del Árbol de Decisión (Profundidad Máxima: {tree_classifier.max_depth})', fontsize=16)
        plt.savefig(VIZ_DECISION_TREE_FILENAME, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"  ✅ Estructura del Árbol de Decisión guardada como '{VIZ_DECISION_TREE_FILENAME}'")
    except Exception as e:
        print(f"  ⚠️ No se pudo generar la visualización del árbol completo (puede ser demasiado grande o por error): {e}")
else:
    print(f"  ⚠️ La profundidad del árbol ({tree_classifier.max_depth}) es demasiado grande para una visualización legible.")
    print(f"     Considera reducir 'max_depth' en DecisionTreeClassifier si deseas visualizarlo.")


# --- 7. Guardar el Modelo Entrenado ---
print("\n💾 PASO 7: GUARDANDO EL MODELO ENTRENADO")
print("-" * 50)

try:
    joblib.dump(tree_classifier, MODEL_FILENAME)
    print(f"✅ Modelo de Árbol de Decisión guardado como '{MODEL_FILENAME}'")
except Exception as e:
    print(f"❌ Ocurrió un error al guardar el modelo: {e}")

print(f"\n🎉 PROCESO DE ENTRENAMIENTO Y EVALUACIÓN COMPLETADO EXITOSAMENTE!")
print("=" * 70)
print(f"  Ahora tienes un modelo entrenado y guardado ('{MODEL_FILENAME}').")
print("  Puedes cargarlo en el futuro para hacer nuevas predicciones o integrarlo en una aplicación.")
print("\n  Archivos de resultados generados:")
print(f"  - {VIZ_CONFUSION_MATRIX_FILENAME}")
print(f"  - {VIZ_FEATURE_IMPORTANCE_FILENAME}")
if tree_classifier.max_depth <= 5:
    print(f"  - {VIZ_DECISION_TREE_FILENAME}")
print(f"  - {MODEL_FILENAME}")