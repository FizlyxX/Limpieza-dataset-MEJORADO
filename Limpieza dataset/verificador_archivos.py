"""
🔍 VERIFICADOR DE ARCHIVOS DE DIVISIÓN DE DATOS
===============================================
Busca los archivos de división de datos en diferentes ubicaciones
"""

import os
import glob

def buscar_archivos_division():
    """Busca los archivos de división de datos en el directorio actual"""
    
    print("🔍 BUSCANDO ARCHIVOS DE DIVISIÓN DE DATOS")
    print("=" * 50)
    
    # Archivos que necesitamos
    archivos_necesarios = [
        'X_train.csv',
        'X_test.csv', 
        'y_train.csv',
        'y_test.csv'
    ]
    
    print("📋 Archivos necesarios:")
    for archivo in archivos_necesarios:
        print(f"   - {archivo}")
    
    print("\n🔍 Búsqueda en directorio actual y subdirectorios:")
    
    archivos_encontrados = {}
    
    # Buscar en directorio actual
    print("\n📁 Directorio actual:")
    for archivo in archivos_necesarios:
        if os.path.exists(archivo):
            archivos_encontrados[archivo] = os.path.abspath(archivo)
            print(f"   ✅ {archivo} - ENCONTRADO")
        else:
            print(f"   ❌ {archivo} - NO ENCONTRADO")
    
    # Buscar en subdirectorios
    print("\n📁 Buscando en subdirectorios:")
    for archivo in archivos_necesarios:
        if archivo not in archivos_encontrados:
            # Buscar recursivamente
            matches = glob.glob(f"**/{archivo}", recursive=True)
            if matches:
                archivos_encontrados[archivo] = os.path.abspath(matches[0])
                print(f"   ✅ {archivo} - ENCONTRADO en: {matches[0]}")
            else:
                print(f"   ❌ {archivo} - NO ENCONTRADO en subdirectorios")
    
    # Mostrar resumen
    print(f"\n📊 RESUMEN:")
    print(f"   Archivos encontrados: {len(archivos_encontrados)}/{len(archivos_necesarios)}")
    
    if len(archivos_encontrados) == len(archivos_necesarios):
        print("   ✅ Todos los archivos están disponibles")
        
        # Verificar si están en la misma carpeta
        directorios = set(os.path.dirname(path) for path in archivos_encontrados.values())
        
        if len(directorios) == 1:
            directorio_comun = list(directorios)[0]
            if directorio_comun == '':
                directorio_comun = '.'
            print(f"   📁 Todos los archivos están en: {directorio_comun}")
            return directorio_comun
        else:
            print("   ⚠️ Los archivos están en diferentes directorios:")
            for archivo, path in archivos_encontrados.items():
                print(f"      {archivo}: {os.path.dirname(path) or '.'}")
            return None
    else:
        print("   ❌ Faltan archivos de división de datos")
        print("\n💡 POSIBLES SOLUCIONES:")
        print("   1. Ejecuta primero el script de división de datos (Paso 2)")
        print("   2. Verifica que los archivos se hayan generado correctamente")
        print("   3. Asegúrate de estar en el directorio correcto")
        return None

def listar_archivos_csv():
    """Lista todos los archivos CSV en el directorio actual"""
    print("\n📄 ARCHIVOS CSV DISPONIBLES:")
    print("-" * 40)
    
    # Buscar archivos CSV
    archivos_csv = glob.glob("**/*.csv", recursive=True)
    
    if archivos_csv:
        for i, archivo in enumerate(archivos_csv, 1):
            tamaño = os.path.getsize(archivo)
            print(f"   {i:2d}. {archivo} ({tamaño:,} bytes)")
    else:
        print("   ❌ No se encontraron archivos CSV")
    
    return archivos_csv

def main():
    """Función principal"""
    
    # Buscar archivos de división
    directorio_encontrado = buscar_archivos_division()
    
    # Listar todos los CSV disponibles
    archivos_csv = listar_archivos_csv()
    
    # Sugerencias
    print("\n💡 SUGERENCIAS:")
    print("-" * 20)
    
    if directorio_encontrado:
        if directorio_encontrado != 'datos_divididos':
            print(f"✅ Modifica el script de entrenamiento para usar:")
            print(f"   EntrenadorModelos(directorio_datos='{directorio_encontrado}')")
        else:
            print("✅ Los archivos están en la ubicación correcta")
            print("   Puedes ejecutar el script de entrenamiento directamente")
    else:
        print("❌ Necesitas ejecutar primero el script de división de datos")
        print("   O verificar que los archivos estén en la ubicación correcta")
    
    # Verificar si existe el archivo de datos original
    print("\n🔍 VERIFICANDO DATOS ORIGINALES:")
    posibles_archivos_datos = [
        'datos_limpios.csv',
        'dataset_limpio.csv', 
        'datos_procesados.csv',
        'datos_final.csv'
    ]
    
    for archivo in posibles_archivos_datos:
        if os.path.exists(archivo):
            print(f"   ✅ {archivo} - ENCONTRADO")
            break
    else:
        print("   ⚠️ No se encontró archivo de datos original")
        if archivos_csv:
            print("   📄 Archivos CSV disponibles que podrían ser los datos:")
            for archivo in archivos_csv[:5]:  # Mostrar solo los primeros 5
                if 'train' not in archivo.lower() and 'test' not in archivo.lower():
                    print(f"      - {archivo}")

if __name__ == "__main__":
    main()