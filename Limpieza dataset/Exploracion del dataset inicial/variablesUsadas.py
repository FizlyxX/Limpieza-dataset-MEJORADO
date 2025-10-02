variables_demograficas = [
    'sede',        # 7 sedes diferentes (importante para diferencias regionales)
    'facultad',    # 6 facultades (cada una tiene características únicas)
    'carrera',     # 103 carreras (muy específico, posible alta predictividad)
    'nivel',       # Año de estudio (I, II, III, IV, V)
    'sexo',        # M/F (puede haber diferencias de percepción)
    'turno',       # Diurno/Nocturno (estudiantes nocturnos suelen trabajar)
    'p1'          # Modalidad: Presencial 01/02, Mixto (CRÍTICA para tu modelo)
]

# Variables de servicios (p2-p19) - MUY IMPORTANTES
variables_servicios = ['p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9', 
                      'p10', 'p11', 'p12', 'p13', 'p14', 'p15', 'p16', 
                      'p17', 'p18', 'p19']

# Variables de infraestructura (p20-p34) - IMPORTANTES para presenciales
variables_infraestructura = ['p20', 'p21', 'p22', 'p23', 'p24', 'p25', 
                             'p26', 'p27', 'p28', 'p29', 'p30', 'p31', 
                             'p32', 'p33', 'p34']

# Variables de investigación/extensión (p35-p42) - MODERADAMENTE IMPORTANTES
variables_investigacion = ['p35', 'p36', 'p37', 'p38', 'p39', 'p40', 'p41', 'p42']

variables_menos_importantes = [
    'año',         # Todos son 2019 (sin variación)
    'periodo',     # Todos "SEGUNDO SEMESTRE" (sin variación)
    'centro'       # Solo 2 valores, menos específico que 'sede'
]