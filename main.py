import random
import pandas as pd
import numpy as np
import time
from sklearn.linear_model import LogisticRegression

# Para reproducibilidad
random.seed(42)
np.random.seed(42)


def generate_client():
    # Generar cliente aleatorio
    return {
        "cliente_id": random.randint(10000, 99999),
        "dias_sin_comprar": random.randint(0, 180),
        "reclamos_ultimo_mes": random.randint(0, 5),
        "carritos_abandonados": random.randint(0, 10),
        "tasa_devolucion_ultimos_6_meses": random.random(),
        "crea_reclamo_despacho": random.choice([True, False]),
        "evalua_atencion_2_estrellas": random.choice([True, False]),
    }


def symbolic_predict(client):
    # Modelo simbólico basado en reglas
    if client['tasa_devolucion_ultimos_6_meses'] > 0.5:
        return 1
    if client['dias_sin_comprar'] > 90:
        return 1
    if client['reclamos_ultimo_mes'] > 2:
        return 1
    return 0


def subsymbolic_predict(client):
    # Modelo subsimbólico simulado
    score = (0.03 * client['dias_sin_comprar'] +
             0.5 * client['reclamos_ultimo_mes'] +
             0.1 * client['carritos_abandonados'] +
             5 * client['tasa_devolucion_ultimos_6_meses'] +
             2 * int(client['crea_reclamo_despacho']) +
             1 * int(client['evalua_atencion_2_estrellas']))
    return 1 if score > 7 else 0


# Generación de datos
print("Generando 1,000,000 clientes...")
start = time.time()
clients = [generate_client() for _ in range(1_000_000)]
df = pd.DataFrame(clients)
print(f"Generación completada en {time.time()-start:.2f} segundos.\n")

# Predicción simbólica
print("Ejecutando modelo simbólico...")
start = time.time()
df['churn_symbolic'] = df.apply(symbolic_predict, axis=1)
time_symbolic = time.time() - start
print(f"Predicción simbólica completada en {time_symbolic:.2f} segundos.\n")

# Predicción subsimbólica
print("Ejecutando modelo subsimbólico...")
start = time.time()
df['churn_subsymbolic'] = df.apply(subsymbolic_predict, axis=1)
time_subsymbolic = time.time() - start
print(
    f"Predicción subsimbólica completada en {time_subsymbolic:.2f} segundos.\n")

# Modelo híbrido: entrenamos una regresión logística con los features + salida simbólica
print("Entrenando modelo híbrido (stacking con salida simbólica)...")
start = time.time()

# Features para ML
feature_cols = ['dias_sin_comprar', 'reclamos_ultimo_mes', 'carritos_abandonados',
                'tasa_devolucion_ultimos_6_meses', 'crea_reclamo_despacho', 'evalua_atencion_2_estrellas']
X = df[feature_cols].copy()
# Convertir booleanos a enteros
X['crea_reclamo_despacho'] = X['crea_reclamo_despacho'].astype(int)
X['evalua_atencion_2_estrellas'] = X['evalua_atencion_2_estrellas'].astype(int)

# Añadir predicción simbólica como feature adicional
X['simbolic_pred'] = df['churn_symbolic']

# Para entrenamiento simulado: usamos la predicción subsimbólica como "label" proxy
# (En la vida real se usaria etiqueta real; aquí es solo para ilustrar)
y = df['churn_subsymbolic']

# Entrenar modelo simple
model = LogisticRegression(max_iter=100)
model.fit(X.sample(n=100000, random_state=42), y.sample(
    n=100000, random_state=42))  # Para acelerar usamos 100k muestra

# Predecir híbrido para todo el dataset
df['churn_hybrid'] = model.predict(X)
time_hybrid = time.time() - start
print(f"Modelo híbrido entrenado y predicho en {time_hybrid:.2f} segundos.\n")

# Métricas y comparación


def summarize_results(df):
    total = len(df)
    symb_churn = df['churn_symbolic'].sum()
    sub_churn = df['churn_subsymbolic'].sum()
    hybrid_churn = df['churn_hybrid'].sum()
    both_symb_sub = ((df['churn_symbolic'] == 1) &
                     (df['churn_subsymbolic'] == 1)).sum()
    only_symb = ((df['churn_symbolic'] == 1) & (
        df['churn_subsymbolic'] == 0)).sum()
    only_sub = ((df['churn_symbolic'] == 0) & (
        df['churn_subsymbolic'] == 1)).sum()
    both_hybrid_symb = ((df['churn_hybrid'] == 1) &
                        (df['churn_symbolic'] == 1)).sum()
    both_hybrid_sub = ((df['churn_hybrid'] == 1) & (
        df['churn_subsymbolic'] == 1)).sum()

    print("=== Resumen de Predicción para 1,000,000 Clientes ===")
    print(f"Total Clientes Analizados: {total}")
    print(
        f"Predicción Fuga - Simbólico: {symb_churn} ({symb_churn/total:.2%})")
    print(
        f"Predicción Fuga - Subsimbólico: {sub_churn} ({sub_churn/total:.2%})")
    print(
        f"Predicción Fuga - Híbrido: {hybrid_churn} ({hybrid_churn/total:.2%})")
    print()
    print(
        f"Clientes marcados en fuga por ambos Simbólico y Subsimbólico: {both_symb_sub} ({both_symb_sub/total:.2%})")
    print(f"Clientes solo por Simbólico: {only_symb} ({only_symb/total:.2%})")
    print(f"Clientes solo por Subsimbólico: {only_sub} ({only_sub/total:.2%})")
    print()
    print(
        f"Clientes en fuga por ambos Híbrido y Simbólico: {both_hybrid_symb} ({both_hybrid_symb/total:.2%})")
    print(
        f"Clientes en fuga por ambos Híbrido y Subsimbólico: {both_hybrid_sub} ({both_hybrid_sub/total:.2%})")
    print()
    print(f"Tiempos de ejecución (segundos):")
    print(f" - Simbólico: {time_symbolic:.2f}s")
    print(f" - Subsimbólico: {time_subsymbolic:.2f}s")
    print(f" - Híbrido (entrenamiento + predicción): {time_hybrid:.2f}s")


summarize_results(df)
