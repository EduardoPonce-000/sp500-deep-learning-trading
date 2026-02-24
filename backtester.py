import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Importamos las piezas que ya construiste
from entrenamiento import entrenar_modelo
from generador_features import obtener_datos_base, calcular_features

def ejecutar_backtest(ticker="LMT"):
    # 1. Obtener predicciones del modelo ya entrenado
    # Silenciamos la salida estándar para no repetir los prints del entrenamiento
    print(f"Entrenando modelo para {ticker} y generando señales...")
    _, _, fechas_test, reales, probabilidades = entrenar_modelo(ticker=ticker, epochs=50)
    
    # 2. Reconstruir los retornos reales
    print("Calculando simulación financiera...")
    datos_crudos = obtener_datos_base(ticker)
    df = calcular_features(datos_crudos)
    
    # Alinear los precios exactos con las fechas que evaluó el modelo
    df_test = pd.DataFrame(index=fechas_test)
    df_test['Close'] = df['Close'].loc[fechas_test]
    
    # El retorno real se obtiene del cierre de hoy al cierre de mañana
    df_test['Retorno_Diario'] = df_test['Close'].pct_change().shift(-1).fillna(0)
    
    # 3. Lógica de Trading
    df_test['Probabilidad'] = probabilidades.numpy().flatten()
    df_test['Posicion'] = (df_test['Probabilidad'] > 0.5).astype(int) # 1 = Comprado, 0 = En Cash
    
    # Calcular cuándo se realizan operaciones para aplicar comisiones
    df_test['Cambio_Posicion'] = df_test['Posicion'].diff().fillna(0).abs()
    costo_comision = 0.0025 # Comisión del broker por transacción
    
    # 4. Cálculo de Retornos Netos
    df_test['Retorno_Estrategia'] = (df_test['Posicion'] * df_test['Retorno_Diario']) - (df_test['Cambio_Posicion'] * costo_comision)
    
    # Curvas de Capital (Comenzando con base 1.0)
    df_test['Capital_BnH'] = (1 + df_test['Retorno_Diario']).cumprod()
    df_test['Capital_Estrategia'] = (1 + df_test['Retorno_Estrategia']).cumprod()
    
    # 5. Cálculo de Drawdown y Gestión de Riesgo
    picos = df_test['Capital_Estrategia'].cummax()
    df_test['Drawdown'] = (df_test['Capital_Estrategia'] - picos) / picos
    
    limite_dd = -0.15
    # Encontrar la primera fecha donde se rompe el límite de riesgo
    filtro_riesgo = df_test[df_test['Drawdown'] <= limite_dd]
    kill_switch_idx = filtro_riesgo.index.min() if not filtro_riesgo.empty else pd.NaT
    
    if pd.notna(kill_switch_idx):
        print(f"\n[!] KILL SWITCH ACTIVADO: Drawdown superó el -15% el {kill_switch_idx.date()}.")
        # Aplanar la curva después del límite (el capital se protege en efectivo)
        df_test.loc[kill_switch_idx:, 'Capital_Estrategia'] = df_test.loc[kill_switch_idx, 'Capital_Estrategia']
    
    # 6. Métricas Finales
    retorno_final_est = (df_test['Capital_Estrategia'].iloc[-1] - 1) * 100
    retorno_final_bnh = (df_test['Capital_BnH'].iloc[-1] - 1) * 100
    max_dd_est = df_test['Drawdown'].min() * 100
    
    print("\n=== RESULTADOS DEL BACKTEST ===")
    print(f"Retorno Estrategia Quant : {retorno_final_est:.2f}%")
    print(f"Retorno Buy & Hold       : {retorno_final_bnh:.2f}%")
    print(f"Max Drawdown Estrategia  : {max_dd_est:.2f}%")
    
    # 7. Visualización
    plt.figure(figsize=(12, 6))
    plt.plot(df_test.index, df_test['Capital_BnH'], label='Buy & Hold (Referencia)', color='gray', alpha=0.6)
    plt.plot(df_test.index, df_test['Capital_Estrategia'], label='Transformer Quant (Neto de Comisiones)', color='blue', linewidth=2)
    
    if pd.notna(kill_switch_idx):
        plt.axvline(x=kill_switch_idx, color='red', linestyle='--', label='Cierre de Emergencia (-15%)')
        
    plt.title(f'Backtesting de Portafolio: {ticker} | Transformer vs B&H')
    plt.ylabel('Crecimiento del Capital (Base = 1.0)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    ejecutar_backtest(ticker="LMT")