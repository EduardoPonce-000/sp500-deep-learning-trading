import os
import tempfile
import shutil
import certifi
import urllib3
import warnings
import pandas as pd
import numpy as np
import requests
import io
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

# Silenciar advertencias de seguridad y obsolescencia
warnings.filterwarnings('ignore')
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configuración de certificados para evitar error 77 en Windows
ruta_temp_cert = os.path.join(tempfile.gettempdir(), "cacert.pem")
shutil.copyfile(certifi.where(), ruta_temp_cert)

os.environ["CURL_CA_BUNDLE"] = ruta_temp_cert
os.environ["REQUESTS_CA_BUNDLE"] = ruta_temp_cert

import yfinance as yf

def obtener_datos_base(ticker, start_date="2020-01-01"):
    df = yf.download(ticker, start=start_date, threads=False, progress=False)
    
    if df is None or df.empty:
        raise ValueError(f"No se pudieron descargar datos para {ticker}")
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    return df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()


def calcular_features(df):
    dataset = df.copy()
    
    dataset['Retorno_Log'] = np.log(dataset['Close'] / dataset['Close'].shift(1))
    
    dataset['EMA_9'] = dataset['Close'].ewm(span=9, adjust=False).mean()
    dataset['EMA_21'] = dataset['Close'].ewm(span=21, adjust=False).mean()
    dataset['EMA_50'] = dataset['Close'].ewm(span=50, adjust=False).mean()
    
    ciclo, tendencia = sm.tsa.filters.hpfilter(dataset['Close'].dropna(), lamb=100000)
    dataset['Tendencia_HP'] = tendencia
    dataset['Ciclo_HP'] = ciclo
    
    dataset['Dia_Semana'] = dataset.index.dayofweek
    dataset['Mes'] = dataset.index.month
    
    dataset['Dia_Sin'] = np.sin(2 * np.pi * dataset['Dia_Semana'] / 4.0)
    dataset['Dia_Cos'] = np.cos(2 * np.pi * dataset['Dia_Semana'] / 4.0)
    dataset['Mes_Sin'] = np.sin(2 * np.pi * dataset['Mes'] / 12.0)
    dataset['Mes_Cos'] = np.cos(2 * np.pi * dataset['Mes'] / 12.0)
    
    dataset = dataset.dropna()
    
    columnas_features = [
        'Close', 'Retorno_Log', 'EMA_9', 'EMA_21', 'EMA_50', 
        'Tendencia_HP', 'Ciclo_HP', 'Dia_Sin', 'Dia_Cos', 'Mes_Sin', 'Mes_Cos'
    ]
    
    return dataset[columnas_features]


def preparar_secuencias(dataset, window_size=60, horizon=1):
    df = dataset.copy()
    
    # Target: 1 si sube el precio a 'horizon' días, 0 si baja
    df['Retorno_Futuro'] = df['Close'].shift(-horizon) / df['Close'] - 1
    df['Target'] = (df['Retorno_Futuro'] > 0).astype(int)
    
    df = df.dropna()
    
    # Excluimos 'Close' crudo porque la red neuronal necesita series estacionarias
    features = [
        'Retorno_Log', 'EMA_9', 'EMA_21', 'EMA_50', 
        'Tendencia_HP', 'Ciclo_HP', 'Dia_Sin', 'Dia_Cos', 'Mes_Sin', 'Mes_Cos'
    ]
    
    X_raw = df[features].values
    y_raw = df['Target'].values
    fechas = df.index
    
    # Escalamiento indispensable para Deep Learning
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    X, y, indices = [], [], []
    
    for i in range(len(X_scaled) - window_size):
        secuencia = X_scaled[i : i + window_size]
        objetivo = y_raw[i + window_size]
        fecha_objetivo = fechas[i + window_size]
        
        X.append(secuencia)
        y.append(objetivo)
        indices.append(fecha_objetivo)
        
    return np.array(X), np.array(y), np.array(indices), scaler


# --- FLUJO DE EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    ticker_objetivo = "LMT"
    print(f"Iniciando pipeline de datos para {ticker_objetivo}...\n")
    
    try:
        # 1. Extracción
        datos_crudos = obtener_datos_base(ticker_objetivo)
        
        # 2. Ingeniería de Características
        dataset_modelo = calcular_features(datos_crudos)
        
        # 3. Transformación a Tensores
        W_SIZE = 60    # 60 días de mirada hacia el pasado
        H_AHEAD = 5    # Predicción a 1 semana (5 días hábiles)
        
        X_sec, y_tgt, fechas_sec, escalador = preparar_secuencias(
            dataset_modelo, 
            window_size=W_SIZE, 
            horizon=H_AHEAD
        )
        
        print("--- RESULTADOS DEL PIPELINE ---")
        print(f"Forma del Tensor X (Muestras, Ventana, Variables): {X_sec.shape}")
        print(f"Forma del Tensor Y (Muestras): {y_tgt.shape}")
        
        if len(y_tgt) > 0:
            distribucion = np.bincount(y_tgt)
            print(f"Distribución del Target -> Bajas (0): {distribucion[0]}, Alzas (1): {distribucion[1]}")
            
    except Exception as e:
        print(f"\n[ERROR] Se detuvo el proceso: {e}")