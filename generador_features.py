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
from sklearn.preprocessing import StandardScaler

# Silenciar advertencias de seguridad y obsolescencia
warnings.filterwarnings('ignore')
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configuración de certificados (Parche Windows)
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
    
    # EMAs Clásicas
    dataset['EMA_9'] = dataset['Close'].ewm(span=9, adjust=False).mean()
    dataset['EMA_21'] = dataset['Close'].ewm(span=21, adjust=False).mean()
    dataset['EMA_50'] = dataset['Close'].ewm(span=50, adjust=False).mean()
    
    # [CORRECCIÓN] Reemplazo del Filtro HP por MACD (Filtro Causal)
    dataset['MACD'] = dataset['Close'].ewm(span=12, adjust=False).mean() - dataset['Close'].ewm(span=26, adjust=False).mean()
    dataset['MACD_Signal'] = dataset['MACD'].ewm(span=9, adjust=False).mean()
    dataset['Ciclo_Causal'] = dataset['MACD'] - dataset['MACD_Signal'] # Histograma MACD
    
    # Variables Temporales
    dataset['Dia_Semana'] = dataset.index.dayofweek
    dataset['Mes'] = dataset.index.month
    dataset['Dia_Sin'] = np.sin(2 * np.pi * dataset['Dia_Semana'] / 4.0)
    dataset['Dia_Cos'] = np.cos(2 * np.pi * dataset['Dia_Semana'] / 4.0)
    dataset['Mes_Sin'] = np.sin(2 * np.pi * dataset['Mes'] / 12.0)
    dataset['Mes_Cos'] = np.cos(2 * np.pi * dataset['Mes'] / 12.0)
    
    dataset = dataset.dropna()
    
    columnas_features = [
        'Close', 'Retorno_Log', 'EMA_9', 'EMA_21', 'EMA_50', 
        'MACD', 'Ciclo_Causal', 'Dia_Sin', 'Dia_Cos', 'Mes_Sin', 'Mes_Cos'
    ]
    return dataset[columnas_features]

def preparar_secuencias(dataset, window_size=60, horizon=1):
    df = dataset.copy()
    
    # [CORRECCIÓN] Alineación del horizonte para backtesting diario
    df['Retorno_Futuro'] = df['Close'].shift(-horizon) / df['Close'] - 1
    df['Target'] = (df['Retorno_Futuro'] > 0).astype(int)
    df = df.dropna()
    
    features = [
        'Retorno_Log', 'EMA_9', 'EMA_21', 'EMA_50', 
        'MACD', 'Ciclo_Causal', 'Dia_Sin', 'Dia_Cos', 'Mes_Sin', 'Mes_Cos'
    ]
    
    # [CORRECCIÓN] Data Leakage en el Escalador
    split_idx = int(len(df) * 0.8)
    scaler = StandardScaler()
    
    # El scaler "aprende" ÚNICAMENTE del pasado (Train set)
    scaler.fit(df[features].iloc[:split_idx])
    
    # Transforma toda la serie usando las reglas del pasado
    X_scaled = scaler.transform(df[features])
    y_raw = df['Target'].values
    fechas = df.index
    
    X, y, indices = [], [], []
    
    for i in range(len(X_scaled) - window_size):
        secuencia = X_scaled[i : i + window_size]
        objetivo = y_raw[i + window_size]
        fecha_objetivo = fechas[i + window_size]
        
        X.append(secuencia)
        y.append(objetivo)
        indices.append(fecha_objetivo)
        
    return np.array(X), np.array(y), np.array(indices), scaler