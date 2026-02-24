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

# 1. Silenciar advertencias de seguridad y obsolescencia
warnings.filterwarnings('ignore')
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# 2. SOLUCIÓN AL ERROR 77 (Rutas con acentos/espacios)
# Copiamos el certificado a la carpeta temporal limpia de Windows
ruta_temp_cert = os.path.join(tempfile.gettempdir(), "cacert.pem")
shutil.copyfile(certifi.where(), ruta_temp_cert)

# Apuntamos las variables de entorno a esta nueva ruta segura
os.environ["CURL_CA_BUNDLE"] = ruta_temp_cert
os.environ["REQUESTS_CA_BUNDLE"] = ruta_temp_cert

# IMPORTANTE: Importar yfinance DESPUÉS de configurar el entorno
import yfinance as yf


def obtener_universo_sp500():
    """Descarga los componentes del S&P 500 desde Wikipedia."""
    print("Obteniendo tickers del S&P 500...")
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    # Desactivar verificación estricta en la solicitud inicial
    respuesta = requests.get(url, headers=headers, verify=False)
    html_io = io.StringIO(respuesta.text)
    
    tablas = pd.read_html(html_io, attrs={'id': 'constituents'})
    tabla = tablas[0]
    
    tickers = tabla['Symbol'].tolist()
    # Compatibilidad con yfinance (ej. BRK.B -> BRK-B)
    tickers = [t.replace('.', '-') for t in tickers]
    
    return tickers


def calcular_metricas_universo(tickers, periodo="6mo"):
    """Descarga historial y calcula momentum/volatilidad."""
    print(f"Descargando datos de {len(tickers)} acciones...")
    
    df = yf.download(tickers, period=periodo, group_by='ticker', threads=True)
    
    if df is None or df.empty:
        print("Error: DataFrame vacío. Falló la extracción.")
        return pd.DataFrame()
    
    resultados = []
    
    for ticker in tickers:
        try:
            datos_ticker = df[ticker].dropna()
            if len(datos_ticker) < 60:
                continue
                
            cierre_actual = float(datos_ticker['Close'].iloc[-1])
            volumen_promedio = float(datos_ticker['Volume'].tail(20).mean())
            
            volumen_usd_diario = cierre_actual * volumen_promedio
            cierre_60d_atras = float(datos_ticker['Close'].iloc[-60])
            momentum_60d = (cierre_actual / cierre_60d_atras) - 1
            
            retornos_diarios = np.log(datos_ticker['Close'] / datos_ticker['Close'].shift(1)).dropna()
            volatilidad_anualizada = float(retornos_diarios.std() * np.sqrt(252))
            
            score_riesgo_retorno = momentum_60d / volatilidad_anualizada if volatilidad_anualizada > 0 else 0
            
            resultados.append({
                'Ticker': ticker,
                'Precio_Actual': round(cierre_actual, 2),
                'Volumen_USD_Millones': round(volumen_usd_diario / 1_000_000, 2),
                'Momentum_60d_%': round(momentum_60d * 100, 2),
                'Volatilidad_Anual_%': round(volatilidad_anualizada * 100, 2),
                'Score_Ajustado': round(score_riesgo_retorno, 4)
            })
            
        except Exception:
            pass
            
    return pd.DataFrame(resultados)


def filtrar_y_rankear(df_resultados, top_n=30, min_volumen_usd_m=100):
    """Filtra por liquidez y tendencia."""
    if df_resultados.empty:
        return pd.DataFrame()
        
    print("\nAplicando filtros...")
    df_filtrado = df_resultados[df_resultados['Volumen_USD_Millones'] >= min_volumen_usd_m]
    df_filtrado = df_filtrado[df_filtrado['Momentum_60d_%'] > 0]
    
    return df_filtrado.sort_values(by='Score_Ajustado', ascending=False).head(top_n)


if __name__ == "__main__":
    tickers_sp500 = obtener_universo_sp500()
    metricas_df = calcular_metricas_universo(tickers_sp500)
    
    if not metricas_df.empty:
        top_30_acciones = filtrar_y_rankear(metricas_df, top_n=30)
        print("\n=== TOP 30 ACCIONES PARA SWING TRADING ===")
        print(top_30_acciones.reset_index(drop=True).to_string())
    else:
        print("\nProceso abortado.")