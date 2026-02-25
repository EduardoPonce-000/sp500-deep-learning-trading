# 📈 S&P 500 Quant Trading: Deep Learning & Risk Management

Este repositorio contiene el desarrollo en curso de un sistema de *swing trading* cuantitativo aplicado a acciones del S&P 500. El núcleo del proyecto es un modelo predictivo basado en una arquitectura **Transformer**, diseñado para maximizar el retorno esperado manteniendo un control de riesgo asimétrico.

## 🎯 Objetivo del Proyecto
Desarrollar un fondo de inversión personal automatizado que seleccione los mejores activos, prediga la direccionalidad del precio a corto/mediano plazo y ejecute operaciones controlando el *Max Drawdown* estricto de la cartera.

## 🧠 Arquitectura del Sistema (Fase Actual)

Actualmente, el *pipeline* consta de 4 módulos principales:

1. **Screener Cuantitativo (`screener_sp500.py`)**: 
   - Extrae el universo del S&P 500.
   - Filtra activos por bursatilidad y liquidez.
   - Selecciona el Top 30 mediante un *score* de Momentum ajustado por volatilidad.

2. **Ingeniería de Características (`generador_features.py`)**: 
   - Cálculo de variables endógenas (EMAs, retornos logarítmicos).
   - Descomposición de series de tiempo aislando el ciclo de la tendencia mediante el **Filtro Hodrick-Prescott**.
   - Codificación trigonométrica (seno/coseno) de variables temporales cíclicas.

3. **Modelo Deep Learning (`modelo_transformer.py` & `entrenamiento.py`)**: 
   - Red neuronal basada en **Transformers** implementada en PyTorch.
   - Uso de *Positional Encoding* para modelar la secuencia histórica del precio.
   - Bucle de entrenamiento con función de pérdida *Binary Cross Entropy (BCE)* para clasificación direccional.

4. **Backtester Vectorizado (`backtester.py`)**: 
   - Simulación de la curva de capital (*Equity Curve*) vs mercado (*Buy & Hold*).
   - Inclusión estricta de costos de fricción y comisiones (0.25% por transacción).
   - *Kill-switch* automático configurado para un límite de *Drawdown* del -15%.

## 🛠️ Stack Tecnológico
* **Lenguaje:** Python
* **Deep Learning:** PyTorch
* **Data Science:** Pandas, NumPy, Scikit-Learn
* **Análisis Cuantitativo:** Statsmodels (Filtro HP)
* **Datos:** yfinance

## 🚀 Próximos Pasos (Roadmap)
- [ ] Migración del entrenamiento a Google Colab (GPU).
- [ ] Optimización de hiperparámetros (Batch Size, D-Model, Dropout, Epochs) utilizando **Optuna**.
- [ ] Implementación del modelo de Paridad de Riesgo (*Risk Parity*) para la asignación de capital.
- [ ] Pruebas fuera de la muestra (*Out-of-Sample*) extendidas.

---
*Nota: Este proyecto es estrictamente para fines de investigación cuantitativa y no constituye asesoría financiera.*