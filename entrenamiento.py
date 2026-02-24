import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

# Importamos las funciones y clases de nuestros archivos locales
from generador_features import obtener_datos_base, calcular_features, preparar_secuencias
from modelo_transformer import QuantTransformer

def entrenar_modelo(ticker="LMT", epochs=50, batch_size=32, lr=0.001):
    print(f"--- INICIANDO PIPELINE DE ENTRENAMIENTO PARA {ticker} ---")
    
    # 1. Preparación de Datos
    print("1. Descargando y procesando características...")
    datos_crudos = obtener_datos_base(ticker)
    dataset_modelo = calcular_features(datos_crudos)
    
    W_SIZE = 60
    H_AHEAD = 5
    X, y, fechas, scaler = preparar_secuencias(dataset_modelo, window_size=W_SIZE, horizon=H_AHEAD)
    
    # 2. División Temporal (80% Train, 20% Test)
    split_idx = int(len(X) * 0.8)
    
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]
    
    print(f"2. División de datos -> Train: {len(X_train)} muestras | Test: {len(X_test)} muestras")
    
    # 3. Conversión a Tensores de PyTorch
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1) # Forma [batch, 1]
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    # DataLoaders para procesar en lotes (batches)
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # 4. Inicialización del Modelo, Función de Pérdida y Optimizador
    print("3. Inicializando QuantTransformer...")
    num_features = X_train.shape[2]
    modelo = QuantTransformer(num_features=num_features, d_model=64, nhead=4, num_layers=2)
    
    criterio = nn.BCEWithLogitsLoss()
    optimizador = optim.Adam(modelo.parameters(), lr=lr)
    
    # 5. Bucle de Entrenamiento
    print("\n4. Iniciando entrenamiento (Epochs)...")
    for epoch in range(epochs):
        modelo.train()
        loss_acumulada = 0.0
        correctos = 0
        total = 0
        
        for batch_X, batch_y in train_loader:
            # Forward pass (Predicción)
            predicciones_logits = modelo(batch_X)
            loss = criterio(predicciones_logits, batch_y)
            
            # Backward pass (Ajuste de pesos)
            optimizador.zero_grad()
            loss.backward()
            optimizador.step()
            
            loss_acumulada += loss.item()
            
            # Calcular precisión (Accuracy)
            probabilidades = torch.sigmoid(predicciones_logits)
            predicciones_binarias = (probabilidades > 0.5).float()
            correctos += (predicciones_binarias == batch_y).sum().item()
            total += batch_y.size(0)
            
        train_accuracy = correctos / total
        
        # Evaluar en el set de Test cada 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            modelo.eval()
            with torch.no_grad():
                test_logits = modelo(X_test_t)
                test_loss = criterio(test_logits, y_test_t).item()
                
                test_probs = torch.sigmoid(test_logits)
                test_preds = (test_probs > 0.5).float()
                test_acc = (test_preds == y_test_t).sum().item() / len(y_test_t)
                
            print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {loss_acumulada/len(train_loader):.4f} - Train Acc: {train_accuracy*100:.2f}% | Test Loss: {test_loss:.4f} - Test Acc: {test_acc*100:.2f}%")

    print("\n--- ENTRENAMIENTO COMPLETADO ---")
    return modelo, scaler, fechas[-len(y_test):], y_test_t, test_probs

if __name__ == "__main__":
    modelo_entrenado, escalador, fechas_test, reales, probabilidades = entrenar_modelo(ticker="LMT", epochs=50)