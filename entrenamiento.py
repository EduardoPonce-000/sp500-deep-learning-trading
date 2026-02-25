import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import copy

# Importamos las funciones y clases de nuestros archivos locales
from generador_features import obtener_datos_base, calcular_features, preparar_secuencias
from modelo_transformer import QuantTransformer

def entrenar_modelo(ticker="LMT", epochs=100, batch_size=32, lr=0.001):
    print(f"--- ENTRENAMIENTO ROBUSTO (ANTI-OVERFITTING) PARA {ticker} ---")
    
    # 1. Preparación de Datos
    print("1. Descargando y procesando características...")
    datos_crudos = obtener_datos_base(ticker)
    dataset_modelo = calcular_features(datos_crudos)
    
    W_SIZE = 60
    H_AHEAD = 1
    X, y, fechas, scaler = preparar_secuencias(dataset_modelo, window_size=W_SIZE, horizon=H_AHEAD)
    
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # 1. Reducción de complejidad y aumento de Dropout
    num_features = X_train.shape[2]
    modelo = QuantTransformer(num_features=num_features, d_model=32, nhead=4, num_layers=2, dropout=0.2)
    
    criterio = nn.BCEWithLogitsLoss()
    # 2. L2 Regularization (Weight Decay)
    optimizador = optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-4)
    
    historial_train_loss, historial_test_loss = [], []
    historial_train_acc, historial_test_acc = [], []
    
    # 3. Variables para Early Stopping
    mejor_test_loss = float('inf')
    mejor_modelo_pesos = None
    paciencia = 15 # Cuántas épocas esperar si no hay mejora
    contador_paciencia = 0
    
    print("Iniciando entrenamiento...")
    for epoch in range(epochs):
        modelo.train()
        loss_acumulada = 0.0
        correctos_train, total_train = 0, 0
        
        for batch_X, batch_y in train_loader:
            optimizador.zero_grad()
            predicciones_logits = modelo(batch_X)
            loss = criterio(predicciones_logits, batch_y)
            loss.backward()
            optimizador.step()
            
            loss_acumulada += loss.item()
            probs = torch.sigmoid(predicciones_logits)
            preds = (probs > 0.5).float()
            correctos_train += (preds == batch_y).sum().item()
            total_train += batch_y.size(0)
            
        train_loss = loss_acumulada / len(train_loader)
        train_acc = correctos_train / total_train
        
        modelo.eval()
        with torch.no_grad():
            test_logits = modelo(X_test_t)
            test_loss = criterio(test_logits, y_test_t).item()
            
            test_probs = torch.sigmoid(test_logits)
            test_preds = (test_probs > 0.5).float()
            test_acc = (test_preds == y_test_t).sum().item() / len(y_test_t)
            
        historial_train_loss.append(train_loss)
        historial_test_loss.append(test_loss)
        historial_train_acc.append(train_acc)
        historial_test_acc.append(test_acc)
        
        # --- LÓGICA DE EARLY STOPPING ---
        if test_loss < mejor_test_loss:
            mejor_test_loss = test_loss
            mejor_modelo_pesos = copy.deepcopy(modelo.state_dict())
            contador_paciencia = 0
            marca_mejora = "*"
        else:
            contador_paciencia += 1
            marca_mejora = ""
            
        if (epoch + 1) % 5 == 0 or epoch == 0 or marca_mejora == "*":
            print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} | Test Loss: {test_loss:.4f} {marca_mejora}")
            
        if contador_paciencia >= paciencia:
            print(f"\n[!] EARLY STOPPING: El modelo dejó de mejorar en Test Loss. Detenido en la época {epoch+1}.")
            break

    # Restaurar los mejores pesos encontrados
    print("\nRestaurando los mejores pesos del modelo...")
    modelo.load_state_dict(mejor_modelo_pesos) # type: ignore
    
    # Recalcular las probabilidades finales con el mejor modelo
    modelo.eval()
    with torch.no_grad():
        test_logits_final = modelo(X_test_t)
        test_probs_final = torch.sigmoid(test_logits_final)

    # --- GRAFICAR EL DIAGNÓSTICO ---
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(historial_train_loss, label='Train Loss', color='blue')
    plt.plot(historial_test_loss, label='Test Loss', color='red')
    plt.axvline(x=len(historial_train_loss) - contador_paciencia - 1, color='green', linestyle=':', label='Mejor Modelo')
    plt.title('Función de Pérdida (Corregida)')
    plt.xlabel('Épocas')
    plt.ylabel('BCE Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(historial_train_acc, label='Train Acc', color='blue', linestyle='--')
    plt.plot(historial_test_acc, label='Test Acc', color='red', linestyle='--')
    plt.axvline(x=len(historial_train_acc) - contador_paciencia - 1, color='green', linestyle=':', label='Mejor Modelo')
    plt.title('Precisión (Corregida)')
    plt.xlabel('Épocas')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

    return modelo, scaler, fechas[-len(y_test):], y_test_t, test_probs_final

if __name__ == "__main__":
    modelo_entrenado, escalador, fechas_test, reales, probabilidades = entrenar_modelo(ticker="LMT", epochs=100) # type: ignore