import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Inyecta información sobre la posición relativa de los días en la secuencia.
    Usa funciones de seno y coseno de diferentes frecuencias.
    """
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Se registra como un buffer para que PyTorch sepa que no es un parámetro a entrenar
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        x = x + self.pe[:x.size(1), :] # type: ignore
        return x

class QuantTransformer(nn.Module):
    """
    Arquitectura Transformer diseñada para series de tiempo financieras.
    """
    def __init__(self, num_features=10, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super(QuantTransformer, self).__init__()
        
        self.d_model = d_model
        
        # 1. Proyección Lineal: Transforma las 10 variables iniciales al espacio d_model
        self.input_linear = nn.Linear(num_features, d_model)
        
        # 2. Codificación Posicional
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. Capas del Transformer Encoder (Multi-Head Attention)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4, 
            dropout=dropout, 
            batch_first=True # Fundamental: [batch_size, seq_len, features]
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # 4. Capa de Salida Lineal (Produce un único valor logit para la predicción)
        self.output_linear = nn.Linear(d_model, 1)

    def forward(self, src):
        # src shape: [batch_size, window_size, num_features]
        
        # Proyectar y añadir posición
        x = self.input_linear(src)
        x = self.pos_encoder(x)
        
        # Pasar por el Transformer
        x = self.transformer_encoder(x)
        
        # Extraer el contexto de la secuencia completa (usamos el último "día" procesado)
        # x shape en este punto: [batch_size, window_size, d_model]
        x_last = x[:, -1, :] 
        
        # Generar predicción final
        output = self.output_linear(x_last)
        
        return output

# --- PRUEBA DE LA ARQUITECTURA ---
if __name__ == "__main__":
    # Simulamos un "batch" de datos proveniente de nuestro script anterior
    # 32 muestras, ventana de 60 días, 10 variables (como las que generaste)
    batch_size = 32
    seq_len = 60
    num_features = 10
    
    tensores_simulados = torch.randn(batch_size, seq_len, num_features)
    
    # Instanciamos el modelo
    modelo = QuantTransformer(num_features=num_features, d_model=64, nhead=4, num_layers=2)
    
    # Pasamos los datos por la red
    salida = modelo(tensores_simulados)
    
    print("--- PRUEBA DEL TRANSFORMER ---")
    print(f"Forma de entrada: {tensores_simulados.shape}")
    print(f"Forma de salida: {salida.shape}")
    print("Si la salida es [32, 1], la arquitectura compila y los tensores fluyen correctamente.")