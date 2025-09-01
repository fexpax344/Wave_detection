# train.py

import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from typing import List

# Importa la classe corretta dal file vicino
from detector import HandVectorExtractor

# === CONFIGURAZIONE E COSTANTI ===
DATA_ROOT = 'data'
MAX_FRAMES = 60
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- IMPORTANTE: Calcolo dinamico della dimensione del vettore ---
# Questi parametri devono corrispondere a come usi HandVectorExtractor
TIP_INDICES = [4, 12, 20]  # Pollice, medio, mignolo
MAX_NUM_HANDS = 2
LANDMARK_DIM = MAX_NUM_HANDS * len(TIP_INDICES) * 2


# === DATASET CON LAZY INITIALIZATION (OTTIMIZZATO) ===
class GestureLandmarkDataset(Dataset):
    """
    Dataset che carica sequenze di landmark, creando l'estrattore
    in modo efficiente ("lazy") una sola volta per ogni worker.
    """
    def __init__(self, dataframe: pd.DataFrame, label_map: dict):
        self.df = dataframe
        self.label_map = label_map
        # NON inizializzare l'estrattore qui. Lo faremo dopo.
        self.extractor = None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> (torch.Tensor, torch.Tensor):
        # --- OTTIMIZZAZIONE ---
        # Se questo è il primo item richiesto da questo processo worker,
        # crea l'istanza di HandVectorExtractor.
        # Altrimenti, riutilizza quella già creata.
        if self.extractor is None:
            self.extractor = HandVectorExtractor(max_num_hands=MAX_NUM_HANDS, tip_indices=TIP_INDICES)

        video_info = self.df.iloc[idx]
        video_folder = video_info['frames_folder']
        label_idx = self.label_map[video_info['label']]

        try:
            frame_files = sorted(os.listdir(video_folder))
        except FileNotFoundError:
            print(f"ERRORE: La cartella {video_folder} non è stata trovata.")
            return torch.zeros((MAX_FRAMES, LANDMARK_DIM)), torch.LongTensor([0]).squeeze()

        sequence_landmarks = []
        for frame_name in frame_files:
            frame_path = os.path.join(video_folder, frame_name)
            frame_image = cv2.imread(frame_path)
            if frame_image is None: continue

            # Estrae il vettore con la dimensione corretta (es. 12)
            landmarks_vector = self.extractor.run(frame_image)
            sequence_landmarks.append(landmarks_vector)

        sequence_array = np.array(sequence_landmarks, dtype=np.float32)
        
        # Applica padding o troncamento alla sequenza
        padded_sequence = np.zeros((MAX_FRAMES, LANDMARK_DIM), dtype=np.float32)
        seq_len = min(sequence_array.shape[0], MAX_FRAMES)
        if seq_len > 0:
            padded_sequence[:seq_len] = sequence_array[:seq_len]

        return torch.from_numpy(padded_sequence), torch.LongTensor([label_idx]).squeeze()


# === MODELLO RNN ===
class GestureRNNModel(nn.Module):
    # L'input_dim ora è corretto
    def __init__(self, input_dim=LANDMARK_DIM, rnn_hidden_dim=128, num_classes=10, rnn_layers=2):
        super(GestureRNNModel, self).__init__()
        self.rnn = nn.LSTM(
            input_size=input_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=rnn_layers,
            batch_first=True,
            dropout=0.5 if rnn_layers > 1 else 0
        )
        self.classifier = nn.Sequential(
            nn.Linear(rnn_hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        rnn_out, _ = self.rnn(x)
        last_hidden = rnn_out[:, -1, :]
        return self.classifier(last_hidden)


# === FUNZIONI AUSILIARIE (invariate) ===
def create_metadata_from_folders(root_dir: str) -> pd.DataFrame:
    print(f"Scansione della directory '{root_dir}'...")
    data = []
    if not os.path.isdir(root_dir): return pd.DataFrame()
    for class_name in sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]):
        class_path = os.path.join(root_dir, class_name)
        for video_name in sorted([d for d in os.listdir(class_path) if os.path.isdir(os.path.join(class_path, d))]):
            video_path = os.path.join(class_path, video_name)
            data.append({'frames_folder': video_path, 'label': class_name})
    return pd.DataFrame(data)

def train(model, dataloader, optimizer, criterion, epochs=10):
    model.train()
    print(f"\nInizio addestramento su {DEVICE} con vettori di dimensione {LANDMARK_DIM}...")
    for epoch in range(epochs):
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        for x, y in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = torch.max(out.data, 1)
            total_samples += y.size(0)
            correct_predictions += (predicted == y).sum().item()
        avg_loss = total_loss / len(dataloader)
        accuracy = 100 * correct_predictions / total_samples
        print(f"-> Fine Epoch {epoch+1}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")


# === ESECUZIONE PRINCIPALE ===
if __name__ == "__main__":
    df = create_metadata_from_folders(DATA_ROOT)
    if df.empty:
        print(f"\nERRORE: Nessun dato trovato in '{DATA_ROOT}'. Controlla la struttura delle cartelle.")
    else:
        unique_labels = sorted(df['label'].unique())
        label_map = {label: idx for idx, label in enumerate(unique_labels)}
        num_classes = len(label_map)

        print(f"Trovate {len(df)} sequenze video e {num_classes} classi: {list(label_map.keys())}")

        dataset = GestureLandmarkDataset(df, label_map)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)

        model = GestureRNNModel(num_classes=num_classes).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        train(model, dataloader, optimizer, criterion, epochs=25)

        print("\nAddestramento completato.")