import os
from collections import defaultdict, deque
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from sklearn.preprocessing import StandardScaler
from src.config import TARGET_COLUMNS, TRAIN_SEASONS, TEST_SEASON

class SequenceDataset(Dataset):
    """
    Creates sequences of past performances for Home and Away teams.
    """
    def __init__(self, df: pd.DataFrame, feature_cols: List[str], seq_length: int = 5, *, include=None):
        histories = defaultdict(lambda: deque(maxlen=seq_length))
        self.X_home, self.X_away, self.y = [], [], []

        def padded(team):
            prior = list(histories[team])
            padding = prior[0] if prior else np.zeros(len(feature_cols), dtype=np.float32)
            return np.asarray([padding] * (seq_length - len(prior)) + prior)

        for _, day in df.groupby("Date", sort=True):
            played = []
            for idx, row in day.iterrows():
                home, away = row["HomeTeam"], row["AwayTeam"]
                targets = row[TARGET_COLUMNS].to_numpy(dtype=np.float32)
                if (include is None or include.loc[idx]) and np.isfinite(targets).all():
                    self.X_home.append(padded(home))
                    self.X_away.append(padded(away))
                    self.y.append(targets)
                played.append((home, away, row[feature_cols].to_numpy(dtype=np.float32)))
            for home, away, values in played:
                histories[home].append(values)
                histories[away].append(values)

        self.X_home = np.asarray(self.X_home)
        self.X_away = np.asarray(self.X_away)
        self.y = np.asarray(self.y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X_home[idx]),
            torch.tensor(self.X_away[idx]),
            torch.tensor(self.y[idx])
        )

class DualLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 1, out_dim: int = 6):
        super().__init__()
        self.lstm_home = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.lstm_away = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, out_dim)
        
    def forward(self, x_home, x_away):
        _, (h_home, _) = self.lstm_home(x_home)
        _, (h_away, _) = self.lstm_away(x_away)
        
        # h_n shape: (num_layers, batch, hidden_dim). Take the last layer.
        h_home = h_home[-1]
        h_away = h_away[-1]
        
        merged = torch.cat((h_home, h_away), dim=1)
        out = self.relu(self.fc1(merged))
        out = self.fc2(out)
        
        # We predict counts (goals, corners, shots), so ReLU ensures non-negative
        return torch.relu(out)

def train_lstm_pipeline():
    from src.data_ingestion import load_all_data
    from src.match_history import build_match_features
    from sklearn.metrics import mean_absolute_error
    import sys
    
    print("Loading data...")
    df = load_all_data()
    enriched_df, _, feature_cols = build_match_features(df)
    
    print("Creating sequential datasets...")
    test_mask = enriched_df["Season"] == TEST_SEASON
    train_mask = enriched_df["Season"].isin(TRAIN_SEASONS) & (
        enriched_df["Date"] < enriched_df.loc[test_mask, "Date"].min()
    )
    
    # Scale features
    scaler = StandardScaler()
    scaler.fit(enriched_df.loc[train_mask, feature_cols])
    enriched_df[feature_cols] = scaler.transform(enriched_df[feature_cols])

    train_dataset = SequenceDataset(enriched_df, feature_cols, seq_length=5, include=train_mask)
    test_dataset = SequenceDataset(enriched_df, feature_cols, seq_length=5, include=test_mask)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    print("Training Dual LSTM...")
    model = DualLSTM(input_dim=len(feature_cols))
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x_h, x_a, y in train_loader:
            optimizer.zero_grad()
            preds = model(x_h, x_a)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f}")
        
    print("Evaluating LSTM...")
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x_h, x_a, y in test_loader:
            preds = model(x_h, x_a)
            all_preds.append(preds.numpy())
            all_targets.append(y.numpy())
            
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    mae = mean_absolute_error(all_targets, all_preds)
    print(f"\n======================================")
    print(f"LSTM Overall MAE: {mae:.4f}")
    print(f"======================================")
    
    # Compare with current best
    print("To check if it beats the NN, compare this score against the NeuralNet baseline MAE!")

if __name__ == "__main__":
    train_lstm_pipeline()
