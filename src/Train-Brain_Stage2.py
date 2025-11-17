import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------
# BRAIN Model
# ---------------------------------------------------------------

class BRAIN(nn.Module):
    def __init__(self, input_size=1536, hidden_size=2048, z_size=4, output_size=4):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size * z_size, 8192)
        self.dropout = nn.Dropout(0.4)
        self.fc3 = nn.Linear(8192, output_size)

    def forward(self, embedding, z):
        x = F.relu(self.fc1(embedding))                   # [B, hidden]
        x = torch.bmm(x.unsqueeze(2), z.unsqueeze(1))     # [B, hidden, 4]
        x = x.view(x.size(0), -1)                         # flatten
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)

# ---------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------

class BrainDataset(Dataset):
    def __init__(self, csv_path, label_encoder=None):
        df = pd.read_csv(csv_path)

        df["EMBEDDING"] = df["EMBEDDING"].apply(json.loads)
        df["Z_BAR"] = df["Z_BAR"].apply(json.loads)

        if label_encoder is None:
            le = LabelEncoder()
            df["LABEL_IDX"] = le.fit_transform(df["LABEL"])
            self.le = le
        else:
            df["LABEL_IDX"] = label_encoder.transform(df["LABEL"])
            self.le = label_encoder

        self.df = df

    def __len__(self): 
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        emb = torch.tensor(row["EMBEDDING"], dtype=torch.float32)
        z   = torch.tensor(row["Z_BAR"], dtype=torch.float32)
        lbl = torch.tensor(int(row["LABEL_IDX"]), dtype=torch.long)
        return emb, z, lbl

# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------

def train_loop(model, train_loader, val_loader, device, epochs=8, lr=3e-4):
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.NLLLoss()
    model.to(device)

    for ep in range(epochs):
        model.train()
        t_loss = 0
        for emb, z, lbl in train_loader:
            emb, z, lbl = emb.to(device), z.to(device), lbl.to(device)

            optim.zero_grad()
            out = model(emb, z)
            loss = criterion(out, lbl)
            loss.backward()
            optim.step()
            t_loss += loss.item()

        # Validation
        model.eval()
        v_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for emb, z, lbl in val_loader:
                emb, z, lbl = emb.to(device), z.to(device), lbl.to(device)
                out = model(emb, z)
                loss = criterion(out, lbl)
                v_loss += loss.item()
                pred = out.argmax(1)
                correct += (pred == lbl).sum().item()
                total += lbl.size(0)

        print(f"Epoch {ep+1}/{epochs}: TrainLoss={t_loss/len(train_loader):.4f} "
              f"ValLoss={v_loss/len(val_loader):.4f} "
              f"ValAcc={correct/total:.4f}")

    return model

# ---------------------------------------------------------------
# Save + Load
# ---------------------------------------------------------------

def save_model(model, path):
    torch.save(model.state_dict(), path)
    print("[OK] Saved model →", path)

def load_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    print("[OK] Loaded model →", path)
    return model

# ---------------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------------

if __name__ == "__main__":

    input_csv = "stage1_train.csv"   # combined file from Notebook A
    df = pd.read_csv(input_csv)

    if "LABEL" not in df.columns:
        raise ValueError("LABEL column missing in stage1_train.csv")

    le = LabelEncoder()
    df["LABEL_IDX"] = le.fit_transform(df["LABEL"])

    # Split
    tr, val = train_test_split(
        df, test_size=0.12, stratify=df["LABEL_IDX"], random_state=42
    )

    tr.to_csv("stage1_train_split_train.csv", index=False)
    val.to_csv("stage1_train_split_val.csv", index=False)

    train_ds = BrainDataset("stage1_train_split_train.csv", label_encoder=le)
    val_ds   = BrainDataset("stage1_train_split_val.csv", label_encoder=le)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BRAIN(input_size=1536, hidden_size=2048, z_size=4, output_size=len(le.classes_))
    model = train_loop(model, train_loader, val_loader, device, epochs=8, lr=3e-4)

    save_model(model, "BRAIN_final.pth")

    # -----------------------------------------------------------
    # Quick Inference Example
    # -----------------------------------------------------------
    model = load_model(
        BRAIN(input_size=1536, hidden_size=2048, z_size=4, output_size=len(le.classes_)),
        "BRAIN_final.pth", device
    )

    sample = val.sample(min(200, len(val)), random_state=0)
    out_rows = []

    for _, r in sample.iterrows():
        emb = torch.tensor(json.loads(r["EMBEDDING"]), dtype=torch.float32).unsqueeze(0).to(device)
        z   = torch.tensor(json.loads(r["Z_BAR"]), dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(emb, z).argmax().item()
            pred_label = le.inverse_transform([pred])[0]

        out_rows.append({
            "image_link": r["image_link"],
            "group_id": r["group_id"],
            "pred_label": pred_label,
            "raw_text": r.get("RAW_TEXT", "")
        })

    pd.DataFrame(out_rows).to_csv("brain_sample_preds.csv", index=False)
    print("Saved → brain_sample_preds.csv")
