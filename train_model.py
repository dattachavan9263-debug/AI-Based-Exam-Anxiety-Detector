"""
Step 2: Preprocess data and fine-tune a BERT model for anxiety classification.
Labels: 0=Low, 1=Moderate, 2=High
Run: python train_model.py
This will save model/ to disk. Takes ~10-30 minutes on CPU, ~3-5 min on GPU.
"""

import os
import re
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings("ignore")

# ── Config ──────────────────────────────────────────────────────────────
MODEL_NAME   = "bert-base-uncased"
MAX_LEN      = 128
BATCH_SIZE   = 16
EPOCHS       = 3
LR           = 2e-5
DATA_PATH    = "data/anxiety_dataset.csv"
SAVE_PATH    = "model/bert_anxiety_model"
LABEL_NAMES  = ["Low", "Moderate", "High"]
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🖥  Using device: {DEVICE}")

# ── 1. Preprocessing ─────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)
df["text"] = df["text"].apply(clean_text)
print(f"   {len(df)} rows loaded. Label distribution:\n{df['label'].value_counts().to_string()}\n")

X_train, X_val, y_train, y_val = train_test_split(
    df["text"].tolist(), df["label"].tolist(),
    test_size=0.2, random_state=42, stratify=df["label"]
)

# ── 2. Dataset ────────────────────────────────────────────────────────────
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

class AnxietyDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts  = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = tokenizer(
            self.texts[idx],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }

train_loader = DataLoader(AnxietyDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(AnxietyDataset(X_val,   y_val),   batch_size=BATCH_SIZE)

# ── 3. Model ──────────────────────────────────────────────────────────────
print("🤖 Loading BERT model...")
model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)
model.to(DEVICE)

optimizer  = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler  = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=total_steps//10, num_training_steps=total_steps)

# ── 4. Training loop ──────────────────────────────────────────────────────
print(f"\n🏋️  Training for {EPOCHS} epochs...\n{'─'*50}")
for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    total_loss, correct, total = 0, 0, 0
    for step, batch in enumerate(train_loader, 1):
        ids   = batch["input_ids"].to(DEVICE)
        mask  = batch["attention_mask"].to(DEVICE)
        lbls  = batch["labels"].to(DEVICE)

        optimizer.zero_grad()
        out  = model(ids, attention_mask=mask, labels=lbls)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = out.logits.argmax(dim=1)
        correct += (preds == lbls).sum().item()
        total   += lbls.size(0)

        if step % 20 == 0 or step == len(train_loader):
            print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | Loss: {total_loss/step:.4f} | Acc: {correct/total*100:.1f}%")

    # Validate
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for batch in val_loader:
            ids   = batch["input_ids"].to(DEVICE)
            mask  = batch["attention_mask"].to(DEVICE)
            lbls  = batch["labels"].to(DEVICE)
            out   = model(ids, attention_mask=mask)
            preds = out.logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(lbls.cpu().numpy())

    print(f"\n📊 Epoch {epoch} Validation Report:")
    print(classification_report(all_true, all_preds, target_names=LABEL_NAMES))

# ── 5. Save ───────────────────────────────────────────────────────────────
os.makedirs(SAVE_PATH, exist_ok=True)
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f"✅ Model saved to {SAVE_PATH}/")
print("🎉 Training complete! Now run: uvicorn backend.app:app --reload")
