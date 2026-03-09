"""
FastAPI Backend — /predict endpoint
Loads the trained BERT model and serves predictions.
Run: uvicorn backend.app:app --reload --port 8000
"""

import re
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import BertTokenizer, BertForSequenceClassification

# ── Config ────────────────────────────────────────────────────────────────
MODEL_PATH  = "model/bert_anxiety_model"
MAX_LEN     = 128
LABEL_NAMES = {0: "Low", 1: "Moderate", 2: "High"}
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TIPS = {
    "Low": [
        "✅ You seem calm! Keep up your good study habits.",
        "💡 Maintain a regular sleep schedule before exams.",
        "🧘 Light stretching before the exam can help you stay focused.",
    ],
    "Moderate": [
        "🌬️ Try box breathing: inhale 4s → hold 4s → exhale 4s → hold 4s.",
        "📅 Break your revision into small 25-minute focused sessions (Pomodoro).",
        "🎵 Calm instrumental music during study can reduce stress.",
        "💧 Stay hydrated and take short walks between study sessions.",
    ],
    "High": [
        "🆘 Consider speaking with a counselor or trusted adult about your stress.",
        "🛑 Step away from books for 30 minutes — your brain needs rest.",
        "📞 Talk to a friend or family member about what you are feeling.",
        "🧘 Try a 5-minute guided meditation (search 'exam anxiety meditation' on YouTube).",
        "⚠️ Prioritize sleep — an exhausted brain retains less and performs worse.",
    ],
}

# ── App setup ─────────────────────────────────────────────────────────────
app = FastAPI(title="Exam Anxiety Detection API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Load model at startup ──────────────────────────────────────────────────
print(f"Loading model from {MODEL_PATH} on {DEVICE}…")
try:
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model     = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()
    print("✅ Model loaded successfully.")
    MODEL_READY = True
except Exception as e:
    print(f"⚠️  Model not found: {e}")
    print("   Run python train_model.py first, then restart the server.")
    MODEL_READY = False

# ── Preprocessing ──────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# ── Schemas ────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict
    tips: list

# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Exam Anxiety Detection API is running 🎓", "model_ready": MODEL_READY}

@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_READY, "device": str(DEVICE)}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not MODEL_READY:
        return PredictResponse(
            label="Error",
            confidence=0.0,
            probabilities={"Low": 0, "Moderate": 0, "High": 0},
            tips=["⚠️ Model not loaded. Please run python train_model.py first."],
        )

    cleaned = clean_text(req.text)
    enc = tokenizer(
        cleaned,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        logits = model(input_ids, attention_mask=attention_mask).logits
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    pred_idx    = int(probs.argmax())
    label       = LABEL_NAMES[pred_idx]
    confidence  = float(probs[pred_idx])
    prob_dict   = {LABEL_NAMES[i]: round(float(probs[i]), 4) for i in range(3)}
    tips        = TIPS[label]

    return PredictResponse(
        label=label,
        confidence=confidence,
        probabilities=prob_dict,
        tips=tips,
    )
