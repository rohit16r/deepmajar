import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LOCAL_PATH = "ml_training/saved_models/text_model"
HF_REPO = "rohitkumar16/depresense-text"

# Agar local folder me model weights hain to wahi use hoga (aapke Mac par),
# warna Hugging Face se download hoga (Render par).
if os.path.exists(os.path.join(LOCAL_PATH, "model.safetensors")):
    MODEL_PATH = LOCAL_PATH
else:
    MODEL_PATH = HF_REPO

_tokenizer = None
_model = None

def load_model():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        _model.eval()
    return _tokenizer, _model

def predict_text(text):
    tokenizer, model = load_model()
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True,
        padding="max_length", max_length=256
    )
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        score = float(probs[0][1].item())  # probability of class 1 (depression)
    return score