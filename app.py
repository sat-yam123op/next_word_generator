import streamlit as st
import torch
import torch.nn as nn
import json
import re


# -------- Model --------
class NextWordModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim,
                            num_layers=num_layers,
                            batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


# -------- Load config --------
cfg = json.load(open("config.json"))
word2idx = json.load(open("word2idx.json"))
idx2word = {int(k): v for k, v in json.load(open("idx2word.json")).items()}


model = NextWordModel(
    cfg["vocab_size"],
    cfg["embed_dim"],
    cfg["hidden_dim"],
    cfg["num_layers"]
)

model.load_state_dict(torch.load("next_word_model.pt", map_location="cpu"))
model.eval()


# -------- Helper --------
def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text


def predict(text):
    words = clean(text).split()[-cfg["seq_len"]:]
    encoded = [word2idx.get(w, 0) for w in words]

    if len(encoded) < cfg["seq_len"]:
        encoded = [0]*(cfg["seq_len"]-len(encoded)) + encoded

    x = torch.tensor(encoded).unsqueeze(0)

    with torch.no_grad():
        out = model(x)
        idx = torch.argmax(out, dim=1).item()

    return idx2word[idx]


# -------- UI --------
st.title("🧠 Next Word Predictor")

txt = st.text_input("Enter text")

if st.button("Predict"):
    if txt.strip():
        st.success("Next word: " + predict(txt))
