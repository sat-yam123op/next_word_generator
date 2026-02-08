# 🧠 Next Word Generator — Wikipedia Language Model (LSTM + Streamlit)

A deep learning based **Next Word Prediction System** trained on the Simple English Wikipedia corpus using **PyTorch** and deployed with **Streamlit**.
The model learns word sequences and predicts the most probable next word given a text prompt.

This project demonstrates a complete NLP pipeline — from raw corpus → training → model saving → interactive web deployment.

---

## 🚀 Features

* 📚 Trained on Wikipedia text corpus
* 🔤 Word-level tokenization and vocabulary building
* 🧮 Sequence modeling using LSTM
* ⚡ GPU training support
* 💾 Model + vocabulary export
* 🌐 Streamlit interactive web app
* 🧪 Real-time next word prediction
* 📦 Fully reproducible pipeline

---

## 🏗️ Project Pipeline

```
Wikipedia Text
   ↓
Cleaning & Normalization
   ↓
Tokenization
   ↓
Vocabulary Creation (Top-K words)
   ↓
Word → Index Encoding
   ↓
Sliding Window Sequence Creation
   ↓
LSTM Language Model Training
   ↓
Model + Config + Vocab Saved
   ↓
Streamlit Deployment
```

---

## 🧠 Model Architecture

```
Input Sequence (N words)
        ↓
Embedding Layer
        ↓
LSTM (multi-layer)
        ↓
Last Hidden State
        ↓
Linear Layer
        ↓
Vocabulary Scores
        ↓
Predicted Next Word
```

**Config (example):**

* Sequence length: 5
* Embedding dim: 128
* Hidden dim: 256
* LSTM layers: 2
* Optimizer: Adam
* Loss: CrossEntropy

---

## 📂 Repository Structure

```
next_word_generator/
│
├── app.py                 # Streamlit app
├── next_word_model.pt     # Trained model weights
├── word2idx.json          # Word → index mapping
├── idx2word.json          # Index → word mapping
├── config.json            # Model config
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

Create virtual environment:

```bash
python -m venv venv
```

Activate:

**Windows**

```bash
venv\Scripts\Activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Streamlit App

```bash
streamlit run app.py
```

Browser will open automatically.

---

## 🧪 Example Prompts

Try inputs like:

```
machine learning is
the earth is a
wikipedia is a
artificial intelligence is
python is a
the capital of india is
```

---

## 📊 Dataset

* Source: Simple English Wikipedia plain text dump
* Corpus merged and cleaned
* Word-level modeling used
* Rare words trimmed using top-K vocabulary strategy

---

## 💡 Key Learning Outcomes

* Language modeling fundamentals
* Sequence dataset construction
* Sliding window training generation
* LSTM for NLP tasks
* Efficient large-corpus preprocessing
* Model serialization for deployment
* Streamlit ML app deployment

---


## 👨‍💻 Author

**Satyam Gupta**
B.E. Computer Engineering


---
