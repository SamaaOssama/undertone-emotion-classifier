"""Model loading, preprocessing and inference for the emotion classifier app.

Preprocessing here mirrors the training notebook exactly — if you change
the cleaning or tokenization in the notebook, change it here too.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]

# Which fine-grained GoEmotions labels were merged into each class (official Ekman mapping)
EKMAN_MAPPING = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism",
            "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
}

# ----------------------------------------------------------------- preprocessing (same as notebook)
CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "shan't": "shall not", "ain't": "is not",
    "n't": " not", "'re": " are", "'m": " am", "'ll": " will", "'ve": " have", "'d": " would",
}
URL_RE = re.compile(r"https?://\S+|www\.\S+")
REDDIT_RE = re.compile(r"/?\b[ru]/\w+")
TOKEN_RE = re.compile(r"'s\b|[a-z]+|[!?]")


def clean_text(t: str) -> str:
    t = t.replace("’", "'").replace("‘", "'")
    t = t.replace("[NAME]", " name ").replace("[RELIGION]", " religion ")
    t = t.lower()
    t = URL_RE.sub(" ", t)
    t = REDDIT_RE.sub(" ", t)
    for k, v in CONTRACTIONS.items():
        t = t.replace(k, v)
    return re.sub(r"(.)\1{2,}", r"\1\1", t)


def tokenize(t: str) -> list[str]:
    return TOKEN_RE.findall(clean_text(t))


def hf_clean(t: str) -> str:
    return t.replace("[NAME]", "name").replace("[RELIGION]", "religion")


# ----------------------------------------------------------------- RNN architecture (same as notebook)
class AdditiveAttention(nn.Module):
    def __init__(self, dim, attn_dim=None):
        super().__init__()
        attn_dim = attn_dim or dim
        self.W = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, H, mask):
        scores = self.v(torch.tanh(self.W(H))).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        alpha = torch.softmax(scores.float(), dim=-1).to(H.dtype)
        return torch.bmm(alpha.unsqueeze(1), H).squeeze(1), alpha


class RNNClassifier(nn.Module):
    def __init__(self, emb_matrix, rnn_type="lstm", hidden=128, num_layers=1,
                 bidirectional=False, attention=False, dropout=0.3, num_classes=6, freeze_emb=False):
        super().__init__()
        self.rnn_type, self.bidirectional, self.use_attention = rnn_type, bidirectional, attention
        self.embedding = nn.Embedding.from_pretrained(torch.as_tensor(emb_matrix), freeze=freeze_emb, padding_idx=0)
        self.emb_dropout = nn.Dropout(dropout)
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(emb_matrix.shape[1], hidden, num_layers=num_layers, batch_first=True,
                           bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        out_dim = hidden * (2 if bidirectional else 1)
        self.attention = AdditiveAttention(out_dim) if attention else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, out_dim // 2),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(out_dim // 2, num_classes))

    def forward(self, x, lengths):
        mask = x != 0
        emb = self.emb_dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        if self.use_attention:
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
            context, alpha = self.attention(out, mask)
        else:
            h = h[0] if self.rnn_type == "lstm" else h
            context = torch.cat([h[-2], h[-1]], dim=-1) if self.bidirectional else h[-1]
            alpha = None
        return self.head(context), alpha


# ----------------------------------------------------------------- results
@dataclass
class Prediction:
    probs: dict            # emotion -> probability
    tokens: list           # tokens shown in the explanation
    weights: list          # one score per token
    explanation: str       # "attention" or "occlusion"

    @property
    def top(self):
        return max(self.probs, key=self.probs.get)


# ----------------------------------------------------------------- model registry
RNN_FILES = {
    "BiLSTM + Attention": "bilstmplusattention.pt",
    "GRU": "gru.pt",
    "LSTM": "lstm.pt",
}
RESULT_KEYS = {"DistilBERT": "DistilBERT", "BiLSTM + Attention": "BiLSTM+Attention", "GRU": "GRU", "LSTM": "LSTM"}


class EmotionEngine:
    """Loads whatever models exist in the artifacts folder and serves predictions."""

    def __init__(self, artifacts_dir: str = "artifacts", distilbert_path: str | None = None):
        self.dir = artifacts_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with open(os.path.join(artifacts_dir, "config.json")) as f:
            self.config = json.load(f)
        with open(os.path.join(artifacts_dir, "vocab.json")) as f:
            itos = json.load(f)
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.max_len = int(self.config["max_len"])
        self.hf_max_len = int(self.config.get("hf_max_len", 64))
        self.results = self.config.get("results", {})

        self.models: dict[str, object] = {}
        bert_path = distilbert_path or os.path.join(artifacts_dir, "distilbert")
        is_hub_id = distilbert_path is not None and not os.path.exists(distilbert_path)  # e.g. "user/repo"
        if os.path.isdir(bert_path) or is_hub_id:
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                self.hf_tok = AutoTokenizer.from_pretrained(bert_path)
                m = AutoModelForSequenceClassification.from_pretrained(bert_path).to(self.device).eval()
                self.models["DistilBERT"] = m
            except Exception as e:  # missing transformers / bad path -> app still runs with RNNs
                print(f"[engine] DistilBERT not loaded: {e}")
        for name, fname in RNN_FILES.items():
            path = os.path.join(artifacts_dir, fname)
            if os.path.exists(path):
                self.models[name] = self._load_rnn(path)
        if not self.models:
            raise RuntimeError(f"No models found in '{artifacts_dir}'. See README -> 'Add the trained models'.")
        print(f"[engine] loaded: {', '.join(self.models)} on {self.device}")

    # -------------------------------------------------------------- loading
    def _load_rnn(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        emb_shape = ckpt["state_dict"]["embedding.weight"].shape
        model = RNNClassifier(np.zeros(emb_shape, dtype=np.float32), hidden=ckpt["hidden"],
                              dropout=ckpt["dropout"], **ckpt["kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        return model.to(self.device).eval()

    @property
    def names(self):
        return list(self.models)

    def is_rnn(self, name):
        return name in RNN_FILES

    # -------------------------------------------------------------- encoding
    def _encode(self, texts):
        ids, lengths, toks_list = [], [], []
        for t in texts:
            toks = tokenize(t)[: self.max_len] or ["<unk>"]
            row = [self.stoi.get(w, 1) for w in toks]
            lengths.append(len(row))
            ids.append(row + [0] * (self.max_len - len(row)))
            toks_list.append(toks)
        return (torch.tensor(ids, device=self.device), torch.tensor(lengths, device=self.device), toks_list)

    # -------------------------------------------------------------- batch probabilities
    @torch.no_grad()
    def predict_proba(self, texts: list[str], name: str, batch_size: int = 64) -> np.ndarray:
        model, out = self.models[name], []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i: i + batch_size]
            if self.is_rnn(name):
                X, L, _ = self._encode(chunk)
                logits, _ = model(X, L)
            else:
                enc = self.hf_tok([hf_clean(t) for t in chunk], return_tensors="pt", padding=True,
                                  truncation=True, max_length=self.hf_max_len).to(self.device)
                logits = model(**enc).logits
            out.append(torch.softmax(logits.float(), -1).cpu().numpy())
        return np.concatenate(out)

    # -------------------------------------------------------------- single text + explanation
    @lru_cache(maxsize=512)
    def explain(self, text: str, name: str) -> Prediction:
        if name == "BiLSTM + Attention":
            return self._explain_attention(text, name)
        return self._explain_occlusion(text, name)

    @torch.no_grad()
    def _explain_attention(self, text, name):
        X, L, toks = self._encode([text])
        logits, alpha = self.models[name](X, L)
        probs = torch.softmax(logits.float(), -1)[0].cpu().numpy()
        w = alpha[0, : L[0]].float().cpu().numpy()
        w = w / (w.max() + 1e-9)
        return Prediction(dict(zip(EMOTIONS, map(float, probs))), toks[0], [float(x) for x in w], "attention")

    def _explain_occlusion(self, text, name):
        """Leave-one-word-out: how much does the top emotion drop when each word is removed?"""
        words = text.split()[:60]
        base = self.predict_proba([text], name)[0]
        top = int(base.argmax())
        if len(words) <= 1:
            return Prediction(dict(zip(EMOTIONS, map(float, base))), words, [1.0] * len(words), "occlusion")
        variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        drops = base[top] - self.predict_proba(variants, name)[:, top]   # >0 : word supports the prediction
        scale = np.abs(drops).max() + 1e-9
        return Prediction(dict(zip(EMOTIONS, map(float, base))), words,
                          [float(d / scale) for d in drops], "occlusion")
