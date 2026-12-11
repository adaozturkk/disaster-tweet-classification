"""BiLSTM classifier: model definition, loading and prediction.

Single source of truth for the BiLSTM used in evaluation (Phase 6) and the
demo (Phase 7). The architecture is identical to the one trained in
notebooks/03_bilstm.ipynb, so saved state_dicts load directly.

A saved model folder (e.g. Drive models/bilstm/final/) contains:
  model.pt        state_dict
  config.json     model config, max_len, special indices, training summary
  vocab.json      itos list (index -> token)
  label_map.json  label2id / id2label
"""

import json
import os

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

import text_cleaning


class BiLSTMClassifier(nn.Module):
    """Embedding -> BiLSTM -> Dropout -> Linear."""

    def __init__(self, vocab_size, num_classes, pad_idx, embed_dim=200, hidden_dim=128,
                 num_layers=1, dropout=0.3, embedding_weights=None, freeze_embeddings=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if embedding_weights is not None:
            self.embedding.weight.data.copy_(torch.as_tensor(embedding_weights, dtype=torch.float))
            self.embedding.weight.data[pad_idx].zero_()
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, ids, lengths):
        emb = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.fc(self.dropout(h))


class BiLSTMPredictor:
    """Loads a saved BiLSTM folder and classifies raw tweets."""

    def __init__(self, model_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with open(os.path.join(model_dir, "config.json")) as f:
            self.config = json.load(f)
        with open(os.path.join(model_dir, "vocab.json")) as f:
            self.itos = json.load(f)["itos"]
        with open(os.path.join(model_dir, "label_map.json")) as f:
            label_map = json.load(f)
        self.id2label = {int(k): v for k, v in label_map["id2label"].items()}
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_idx = self.config["pad_idx"]
        self.unk_idx = self.config["unk_idx"]
        self.max_len = self.config["max_len"]

        self.model = BiLSTMClassifier(len(self.itos), len(self.id2label), self.pad_idx,
                                      **self.config["model_config"])
        state = torch.load(os.path.join(model_dir, "model.pt"), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def encode(self, cleaned_text):
        ids = [self.stoi.get(tok, self.unk_idx) for tok in cleaned_text.split()][: self.max_len]
        return ids or [self.unk_idx]

    @torch.no_grad()
    def predict_proba(self, raw_texts, batch_size=256):
        """Class probabilities (N x num_classes) for raw tweets."""
        probs = []
        for start in range(0, len(raw_texts), batch_size):
            batch = [self.encode(text_cleaning.clean_for_bilstm(t)) for t in raw_texts[start:start + batch_size]]
            lengths = torch.tensor([len(x) for x in batch])
            ids = torch.full((len(batch), int(lengths.max())), self.pad_idx, dtype=torch.long)
            for i, x in enumerate(batch):
                ids[i, : len(x)] = torch.tensor(x)
            logits = self.model(ids.to(self.device), lengths)
            probs.append(logits.softmax(dim=1).cpu())
        return torch.cat(probs).numpy()

    def predict(self, raw_texts):
        """List of (label, confidence) for raw tweets."""
        p = self.predict_proba(raw_texts)
        return [(self.id2label[int(i)], float(p[n, i])) for n, i in enumerate(p.argmax(axis=1))]
