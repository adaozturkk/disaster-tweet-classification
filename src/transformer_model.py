"""Loading and prediction for the fine-tuned Transformers (DistilBERT, BERTweet).

Single source of truth used by the evaluation notebook (Phase 6) and the demo
(Phase 7). Raw tweets go in; the model-specific cleaning from text_cleaning.py
is applied inside, exactly as for the training data.

A final model folder (e.g. Drive models/distilbert/final/) contains the
Hugging Face files written by `save_pretrained` (config.json, model weights,
tokenizer files) plus:
  project_config.json  model name, cleaner, max_length, tokenizer kwargs,
                       training summary, validation scores
  label_map.json       label2id / id2label

If project_config.json sets "tokenizer_subdir" (BERTweet), the tokenizer is
loaded from that subfolder, which holds an exact copy of the original
pretrained tokenizer files. Reason: a BERTweet tokenizer re-saved with
`save_pretrained` loads back with different token ids (found in Step 5.4),
while the original files reproduce the ids used in training.
"""

import json
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import text_cleaning


class TransformerPredictor:
    """Classifies raw tweets with a saved fine-tuned Transformer."""

    def __init__(self, model_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with open(os.path.join(model_dir, "project_config.json")) as f:
            self.config = json.load(f)
        with open(os.path.join(model_dir, "label_map.json")) as f:
            label_map = json.load(f)
        self.id2label = {int(k): v for k, v in label_map["id2label"].items()}
        self.cleaner = text_cleaning.CLEANERS[self.config["cleaner"]]
        self.max_length = self.config["max_length"]

        tokenizer_dir = os.path.join(model_dir, self.config.get("tokenizer_subdir", ""))
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, **self.config.get("tokenizer_kwargs", {}))
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, raw_texts, batch_size=128):
        """Class probabilities (N x num_classes) for raw tweets."""
        probs = []
        for start in range(0, len(raw_texts), batch_size):
            batch = [self.cleaner(t) for t in raw_texts[start:start + batch_size]]
            enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            logits = self.model(**enc).logits
            probs.append(logits.float().softmax(dim=-1).cpu())
        return torch.cat(probs).numpy()

    def predict(self, raw_texts):
        """List of (label, confidence) for raw tweets."""
        p = self.predict_proba(raw_texts)
        return [(self.id2label[int(i)], float(p[n, i])) for n, i in enumerate(p.argmax(axis=1))]
