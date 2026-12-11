"""Fine-tuning utilities shared by DistilBERT (Phase 4) and BERTweet (Phase 5).

Both Transformers are trained with exactly the same procedure so that the
comparison is fair: class-weighted cross-entropy, AdamW with linear warm-up
and decay, mixed precision on GPU, evaluation on the validation set after
every epoch, and selection of the epoch with the best validation macro-F1.

Disk use: checkpoints are saved without optimizer state (`save_only_model`)
and deleted after training; only the best model is kept in `<run_dir>/best/`.
"""

import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score  # metrics only
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
    }


class WeightedTrainer(Trainer):
    """Trainer with class-weighted cross-entropy (weights in label-id order)."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = None if self.class_weights is None else self.class_weights.to(logits.device)
        loss = nn.functional.cross_entropy(logits.float(), labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


DEFAULT_TRAIN = {
    "lr": 2e-5,
    "epochs": 3,
    "batch_size": 32,
    "eval_batch_size": 128,
    "weight_decay": 0.01,
    "warmup_fraction": 0.1,
    "class_weighting": "sqrt_balanced",   # "sqrt_balanced" | "balanced" | "none"
    "early_stopping_patience": 2,
    "max_steps": -1,                      # > 0 only for smoke tests
}


def train_run(run_name, model_name, train_ds, val_ds, tokenizer, label2id, id2label,
              class_weights_cfg, model_dir, train_config=None, seed=42, peft_config=None):
    """Fine-tune one configuration; keep the epoch with the best validation macro-F1.

    Returns (trainer, summary). The best model and tokenizer are saved to
    <model_dir>/<run_name>/best/ together with config.json and history.json.

    peft_config: optional `peft` config (e.g. LoraConfig). If given, the pretrained
    weights are frozen and only the PEFT parameters (plus the classification head)
    are trained; `best/` then contains the adapter, not a full model.
    """
    cfg = dict(DEFAULT_TRAIN, **(train_config or {}))
    run_dir = os.path.join(model_dir, run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(run_dir, exist_ok=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label2id), label2id=label2id,
        id2label={int(k): v for k, v in id2label.items()})
    if peft_config is not None:
        from peft import get_peft_model        # imported only when PEFT is used
        model = get_peft_model(model, peft_config)

    steps_per_epoch = math.ceil(len(train_ds) / cfg["batch_size"])
    total_steps = cfg["max_steps"] if cfg["max_steps"] > 0 else steps_per_epoch * cfg["epochs"]
    use_cuda = torch.cuda.is_available()

    args = TrainingArguments(
        output_dir=ckpt_dir,
        learning_rate=cfg["lr"],
        num_train_epochs=cfg["epochs"],
        max_steps=cfg["max_steps"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["eval_batch_size"],
        weight_decay=cfg["weight_decay"],
        warmup_steps=int(cfg["warmup_fraction"] * total_steps),
        lr_scheduler_type="linear",
        eval_strategy="epoch" if cfg["max_steps"] <= 0 else "steps",
        save_strategy="epoch" if cfg["max_steps"] <= 0 else "steps",
        eval_steps=None if cfg["max_steps"] <= 0 else cfg["max_steps"],
        save_steps=None if cfg["max_steps"] <= 0 else cfg["max_steps"],
        save_only_model=True,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=100,
        fp16=use_cuda,
        seed=seed,
        data_seed=seed,
        report_to="none",
        disable_tqdm=False,
    )

    weights = None if cfg["class_weighting"] == "none" else class_weights_cfg[cfg["class_weighting"]]
    callbacks = [EarlyStoppingCallback(early_stopping_patience=cfg["early_stopping_patience"])] \
        if cfg["max_steps"] <= 0 else []
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
        class_weights=weights,
    )

    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    # Snapshot the training log *before* the final evaluation below, which would
    # otherwise be appended as an extra (duplicate) entry for the last epoch.
    history = [dict(h) for h in trainer.state.log_history if "eval_macro_f1" in h or "loss" in h]
    best_eval = max((h for h in history if "eval_macro_f1" in h), key=lambda h: h["eval_macro_f1"])

    best_dir = os.path.join(run_dir, "best")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    val_metrics = trainer.evaluate()   # best model (load_best_model_at_end)
    summary = {
        "run_name": run_name,
        "model_name": model_name,
        "train_config": cfg,
        "best_epoch": best_eval.get("epoch"),
        "epochs_run": trainer.state.epoch,
        "best_val_macro_f1": best_eval["eval_macro_f1"],
        "val_accuracy": val_metrics["eval_accuracy"],
        "val_macro_f1": val_metrics["eval_macro_f1"],
        "val_weighted_f1": val_metrics["eval_weighted_f1"],
        "train_seconds": train_seconds,
        "total_parameters": sum(p.numel() for p in trainer.model.parameters()),
        "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        "seed": seed,
        "peft_config": None if peft_config is None else json.loads(json.dumps(
            peft_config.to_dict(), default=lambda o: sorted(o) if isinstance(o, (set, tuple)) else str(o))),
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    shutil.rmtree(ckpt_dir, ignore_errors=True)   # keep only best/ to save Drive space
    return trainer, summary
