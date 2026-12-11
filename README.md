# Disaster Tweet Classification and Priority-Aware Triage

Deep learning models that sort disaster-related tweets into **10 humanitarian categories** (e.g. *injured or dead people*, *requests or urgent needs*, *infrastructure damage*) and flag messages that likely need a fast response. Three architectures are compared on the [HumAID](https://crisisnlp.qcri.org/humaid_dataset.html) benchmark (76,484 English tweets from 19 disasters):

- **BiLSTM**, with random or pretrained **GloVe Twitter** embeddings
- **DistilBERT**, fully fine-tuned (`distilbert-base-uncased`)
- **BERTweet**, a Transformer pretrained on English tweets (`vinai/bertweet-base`), fully fine-tuned and with **LoRA**

The project also covers evaluation beyond a single score (bootstrap confidence intervals, ROC-AUC, 5-fold cross-validation), a priority-aware analysis of missed urgent messages, an error analysis and a **Gradio** demo.

## Results

Held-out test set (15,160 tweets). All model and hyperparameter choices were made on the validation set; the test set was used once.

| Model | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Trainable params |
|---|---|---|---|---|
| BiLSTM (random embeddings) | 0.745 | 0.722 (0.712–0.733) | 0.738 | 4.4 M |
| BiLSTM + GloVe Twitter (frozen) | 0.756 | 0.732 (0.722–0.743) | 0.752 | 0.34 M |
| DistilBERT | 0.772 | 0.751 (0.740–0.761) | 0.765 | 67 M |
| BERTweet + LoRA | 0.782 | 0.759 | 0.775 | 1.2 M |
| **BERTweet** | **0.785** | **0.764** (0.753–0.773) | **0.780** | 135 M |

Main findings:

- **Tweet-domain pretraining helps.** BERTweet beats DistilBERT by +0.012 macro-F1; the paired bootstrap difference is positive in 100% of 2,000 resamples. It is the best model on 7 of 10 classes.
- **Above the published benchmark.** The HumAID paper reports a weighted-F1 of 0.758–0.760 for BERT, DistilBERT, RoBERTa and XLM-R on the same combined dataset. BERTweet reaches 0.780 and DistilBERT 0.765. The setups are not identical (the paper used a de-duplicated version of the data, 10 epochs and the best of several seeds), so this is an indicative comparison.
- **LoRA is almost as good at a fraction of the cost.** It trains 0.88% of BERTweet's parameters and stores a 4.8 MB adapter instead of a 540 MB model (112× smaller). On the test set it is not significantly different from full fine-tuning (−0.005 macro-F1). Across 5 folds it is slightly but consistently lower (−0.004 ± 0.003).
- **The ranking is stable.** In 5-fold stratified cross-validation on train + validation, the order BiLSTM < DistilBERT < BERTweet + LoRA < BERTweet holds in every fold. The CV means are within about 0.005 of the test scores.

| Model (5-fold CV) | Macro-F1 | Accuracy |
|---|---|---|
| BiLSTM + GloVe | 0.727 ± 0.008 | 0.751 ± 0.005 |
| DistilBERT | 0.752 ± 0.006 | 0.772 ± 0.004 |
| BERTweet + LoRA | 0.758 ± 0.004 | 0.777 ± 0.002 |
| BERTweet | 0.762 ± 0.006 | 0.781 ± 0.003 |

<p align="center">
  <img src="figures/test_macro_f1_ci.png" width="48%" alt="Test macro-F1 with 95% bootstrap confidence intervals">
  <img src="figures/cv_macro_f1.png" width="48%" alt="Macro-F1 per fold in 5-fold cross-validation">
</p>

## Priority-aware triage

Every category is mapped to a fixed priority tier ([`configs/priority_map.json`](configs/priority_map.json)):

| Tier | Categories |
|---|---|
| **High** | injured or dead people, missing or found people, requests or urgent needs, displaced people and evacuations |
| **Medium** | infrastructure and utility damage, rescue / volunteering / donation effort, caution and advice |
| **Low** | sympathy and support, other relevant information, not humanitarian |

The mapping is a simple rule based on the category; it does not measure how urgent a real message is.

"High priority vs. other" on the test set (2,830 high-priority tweets):

| Model | Precision | Recall | Missed urgent tweets | False alarms | ROC-AUC |
|---|---|---|---|---|---|
| BiLSTM + GloVe | 0.810 | 0.894 | 301 | 594 | 0.976 |
| DistilBERT | 0.827 | 0.902 | 278 | 533 | 0.981 |
| BERTweet | 0.835 | 0.908 | 260 | 509 | 0.984 |
| BERTweet + LoRA | 0.822 | 0.919 | 230 | 562 | – |

- *Requests or urgent needs* is the hardest high-priority class. Most of its misses go to medium-priority classes, mainly donation and volunteering tweets: asking for help and organising help are often worded alike.
- Training with fully balanced class weights cuts missed urgent tweets by about 18%, but adds roughly three false alarms for every urgent tweet it recovers.
- About 10% of the test tweets get the **same wrong label from all four systems**. This points to ambiguous or multi-topic tweets rather than to model weakness.

## Demo

[`notebooks/07_demo.ipynb`](notebooks/07_demo.ipynb) runs a Gradio app. You type a message, pick a model (BiLSTM, DistilBERT or BERTweet) and get:

- the predicted category with its confidence and the five most likely categories,
- the priority tier,
- a **high-priority alert** when the summed probability of the four high-priority classes passes a threshold,
- a **"human review recommended"** flag for low-confidence predictions.

Both thresholds were chosen on the validation set ([`configs/demo_thresholds.json`](configs/demo_thresholds.json)). The app has a "compare all models" view as well. It is a research prototype, not a tool for real emergency response.

## Pipeline

```
HumAID (Hugging Face) ─► EDA ─► text cleaning (per model family) ─► label map + class weights
        │
        ├─► BiLSTM (random / GloVe Twitter) ─┐
        ├─► DistilBERT (full fine-tuning)    ├─► validation-based selection ─► one-time test evaluation
        └─► BERTweet (full / LoRA)           ┘        │
                                                      ├─► bootstrap CIs, ROC-AUC, 5-fold CV
                                                      ├─► priority analysis + error analysis
                                                      └─► Gradio demo
```

Key choices:

- **Cleaning depends on the model.** The BiLSTM gets GloVe-Twitter-style tokens (`<user>`, `<url>`, `<number>`, emojis turned into words). DistilBERT gets light cleaning plus emoji-to-text. BERTweet gets light cleaning only, since its own tokenizer normalises mentions, URLs and emojis. All rules are in [`src/text_cleaning.py`](src/text_cleaning.py).
- **Class imbalance** is handled with a weighted cross-entropy loss. The weights are square-root-balanced, computed from training counts only ([`configs/class_weights.json`](configs/class_weights.json)).
- **Model selection** uses validation macro-F1 with early stopping. Every model uses the same official splits, and `max_length` is 96 tokens for the Transformers and 64 for the BiLSTM.
- **Training and demo share the same code.** The modules in `src/` are imported by every notebook and by the demo.

## Repository structure

```
notebooks/   01_eda → 09_cross_validation, run in order (see below)
src/         shared code: text cleaning, BiLSTM model, Transformer training and inference
configs/     label map, class weights, priority map, demo thresholds
results/     metric tables (CSV) used for every number in this README
figures/     plots (confusion matrices, ROC curves, CV, efficiency, precision-recall)
```

| Notebook | Content |
|---|---|
| `01_eda` | Splits, class distribution, duplicates, text and token lengths, hashtags/mentions/URLs |
| `02_preprocessing` | Cleaning rules and tests, clean splits, label map, class weights |
| `03_bilstm` | Vocabulary, BiLSTM, hyperparameter search, GloVe Twitter embeddings (frozen vs. fine-tuned) |
| `04_distilbert` | Tokenisation, Trainer setup with class weights, learning-rate / epoch search |
| `05_bertweet` | The same setup and grid for BERTweet |
| `06_evaluation` | Test predictions, bootstrap CIs, per-class metrics, confusion matrices, efficiency, ROC-AUC, priority and error analysis |
| `07_demo` | Prediction function, thresholds, Gradio interface |
| `08_lora` | LoRA fine-tuning of BERTweet, compared with full fine-tuning |
| `09_cross_validation` | 5-fold stratified CV with fixed final configurations |

Comments in the notebooks mention step numbers from the original work plan (e.g. "Step 2.4"). The first digit is the project phase: phases 1–5 match notebooks 01–05, phases 6–7 are in notebooks 06–07, and steps 8.1 and 8.2 are notebooks 08 and 09.

## How to run

The notebooks are written for **Google Colab with a T4 GPU**. There is no local setup.

1. Open the notebooks in Colab, in order, and pick *Runtime → Change runtime type → T4 GPU*.
2. Each notebook mounts Google Drive and keeps everything it produces under `/content/drive/MyDrive/disaster_tweet_classification/`: clean data, models, results and figures. Change `PROJECT_DIR` at the top of each notebook to use another folder.
3. The data is downloaded from the Hugging Face Hub ([`QCRI/HumAID-all`](https://huggingface.co/datasets/QCRI/HumAID-all), pinned revision). The GloVe Twitter vectors come from the `stanfordnlp/glove` mirror. No access token is needed.
4. The shared modules in `src/` are written to Drive by `%%writefile` cells and imported from there.

Seeds are fixed to 42 and each notebook prints its package versions. The reported runs used Python 3.13, PyTorch 2.14, Transformers 5.23, Datasets 4.8 and PEFT 0.22 on a Tesla T4. Training times on a T4: BiLSTM ~2 min, DistilBERT ~6 min, BERTweet ~11 min per run.

The dataset, trained models and notebook outputs are **not** included in this repository.

## Limitations

- English tweets only, from 19 disasters between 2016 and 2019. Performance on new events, platforms or languages is not tested.
- Each tweet has exactly one label, but many tweets mix topics (e.g. a casualty report together with condolences). This sets a ceiling on any single-label model.
- The priority tiers are a fixed mapping from category to tier; they are not verified urgency judgements.

## Data and license

HumAID is released by QCRI for **non-commercial use** (CC BY-NC-SA 4.0). This repository contains no tweets. If you use the data, cite:

> Alam, F., Qazi, U., Imran, M., & Ofli, F. (2021). HumAID: Human-Annotated Disaster Incidents Data from Twitter with Deep Learning Benchmarks. *Proceedings of the International AAAI Conference on Web and Social Media (ICWSM)*, 15(1), 933–942.

Other work this project builds on: BERTweet (Nguyen et al., 2020), DistilBERT (Sanh et al., 2019), GloVe (Pennington et al., 2014) and LoRA (Hu et al., 2022).
