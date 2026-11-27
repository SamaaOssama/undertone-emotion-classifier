# Undertone: Emotion Classification with Attention

Paste any text and Undertone tells you which of six emotions it carries (**anger, disgust, fear, joy, sadness, surprise**), how confident each model is, and which words drove the prediction.

The project compares four models trained on Google's [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) dataset: LSTM, GRU and BiLSTM + Attention, all three initialized with GloVe, against a fine-tuned DistilBERT.

![Undertone: the Analyze tab predicting fear with 73% confidence](assets/demo.png)

## What the app does

| Tab                | What you get                                                                                                                       |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| **Analyze**        | The dominant emotion, a confidence bar chart across all 6 classes, a mixed or low-confidence warning, and a word-level explanation |
| **Compare models** | The same text through all four models, as a heatmap plus an agreement summary                                                      |
| **Emotional arc**  | A paragraph classified sentence by sentence, drawn as a stacked area chart of how the mood shifts                                  |
| **Batch CSV**      | Upload up to 5,000 rows, get a labeled CSV back with per-emotion probabilities and a distribution chart                            |
| **Model report**   | Test-set accuracy, macro F1, parameter counts and training time, read from the saved results                                       |

### Screenshots

| Attention explanation (BiLSTM + Attention)                                                    | Compare models                                                            |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| ![Attention weights highlight the question mark in a surprise sentence](assets/attention.png) | ![Heatmap of all four models on a sarcastic sentence](assets/compare.png) |

| Emotional arc                                                    | Batch CSV                                                           |
| ---------------------------------------------------------------- | ------------------------------------------------------------------- |
| ![Sentence-by-sentence emotion of a short story](assets/arc.png) | ![Six sample comments labeled with their emotion](assets/batch.png) |

| Model report                                                             |
| ------------------------------------------------------------------------ |
| ![Test-set accuracy and macro F1 for all four models](assets/report.png) |

**How explanations work**

- **BiLSTM + Attention:** shows the learned attention weight for every token.
- **DistilBERT, GRU, LSTM:** use _occlusion_. The app removes one word at a time and measures how much the top emotion's score drops. Words that push against the prediction are shown in grey.

## Results (GoEmotions test set, 3,539 comments)

| Model                   | Accuracy  | Macro F1  | Parameters |
| ----------------------- | --------- | --------- | ---------- |
| DistilBERT (fine-tuned) | **0.804** | **0.702** | 66M        |
| GRU                     | 0.762     | 0.682     | 3.1M       |
| BiLSTM + Attention      | 0.765     | 0.678     | 3.4M       |
| LSTM                    | 0.756     | 0.668     | 3.1M       |

Macro F1 is the headline metric because the classes are very imbalanced: joy is ~56% of the data and disgust under 2%. The three RNNs plateau around 0.68 macro F1. DistilBERT's contextual embeddings beat that ceiling, which static GloVe vectors can't.

## Data pipeline

1. GoEmotions `simplified` split: 58k Reddit comments, 27 emotions + neutral, multi-label.
2. Labels mapped to 6 classes with the official Ekman mapping. Neutral-only comments and comments whose labels map to two or more classes were removed, leaving 27.9k train, 3.5k validation and 3.5k test examples.
3. Text cleaning tuned to GloVe's vocabulary: contractions expanded, `[NAME]` placeholders normalized, `it's` split into `it 's`. Duplicates and train/test leakage removed.
4. RNNs: 300-d GloVe embeddings, frozen for 3 epochs and then fine-tuned at a 10× lower learning rate. Training used sqrt-balanced class weights and early stopping on validation macro F1.
5. DistilBERT: Hugging Face `Trainer` with weighted loss, fp16, and the best checkpoint picked by validation macro F1.

The full training code is in [`notebooks/emotion_classification_attention.ipynb`](notebooks/emotion_classification_attention.ipynb).

## Run it locally

```bash
git clone https://github.com/SamaaOssama/undertone-emotion-classifier.git
cd undertone-emotion-classifier
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                          # opens http://127.0.0.1:7860
```

### Add the trained models

Download `emotion_artifacts.zip` from the notebook's Kaggle output and unzip it so the folder looks like this:

```
artifacts/
├── config.json              # max length, label names, test results
├── vocab.json               # RNN vocabulary
├── lstm.pt
├── gru.pt
├── bilstmplusattention.pt
└── distilbert/              # 268 MB, optional (see below)
```

The app loads whatever models it finds. If `distilbert/` is missing, it runs with the three RNNs only.

### DistilBERT and GitHub's 100 MB limit

The DistilBERT weights are too big for a normal Git commit. Host them on the Hugging Face Hub instead:

```bash
pip install huggingface_hub
huggingface-cli login
python scripts/upload_distilbert.py --repo <your-username>/goemotions-distilbert-6class
```

Then point the app at the Hub repo:

```bash
DISTILBERT_PATH=<your-username>/goemotions-distilbert-6class python app.py
```

`artifacts/distilbert/` is already in `.gitignore`. The three `.pt` files (12–14 MB each) can be committed as normal.

## Deploy for free on Hugging Face Spaces

1. Create a new Space with **SDK: Gradio** and hardware **CPU basic** (free).
2. Push `app.py`, `emotion_core.py`, `requirements.txt` and the `artifacts/` folder without `distilbert/`.
3. In the Space's **Settings → Variables**, add `DISTILBERT_PATH = <your-username>/goemotions-distilbert-6class`.
4. Add this header at the top of the Space's README so it knows what to launch:

```yaml
---
title: Undertone
emoji: 🎭
colorFrom: indigo
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
---
```

## Project structure

```
├── assets/                   # screenshots used in this README
├── app.py                    # Gradio interface: tabs, charts, styling
├── emotion_core.py           # preprocessing, model classes, inference and explanations
├── requirements.txt
├── scripts/
│   └── upload_distilbert.py  # push the fine-tuned model to the Hugging Face Hub
├── notebooks/
│   └── emotion_classification_attention.ipynb
└── artifacts/                # trained weights (see "Add the trained models")
```

`emotion_core.py` repeats the notebook's cleaning and tokenization exactly. If you change one, change the other, or predictions will drift.

## Limitations

- Trained on English Reddit comments, so formal writing, other languages, emojis and sarcasm are weak spots.
- Every input gets one of the six emotions. There is no neutral class, because neutral was excluded from the task.
- Disgust has only ~500 training examples and is the least reliable class (F1 ≈ 0.55–0.60).

## Acknowledgements

- Demszky et al., _GoEmotions: A Dataset of Fine-Grained Emotions_ (ACL 2020).
- Pennington et al., _GloVe: Global Vectors for Word Representation_ (EMNLP 2014).
- Sanh et al., _DistilBERT, a distilled version of BERT_ (2019).
