"""Shared neural text encoding and model inference. No model files are loaded here."""

from collections import Counter
import re

DEFAULT_LENGTH = 200
NEURAL_MODELS = frozenset({"cnn", "lstm", "rnn"})
CLASSICAL_MODELS = frozenset({"svm", "decision_tree", "adaboost"})


def normalize(text):
    """Keep the training notebook's English-only punctuation removal convention."""
    return " ".join(re.sub(r"[^a-zA-Z\s]", "", text.lower()).split())


def build_vocabulary(train_texts, min_freq=2, max_vocab_size=10_000):
    if max_vocab_size < 2 or min_freq < 1:
        raise ValueError("Reserve at least two token IDs and a positive frequency.")
    counts = Counter(word for text in train_texts for word in normalize(text).split())
    vocabulary = {"<PAD>": 0, "<UNK>": 1}
    for word, count in counts.most_common(max_vocab_size - 2):
        if count >= min_freq:
            vocabulary[word] = len(vocabulary)
    return vocabulary


def encode(text, vocabulary, max_length=DEFAULT_LENGTH):
    """Map to exactly max_length IDs using the provided vocabulary without fitting."""
    if not isinstance(max_length, int) or max_length <= 0:
        raise ValueError("Sequence length must be a positive integer.")
    words = normalize(text).split()[:max_length]
    ids = [vocabulary.get(word, vocabulary["<UNK>"]) for word in words]
    return ids + [vocabulary["<PAD>"]] * (max_length - len(ids))


def predict(text, model_name, models):
    """Run a loaded Streamlit model bundle and return label, class scores and score."""
    name = model_name.lower()
    if name not in NEURAL_MODELS | CLASSICAL_MODELS:
        raise ValueError(f"Unknown classifier {name}")
    if not normalize(text):
        raise ValueError("Enter text containing English letters.")
    model = models[name]
    if name in NEURAL_MODELS:
        import torch

        length = models.get("model_configs", {}).get("max_seq_length", DEFAULT_LENGTH)
        ids = encode(text, models["vocab_to_idx"], length)
        with torch.inference_mode():
            logits = model(torch.tensor([ids], dtype=torch.long))
            scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
        label = int(scores.argmax())
    else:
        features = models["vectorizer"].transform([normalize(text)])
        label = int(model.predict(features)[0])
        by_label = dict(zip(model.classes_, model.predict_proba(features)[0]))
        scores = [float(by_label[0]), float(by_label[1])]
    # A calibrated SVM can predict a different class than argmax(predict_proba).
    return label, scores, float(scores[label])
