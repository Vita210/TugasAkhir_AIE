import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =============================
# LOAD MODELS
# =============================
crf = pickle.load(open("models/crf_model.pkl", "rb"))
svm = pickle.load(open("models/svm_model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))

bilstm_model = load_model("models/bilstm_model.keras")
tokenizer = pickle.load(open("models/tokenizer.pkl", "rb"))
ner2idx = pickle.load(open("models/ner2idx.pkl", "rb"))

idx2ner = {v: k for k, v in ner2idx.items()}

MAX_LEN = 50

# =============================
# CRF
# =============================
def word2features(sent, i):
    word = sent[i]
    features = {
        'word': word,
        'lower': word.lower(),
        'is_upper': word.isupper(),
    }
    if i > 0:
        features['-1:word'] = sent[i-1]
    if i < len(sent) - 1:
        features['+1:word'] = sent[i+1]
    return features


def predict_crf(text):
    tokens = text.lower().split()
    features = [word2features(tokens, i) for i in range(len(tokens))]
    pred = crf.predict_single(features)
    return tokens, pred


# =============================
# SVM
# =============================
def predict_svm(text):
    vec = tfidf.transform([text])
    pred = svm.predict(vec)
    return pred[0]


# =============================
# BiLSTM (FULL ABSA)
# =============================
def predict_bilstm(text):
    tokens = text.lower().split()

    seq = tokenizer.texts_to_sequences([tokens])
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding='post')

    ner_pred, sent_pred = bilstm_model.predict(pad)

    ner_pred = np.argmax(ner_pred, axis=-1)[0]
    sent_pred = sent_pred[0]

    ner_labels = [idx2ner[i] for i in ner_pred[:len(tokens)]]
    sent_pred = sent_pred[:len(tokens)]

    return tokens, ner_labels, sent_pred


# =============================
# EXTRACT ASPEK
# =============================
def extract_aspects(tokens, labels):
    aspects = []
    current = []

    for t, l in zip(tokens, labels):
        if l.startswith("B") or l.startswith("U"):
            if current:
                aspects.append(" ".join(current))
                current = []
            current.append(t)

        elif l.startswith("I") or l.startswith("L"):
            current.append(t)

        else:
            if current:
                aspects.append(" ".join(current))
                current = []

    if current:
        aspects.append(" ".join(current))

    return aspects


# =============================
# ASPEK + SENTIMEN (FINAL ABSA)
# =============================
def aspect_sentiment(tokens, labels, sentiments):
    results = []
    current_tokens = []
    current_sent = []

    for t, l, s in zip(tokens, labels, sentiments):
        if l.startswith("B") or l.startswith("U"):
            if current_tokens:
                results.append((
                    " ".join(current_tokens),
                    sentiment_label(np.mean(current_sent, axis=0))
                ))
                current_tokens, current_sent = [], []

            current_tokens.append(t)
            current_sent.append(s)

        elif l.startswith("I") or l.startswith("L"):
            current_tokens.append(t)
            current_sent.append(s)

        else:
            if current_tokens:
                results.append((
                    " ".join(current_tokens),
                    sentiment_label(np.mean(current_sent, axis=0))
                ))
                current_tokens, current_sent = [], []

    if current_tokens:
        results.append((
            " ".join(current_tokens),
            sentiment_label(np.mean(current_sent, axis=0))
        ))

    return results


def sentiment_label(vec):
    if vec[0] > vec[1] and vec[0] > vec[2]:
        return "positive"
    elif vec[1] > vec[0] and vec[1] > vec[2]:
        return "negative"
    else:
        return "neutral"