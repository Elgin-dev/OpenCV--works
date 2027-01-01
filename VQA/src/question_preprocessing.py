
import json
import numpy as np
from pathlib import Path


# ------------------------------------------------
# 1. Tokenization
# ------------------------------------------------

def tokenize(question):

    text = question["question"].lower()

    for punctuation in ["?", ";", ",", "."]:
        text = text.replace(punctuation, "")

    tokens = text.split()

    return tokens


# ------------------------------------------------
# 2. Build Vocabulary
# ------------------------------------------------

def build_vocab(questions):

    all_tokens = []

    for question in questions:
        tokens = tokenize(question)
        all_tokens.extend(tokens)

    unique_words = sorted(set(all_tokens))

    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for word in unique_words:
        if word not in vocab:
            vocab[word] = len(vocab)

    return vocab


# ------------------------------------------------
# 3. Load Training Questions
# ------------------------------------------------

def load_questions(json_path):

    with open(json_path, "r") as file:
        data = json.load(file)

    return data["questions"]


# ------------------------------------------------
# 4. Calculate Question Length Statistics
# ------------------------------------------------

def get_question_length_stats(questions):

    lengths = [
        len(tokenize(question))
        for question in questions
    ]

    stats = {
        "average": float(np.mean(lengths)),
        "percentile_95": int(np.percentile(lengths, 95)),
        "maximum": max(lengths)
    }

    return stats

def encode_question(question, vocab):

    tokens = question.lower().replace("?", "").replace(";", "").split()

    encoded = [
        vocab.get(word, vocab["<UNK>"])
        for word in tokens
    ]

    return encoded


def pad_sequence(encoded, max_length):

    length = len(encoded)

    if length < max_length:
        padded = encoded + [0] * (max_length - length)

    elif length > max_length:
        padded = encoded[:max_length]

    else:
        padded = encoded

    return padded


# ------------------------------------------------
# 5. Main Execution
# ------------------------------------------------

if __name__ == "__main__":

    data_path = Path(
        "/home/elgin-dev/project/VAQ/dataset/"
        "CLEVR_sample_500_fixed/questions/"
        "CLEVR_train_questions.json"
    )

    questions = load_questions(data_path)

    vocab = build_vocab(questions)

    stats = get_question_length_stats(questions)

    print("Vocabulary size:", len(vocab))
    print("Average question length:", stats["average"])
    print("95th percentile:", stats["percentile_95"])
    print("Maximum question length:", stats["maximum"])
