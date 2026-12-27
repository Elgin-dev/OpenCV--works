import json


def tokenize(dat):
    text = dat["question"].lower()
    text = text.replace("?", "").replace(";", "")
    return text.split()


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
        vocab[word] = len(vocab)

    return vocab


data = "/home/elgin-dev/project/VAQ/dataset/CLEVR_sample_500_fixed/questions/CLEVR_train_questions.json"

with open(data, "r") as file:
    d = json.load(file)

questions = d["questions"]

vocab = build_vocab(questions)

print("Vocabulary size:", len(vocab))
print("Vocabulary:", vocab)