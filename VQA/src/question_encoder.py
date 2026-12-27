from question_preprocessing import vocab

def encode_question(question, vocab):

    tokens = question.lower().replace("?", "").replace(";", "").split()
    encoded = [
        vocab.get(word, vocab["<UNK>"])
        for word in tokens
    ]

    return encoded