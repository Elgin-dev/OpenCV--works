from question_preprocessing import vocab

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
