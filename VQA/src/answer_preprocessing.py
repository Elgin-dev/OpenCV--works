import json

data_path = "/home/elgin-dev/project/VAQ/dataset/CLEVR_sample_500_fixed/questions/CLEVR_train_questions.json"

with open(data_path, "r") as file:
    data = json.load(file)

questions = data["questions"]

all_answers = []

for item in questions:
    answer = item["answer"]
    all_answers.append(answer)

unique_answers = sorted(set(all_answers))

print("Unique answers:", unique_answers)
print("Total unique answers:", len(unique_answers))

answer_vocab = {}

for answer in unique_answers:
    answer_vocab[answer] = len(answer_vocab)

print(answer_vocab)

def encode_answer(answer, answer_vocab):
    return answer_vocab[answer]
sample_answer = questions[0]["answer"]

encoded_answer = encode_answer(sample_answer, answer_vocab)

print("Original answer:", sample_answer)
print("Encoded answer:", encoded_answer)