
import json
from pathlib import Path
from torch.utils.data import DataLoader

from dataset import VQADataset
from question_preprocessing import build_vocab
from answer_preprocessing import build_answer_vocab


# ------------------------------------------------
# 1. Dataset paths
# ------------------------------------------------

BASE_DIR = Path(
    "/home/elgin-dev/project/VAQ/dataset/"
    "CLEVR_sample_500_fixed"
)

TRAIN_JSON = BASE_DIR / "questions/CLEVR_train_questions.json"
VAL_JSON = BASE_DIR / "questions/CLEVR_val_questions.json"

TRAIN_IMAGES = BASE_DIR / "images/train"
VAL_IMAGES = BASE_DIR / "images/val"


# ------------------------------------------------
# 2. Load training questions
# ------------------------------------------------

with open(TRAIN_JSON, "r") as file:
    train_data = json.load(file)

train_questions = train_data["questions"]


# ------------------------------------------------
# 3. Build training vocabulary
# ------------------------------------------------

vocab = build_vocab(train_questions)


# ------------------------------------------------
# 4. Build answer vocabulary
# ------------------------------------------------

answer_vocab = build_answer_vocab(train_questions)


# ------------------------------------------------
# 5. Create datasets
# ------------------------------------------------

train_dataset = VQADataset(
    json_path=TRAIN_JSON,
    image_dir=TRAIN_IMAGES,
    vocab=vocab,
    answer_vocab=answer_vocab,
    max_length=30
)

val_dataset = VQADataset(
    json_path=VAL_JSON,
    image_dir=VAL_IMAGES,
    vocab=vocab,
    answer_vocab=answer_vocab,
    max_length=30
)


# ------------------------------------------------
# 6. Create DataLoaders
# ------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


# ------------------------------------------------
# 7. Print dataset information
# ------------------------------------------------

if __name__ == "__main__":

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    print("Question vocabulary size:", len(vocab))
    print("Answer vocabulary size:", len(answer_vocab))

    images, questions, answers = next(iter(train_loader))

    print("\nTRAINING BATCH")
    print("Images:", images.shape)
    print("Questions:", questions.shape)
    print("Answers:", answers.shape)

    images, questions, answers = next(iter(val_loader))

    print("\nVALIDATION BATCH")
    print("Images:", images.shape)
    print("Questions:", questions.shape)
    print("Answers:", answers.shape)
