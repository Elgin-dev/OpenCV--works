import torch
from torch.utils.data import Dataset
import json
from pathlib import Path

from image_preprocessing import preprocess_image
from question_preprocessing import encode_question, pad_sequence
from answer_preprocessing import encode_answer


class VQADataset(Dataset):

    def __init__(
        self,
        json_path,
        image_dir,
        vocab,
        answer_vocab,
        max_length=30
    ):

        # Load question JSON
        with open(json_path, "r") as file:
            data = json.load(file)

        self.questions = data["questions"]

        # Store paths and vocabularies
        self.image_dir = Path(image_dir)
        self.vocab = vocab
        self.answer_vocab = answer_vocab
        self.max_length = max_length

    def __len__(self):

        return len(self.questions)

    def __getitem__(self, index):

        item = self.questions[index]

        # 1. Get image filename
        image_name = item["image_filename"]

        # 2. Get question
        question = item["question"]

        # 3. Get answer
        answer = item["answer"]

        # 4. Load and preprocess image
        image_path = self.image_dir / image_name
        image_tensor = preprocess_image(image_path)

        # 5. Encode question
        encoded_question = encode_question(
            question,
            self.vocab
        )

        # 6. Pad question
        padded_question = pad_sequence(
            encoded_question,
            self.max_length
        )

        # 7. Convert question to tensor
        question_tensor = torch.tensor(
            padded_question,
            dtype=torch.long
        )

        # 8. Encode answer
        answer_label = encode_answer(
            answer,
            self.answer_vocab
        )

        # 9. Convert answer to tensor
        answer_tensor = torch.tensor(
            answer_label,
            dtype=torch.long
        )

        return image_tensor, question_tensor, answer_tensor