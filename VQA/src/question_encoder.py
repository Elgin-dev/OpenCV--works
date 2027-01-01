import torch
import torch.nn as nn


class QuestionEncoder(nn.Module):

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, output_dim=256):
        super().__init__()

        # Step 1: Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )

        # Step 2: LSTM layer
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        # Step 3: Fully connected layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, question):

        embedded = self.embedding(question)

        output, (hidden, cell) = self.lstm(embedded)

        features = hidden[-1]

        features = self.fc(features)

        return features