import torch 
import torch.nn as nn

class image_encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(128, 256)
    def forward(self, image):

        features = self.cnn(image)
        features = torch.flatten(features, start_dim=1)
        features = self.fc(features)

        return features

class QuestionEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, question):

        embedded = self.embedding(question)

        output, (hidden, cell) = self.lstm(embedded)

        features = hidden[-1]

        features = self.fc(features)

        return features
        
if __name__ == "__main__":

    vocab_size = 82

    model = QuestionEncoder(
        vocab_size=vocab_size,
        embed_dim=128,
        hidden_dim=256,
        output_dim=256
    )

    dummy_question = torch.randint(1, vocab_size, (16, 30))

    output = model(dummy_question)

    print("Input shape:", dummy_question.shape)
    print("Question feature shape:", output.shape)