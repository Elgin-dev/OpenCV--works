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

if __name__ == "__main__":

    model = image_encoder()
    dummy_image = torch.randn(16, 3, 128, 128)
    output = model(dummy_image)
    print("Input shape:", dummy_image.shape)
    print("CNN output shape:", output.shape)