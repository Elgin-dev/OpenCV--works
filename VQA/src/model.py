import torch 
import torch.nn as nn

class image_encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv2d(3,32,kernel_size=3,stride=1,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
    def forward(self, image):

        features = self.cnn(image)

        return features

if __name__ == "__main__":

    model = image_encoder()
    dummy_image = torch.randn(16, 3, 128, 128)
    output = model(dummy_image)
    print("Input shape:", dummy_image.shape)
    print("CNN output shape:", output.shape)