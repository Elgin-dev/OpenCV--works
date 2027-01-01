import torch
import torch.nn as nn

class MultimodalFusion(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, image_features, question_features):

        combined = torch.cat(
            (image_features, question_features),
            dim=1
        )

        return combined