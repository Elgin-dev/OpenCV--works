from pathlib import Path
import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

def preprocess_image(image_path):
    img=Image.open(image_path)
    imgs=img.convert("RGB")
    trans=transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor()
    ])
    image_tensor = trans(imgs)
    return image_tensor