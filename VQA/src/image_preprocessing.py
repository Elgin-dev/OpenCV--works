from pathlib import Path
import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

base=Path("/home/elgin-dev/project/VAQ/dataset/CLEVR_sample_500_fixed")
images=base/"images"/"train"

img=sorted(images.glob("*.png"))


imgs=img[40]
open_img=Image.open(imgs)

'''
i=plt.imread(imgs)
plt.imshow(i)
plt.show()
plt.pause(2)
plt.close()
'''
open_img=open_img.convert("RGB")

print(open_img.size)
print(open_img.mode)

## resizing
resize_load=transforms.Resize((128,128))
r_img=resize_load(open_img)

print("resized",r_img.size)

##tensor conversion

to_tensor=transforms.ToTensor()
image_tensor=to_tensor(r_img)

print("Tensor shape:", image_tensor.shape)
print("Minimum:", image_tensor.min().item())
print("Maximum:", image_tensor.max().item())

plt.imshow(image_tensor.permute(1, 2, 0))
plt.title("Processed CLEVR Image")
plt.axis("off")
plt.show()