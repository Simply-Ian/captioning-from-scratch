"""Применяет общую для трейна и валидации предобработку к изображению"""
import torch
from torchvision.transforms import v2
from torchvision.io import decode_image, write_jpeg
import sys

def PadIfNeeded(x: torch.Tensor, side: int, color: tuple[int, int, int]):
    differences = side - torch.Tensor(list(x.shape[1:]))
    differences[differences < 0] = 0
    padding_size = [
        (differences[1] // 2).int().item(), 
        (differences[0] // 2).int().item(),
        torch.ceil(differences[1] / 2).int().item(), 
        torch.ceil(differences[0] / 2).int().item()
        
    ]
    return v2.Pad(padding_size, color, padding_mode='constant').__call__(x) # pyright: ignore[reportArgumentType]

MAX_SIZE = 96
pipeline = v2.Compose([
    v2.Resize(size=None, max_size=MAX_SIZE),
    v2.Lambda(lambda x: PadIfNeeded(x, MAX_SIZE, (0, 0, 0)))
])

image_path = sys.argv[1]
image = decode_image(image_path)
image = pipeline(image)
write_jpeg(image, image_path + '.jpg')