import cv2
import numpy as np
from pathlib import Path
import torch


def count_files(nr, data_folder="data"):
    folder = Path(data_folder)

    files = list(folder.glob(f"data{nr}_*.png"))
    return len(files)

def crop_image(img):
    """
    Crops the image to the bounding box of the white pixels, with a padding of 10 pixels.
    """
    padding = 10

    coords = np.where(img < 255)

    y_min, y_max = coords[0].min(), coords[0].max()
    x_min, x_max = coords[1].min(), coords[1].max()

    return img[y_min - padding:y_max + 1 + padding, x_min - padding:x_max + 1 + padding]

def center_image(img):
    """
    Centers the cropped image on a white background, maintaining the aspect ratio. Resolution changes
    """
    original_h, original_w = img.shape

    cropped = crop_image(img)
    crop_h, crop_w = cropped.shape

    target_ratio = original_w / original_h

    cropped_ratio = crop_w / crop_h

    if cropped_ratio < target_ratio:
        new_w = int(crop_h * target_ratio)
        new_h = crop_h
    else:
        new_h = int(crop_w / target_ratio)
        new_w = crop_w
    
    padded = np.full((new_h, new_w), 255, dtype=np.uint8)
    y_offset = (new_h - crop_h) // 2
    x_offset = (new_w - crop_w) // 2

    padded[
        y_offset:y_offset + crop_h,
        x_offset:x_offset + crop_w
    ] = cropped

    return padded

def convert_image(img):
    """
    Converts the drawn image to a 32x48 pixel image, inverting the colors and centering the content.
    """
    inverted = 255 - img
    inverted = center_image(inverted)
    resized = cv2.resize(inverted, (32,48), interpolation=cv2.INTER_AREA)
    
    return resized
