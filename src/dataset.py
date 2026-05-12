from torch.utils.data.dataset import Dataset
from pathlib import Path
import cv2
import torch
import re

class NumberDataset(Dataset):

    def __init__(self, folder):

        self.files = list(Path(folder).glob("*.png"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        Load an image, normalize it, and extract the label from the filename.
        The label is expected to be a single digit (0-9) at the start of the filename,
        followed by an underscore (e.g., "data3_0.png" would have a label of 3).
        """

        file = self.files[idx]

        img = self.load_image(file)

        # haal label uit filename
        match = re.match(
            r"data(\d)_",
            file.name
        )

        label = int(match.group(1))

        return img, label
    
    def load_image(self, file):
        # laad image
        img = cv2.imread(
            str(file),
            cv2.IMREAD_GRAYSCALE
        )

        # normalize
        img = img.astype("float32") / 255.0

        # voeg channel dimension toe
        return torch.from_numpy(img).unsqueeze(0)