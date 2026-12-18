import os

import numpy as np
import torch
import torch.utils.data
import torchvision.transforms.v2 as T
from PIL import Image


class CellData(torch.utils.data.Dataset):
    """Loads images and masks from a directory."""
    def __init__(self, root):
        self.dataset_root = root
        if os.path.isdir(self.dataset_root):
            self.images_path = os.path.join(root, 'imgs')
            self.mask_path = os.path.join(root, 'masks')
            # only remember the file names, load the data on access
            self.img_files = sorted(os.listdir(self.images_path))
            self.mask_files = sorted(os.listdir(self.mask_path))
            assert len(self.img_files) == len(self.mask_files), (
                f"{len(self.img_files)} images but {len(self.mask_files)} masks")
            self.to_image = T.ToImage()
            self.to_float = T.ToDtype(torch.float32, scale=True)
        else:
            raise AttributeError(
                "Invald root path to your dataset.")

    def __getitem__(self, index):
        """Load and return image (C, H, W) and mask (C, H, W) for the given index."""
        with Image.open(os.path.join(self.images_path, self.img_files[index])) as image:
            img = self.to_float(self.to_image(image))
        mask = torch.from_numpy(np.load(os.path.join(self.mask_path, self.mask_files[index])))
        mask = mask.permute(2, 0, 1).to(torch.float32)  # (H, W, C) -> (C, H, W)
        return img, mask

    def __len__(self):
        """Return the number of samples."""
        return len(self.img_files)

    def print_directories(self):
        """Print the file names of both directories."""
        print(f"Images: {self.img_files}")
        print(f"Masks: {self.mask_files}")


def test_dataset(ds):
    """Basic tests: length, return types and shapes."""
    img, mask = ds[0]
    assert len(ds) == len(ds.img_files) == len(ds.mask_files)
    assert len(ds) > 0
    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert img.shape == (3, 256, 256)
    assert mask.shape == (6, 256, 256)
    print("All tests passed.")
