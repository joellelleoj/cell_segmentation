"""Coding Task DeepLearning."""
import os 
import torch
import torch.utils.data
from dotenv import load_dotenv
from PIL import Image
import torchvision.transforms.v2 as T
import numpy as np  

load_dotenv()

dataset_val_path = os.getenv('DATASET_VAL')
dataset_train_path = os.getenv('DATASET_TRAIN')

# test related variables check for amount of images/masks

class CellData(torch.utils.data.Dataset):
    """Loads images and masks from a directory."""
    def __init__(self, root):
        self.dataset_root = root
        if os.path.isdir(self.dataset_root):
            self.images_path = os.path.join(root, 'imgs')
            self.mask_path = os.path.join(root, 'masks')
            self.image_tensor, self.mask_tensor = self.create_tensors()
        else:
            raise AttributeError(
                "Invald root path to your dataset. Maybe try an absolute path in your .env?")
    def __getitem__(self, index):
        """Return image and mask for the given index."""
        return self.image_tensor[index], self.mask_tensor[index]

    def __len__(self):
        """Return the number of samples."""
        return self.image_tensor.shape[0]

    def print_directories(self):
        """Print the file names of both directories."""
        for x in [self.images_path, self.mask_path]:
            for _, _, files in os.walk(x):
                print(f"Files: {files}")

    def create_tensors(self):
        """Load all images and masks into preallocated tensors."""
        to_image = T.ToImage()
        to_float = T.ToDtype(torch.float32, scale=True)

        img_files = sorted(os.listdir(self.images_path))
        mask_files = sorted(os.listdir(self.mask_path))
        n = len(img_files)

        # read shapes from the first sample
        with Image.open(os.path.join(self.images_path, img_files[0])) as first_img:
            img_shape = to_float(to_image(first_img)).shape  # (C, H, W)
        h, w, c = np.load(os.path.join(self.mask_path, mask_files[0])).shape  # (H, W, C)

        # allocate the final tensors once
        image_tensor = torch.empty((n, *img_shape), dtype=torch.float32)
        mask_tensor = torch.empty((n, c, h, w), dtype=torch.float32)

        # fill them sample by sample
        for i, f in enumerate(img_files):
            with Image.open(os.path.join(self.images_path, f)) as image:
                image_tensor[i] = to_float(to_image(image))
        for i, f in enumerate(mask_files):
            mask = torch.from_numpy(np.load(os.path.join(self.mask_path, f)))
            mask_tensor[i] = mask.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)

        return image_tensor, mask_tensor


def test_dataset(ds):
    """Basic tests: length, return types and shapes."""
    img, mask = ds[0]
    assert len(ds) > 0
    assert isinstance(img, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert img.shape == (3, 256, 256)
    assert mask.shape == (6, 256, 256)
    print("All tests passed.")


if __name__ == '__main__':
    # initialize dataset objects
    dataset_train = CellData(dataset_train_path)
    dataset_val = CellData(dataset_val_path)

    test_dataset(dataset_train)
    test_dataset(dataset_val)
