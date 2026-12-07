"""Coding Task DeepLearning."""
import os
from dotenv import load_dotenv
import torch
from PIL import Image
import torchvision.transforms.v2 as T
import numpy as np

load_dotenv()

dataset_val_path = os.getenv('DATASET_VAL')
dataset_train_path = os.getenv('DATASET_TRAIN')

# test related variables check for amount of images/masks

class Dataset:
    """Loads images and masks from a directory."""

    def __init__(self, root):
        self.dataset_root = root
        if os.path.isdir(self.dataset_root):
            self.images_path = os.path.join(root, 'imgs')
            self.mask_path = os.path.join(root, 'masks')
            self.image_tensor, self.mask_tensor = self.create_tensors()
            self.check_dataset()
        else:
            raise AttributeError(
                "Invald root path to your dataset. Maybe try an absolute path in your .env?")
    # TO-DO: Override index operator
    def __getitem__(self, index):
        """Return image and mask for the given index."""
        return self.image_tensor[index], self.mask_tensor[index]
    def print_directories(self):
        """Print the file names of both directories."""
        for x in [self.images_path, self.mask_path]:
            for _, _, files in os.walk(x):
                print(f"Files: {files}")

    def create_tensors(self):
        """Load all images and stack them into one tensor."""
        tmp_tensor_img = []
        tmp_tensor_mask = []
        to_image = T.ToImage()
        to_float = T.ToDtype(torch.float32, scale=True)

        for _, _, fnames in os.walk(self.images_path):
            for f in fnames:
                image = Image.open(os.path.join(self.images_path, f))
                tmp_tensor_img.append(to_float(to_image(image)))
            image_tensor = torch.stack(tmp_tensor_img, dim=0)
        for _, _, fnames in os.walk(self.mask_path):
            for f in fnames:
                mask_file = os.path.join(self.mask_path, f)
                mask = torch.from_numpy(np.load(mask_file))
                tmp_tensor_mask.append(mask.to(torch.float32))
            mask_tensor = torch.stack(tmp_tensor_mask)
            mask_tensor = mask_tensor.permute(0,3,1,2)
        return image_tensor, mask_tensor

    def check_dataset(self):
        """Check file counts, dtype and shapes of the loaded tensors."""
        images, masks = self.image_tensor, self.mask_tensor
        _, _, img_files = next(os.walk(self.images_path))
        _, _, mask_files = next(os.walk(self.mask_path))

        assert len(img_files) == len(mask_files), (
            f"Different number of files: {len(img_files)} images, {len(mask_files)} masks")
        assert images.shape[0] == len(img_files), (
            f"Image tensor has {images.shape[0]} entries for {len(img_files)} files")
        assert masks.shape[0] == len(mask_files), (
            f"Mask tensor has {masks.shape[0]} entries for {len(mask_files)} files")

        assert images.dtype == torch.float32, f"Expected float32 images, got {images.dtype}"
        assert masks.dtype == torch.float32, f"Expected float32 masks, got {masks.dtype}"

        assert images.ndim == 4, f"Images must be (N, C, H, W), got {tuple(images.shape)}"
        assert masks.ndim == 4, f"Masks must be (N, C, H, W), got {tuple(masks.shape)}"
        assert images.shape[2:] == masks.shape[2:], (
        f"Spatial size differs: images {tuple(images.shape[2:])}, masks {tuple(masks.shape[2:])}")

        print("All dataset checks passed.")


if __name__ == '__main__':
    # initialize dataset objects
    dataset_train = Dataset(dataset_train_path)
    dataset_val = Dataset(dataset_val_path)
