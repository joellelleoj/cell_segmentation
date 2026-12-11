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
        """Load all images and stack them into one tensor."""
        tmp_tensor_img = []
        tmp_tensor_mask = []
        to_image = T.ToImage()
        to_float = T.ToDtype(torch.float32, scale=True)

        for _, _, fnames in os.walk(self.images_path):
            for f in sorted(fnames):
                image = Image.open(os.path.join(self.images_path, f))
                tmp_tensor_img.append(to_float(to_image(image)))
            image_tensor = torch.stack(tmp_tensor_img, dim=0)
        for _, _, fnames in os.walk(self.mask_path):
            for f in sorted(fnames):
                mask_file = os.path.join(self.mask_path, f)
                mask = torch.from_numpy(np.load(mask_file))
                tmp_tensor_mask.append(mask.to(torch.float32))
            mask_tensor = torch.stack(tmp_tensor_mask)
            mask_tensor = mask_tensor.permute(0,3,1,2)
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
