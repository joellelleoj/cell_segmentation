"""Coding Task DeepLearning."""
import os
from dotenv import load_dotenv
import torch
from PIL import Image
import torchvision.transforms.v2 as T

load_dotenv()

dataset_val_path = os.getenv('DATASET_VAL')
dataset_train_path = os.getenv('DATASET_TRAIN')


class Dataset:
    """Loads images and masks from a root directory."""

    def __init__(self, root):
        self.dataset_root = root
        if os.path.isdir(self.dataset_root):
            self.images_path = os.path.join(root, 'imgs')
            self.mask_path = os.path.join(root, 'masks')
            image_tensor = self.create_tensors()
            # if(runTests(images)):
            print(image_tensor.shape)
            print(image_tensor.dtype)

        else:
            raise AttributeError(
                "Invald root path to your dataset. Maybe try an absolute path in your .env?")
   
    # TO-DO: Override index operator
    def __getitem__(self, index):
        """Return image and mask for the given index (not implemented yet)."""

    def print_directories(self):
        """Print the file names of both directories."""
        for x in [self.images_path, self.mask_path]:
            for _, _, files in os.walk(x):
                print(f"Files: {files}")

    def create_tensors(self):
        """Load all images and stack them into one tensor."""
        tmp_tensor = []
        for _, _, fnames in os.walk(self.images_path):
            for f in fnames:
                image = Image.open(f)
                to_tensor = T.ToTensor()
                tmp_tensor.append(to_tensor(image))
            image_tensor = torch.stack(tmp_tensor, dim=0)
        return image_tensor

    def run_tests(self):
        """Placeholder for tests."""

        # for j in os.walk(self.mask_path):
        #      mask = os.path.join(self.images_path, i)

       #
        # Might be useful later
        # torchvision.transforms.ToTensor(),
        # torchvision.transforms.Normalize((0.1307,), (0.3081,)


if __name__ == '__main__':
    # initialize dataset objects
    dataset_train = Dataset(dataset_train_path)
    dataset_val = Dataset(dataset_val_path)


# Tasks data
# - for an index it should return two PyTorch tensors: image and mask.
#   Channels-first, then spatial coordinates for unified checking
# - write basic tests: right shape and return type of img and mask,
#   len of the dataset class
#
# Hints:
# - os.walk might be useful. It will need a double for-loop because it
#   iterates over subdirectories and returns three structures for each
#   subdirectory found.
# - pathlib.Path for high-level stuff:
#   https://docs.python.org/3/library/pathlib.html
#   OR
#   os.path has useful functions to concatenate and split file system paths,
#   in particular os.path.join, os.path.dirname and os.path.basename are
#   very useful.
