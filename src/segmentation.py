import os
from dotenv import load_dotenv
import torchvision
import torch
from PIL import Image

load_dotenv()

dataset_val_path = os.getenv('DATASET_VAL')
dataset_train_path = os.getenv('DATASET_TRAIN')

class dataset:
        def __init__(self, root ):
            self.dataset_root = root
            if(os.path.isdir(self.dataset_root)): 
                self.images_path = os.path.join(root, 'imgs')
                self.mask_path = os.path.join(root, 'masks')    
                self.createTensors()            
            else: 
                  raise Exception("Invald root path to your dataset. Maybe try an absolute path in your .env?")
        #TO-DO: Override index operator
        def __getitem__(self, index):
             pass

        def printDirectorys(self):
              for x in [self.images_path, self.mask_path]:
                for  root, dirs, files in os.walk(x):
                    print(f"Files: {files}")    
        
        def createTensors(self): 
            # images first
            tmp_tensor = []
            for i in os.walk(self.images_path):
                 image = Image.open(os.path.join(self.images_path, i))
                 tmp_tensor.append(torch.tensor(image))
            image_tensor =  torch.stack(tmp_tensor, dim=0)
                 
            for j in os.walk(self.mask_path):
                 mask = os.path.join(self.images_path, i)


           # torch.toTensor(image)
            # Might be useful later
            # torchvision.transforms.ToTensor(),
            # torchvision.transforms.Normalize((0.1307,), (0.3081,))
            pass



if __name__=='__main__':
    # initialize dataset objects
    dataset_train = dataset(dataset_train_path)
    dataset_val = dataset(dataset_val_path)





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
