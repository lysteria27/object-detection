
from PIL import Image

import torch
import os
import re


def _to_tensor_image(img):
    if isinstance(img, torch.Tensor):
        tensor = img
    elif isinstance(img, Image.Image):
        img = img.convert("RGB")
        data = torch.tensor(list(img.getdata()), dtype=torch.uint8)
        tensor = data.reshape((img.height, img.width, 3)).permute(2, 0, 1)
    else:
        tensor = torch.as_tensor(img)

    if tensor.dtype != torch.float32 and tensor.dtype != torch.float64:
        tensor = tensor.to(dtype=torch.float32)

    if tensor.max() > 1.0:
        tensor = tensor / 255.0

    return tensor

class PennFudanDataset(torch.utils.data.Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        # load all image files, and sort to ensure that they are aligned
        self.imgs = list(sorted(os.listdir(os.path.join(root, "PNGImages"))))
        self.annotations = list(sorted(os.listdir(os.path.join(root, "Annotation"))))

    def __getitem__(self, idx):
        # load images and masks
        img_path = os.path.join(self.root, "PNGImages", self.imgs[idx])
        annotation_path = os.path.join(self.root, "Annotation", self.annotations[idx])
        img = Image.open(img_path).convert("RGB")

        boxes = []
        with open(annotation_path, 'r') as f:
            for line in f:
                if "Bounding box" in line:
                    # Extract the bounding box coordinates using regex
                    match = re.search(r'\((\d+), (\d+)\) - \((\d+), (\d+)\)', line)
                    if match:
                        x_min, y_min, x_max, y_max = map(int, match.groups())
                        boxes.append([x_min, y_min, x_max, y_max])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)

        num_objs = len(boxes)
        labels = torch.ones((num_objs,), dtype=torch.int64)

        image_id = torch.tensor([idx])

        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])

        # suppose all instances are not crowd
        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        img = _to_tensor_image(img)
        return img, target
    
    def __len__(self):
        return len(self.imgs)
    

from torchvision.transforms import v2 as T


def get_transform(train):
    def transform(img, target):
        if train and torch.rand(1).item() < 0.5:
            img = T.RandomHorizontalFlip(p=1.0)(img)
        return img, target

    return transform

def collate_fn(batch):
    return tuple(zip(*batch))

def get_dataset(root, train_split, seed):
    #Load dataset
    train_data = PennFudanDataset(root, transforms=get_transform(train=True))
    val_data = PennFudanDataset(root, transforms=get_transform(train=False))

    n = len(train_data)
    n_train = int(n * train_split)

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=generator)

    train_data = torch.utils.data.Subset(train_data, indices[:n_train])
    val_data = torch.utils.data.Subset(val_data, indices[n_train:])

    return train_data, val_data