from PIL import Image

import torch
import os
import re
from torchvision.transforms import v2 as T
from torchvision import tv_tensors


class PennFudanDataset(torch.utils.data.Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        # Load and sort filenames so images and their annotation files line
        # up by index (self.imgs[i] corresponds to self.annotations[i]).
        self.imgs = list(sorted(os.listdir(os.path.join(root, "PNGImages"))))
        self.annotations = list(sorted(os.listdir(os.path.join(root, "Annotation"))))

    def __getitem__(self, idx):
        # Build full paths to this sample's image and annotation file.
        img_path = os.path.join(self.root, "PNGImages", self.imgs[idx])
        annotation_path = os.path.join(self.root, "Annotation", self.annotations[idx])
        img = Image.open(img_path).convert("RGB")

        # Parse ground-truth bounding boxes directly from Penn-Fudan's
        # Annotation/*.txt files (one "Bounding box for object N ... (x1, y1)
        # - (x2, y2)" line per pedestrian instance), rather than deriving
        # boxes from segmentation masks 
        #As the task is detection, not segmentation, we don't need to use the masks at all.
        boxes = []
        with open(annotation_path, 'r') as f:
            for line in f:
                if "Bounding box" in line:
                    # Only match the numeric coordinate pattern itself, not
                    # the surrounding label text -- keeps this robust to any
                    # variation in the text preceding the coordinates.
                    match = re.search(r'\((\d+), (\d+)\) - \((\d+), (\d+)\)', line)
                    if match:
                        x_min, y_min, x_max, y_max = map(int, match.groups())
                        boxes.append([x_min, y_min, x_max, y_max])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)

        num_objs = len(boxes)
        # Single foreground class (pedestrian) -- label 1 for every box.
        # Label 0 is implicitly "background" in torchvision's detection API.
        labels = torch.ones((num_objs,), dtype=torch.int64)

        image_id = torch.tensor([idx])

        # Box area, used by some evaluation protocols to report metrics
        # broken down by object size (small/medium/large).
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])

        # Penn-Fudan has no "crowd" annotations (overlapping/ambiguous
        # groups of instances) -- every instance is treated as a distinct,
        # separately-labeled object.
        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)

        # Wrap image and boxes in torchvision's tv_tensors types. This is
        # what lets T.Compose(...) transforms (e.g. RandomHorizontalFlip)
        # automatically apply the SAME geometric transform to both the
        # image and its boxes together -- without this wrapping, a flip
        # would flip only the image pixels while leaving box coordinates
        # unchanged, silently mislabeling every flipped sample.
        img = tv_tensors.Image(img)
        target = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes, format="XYXY", canvas_size=tuple(img.shape[-2:])
            ),
            "labels": labels,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd,
        }

        # Apply the train/eval transform pipeline (defined in get_transform
        # below) -- e.g. converts dtype, and for training only, randomly
        # flips image + boxes together.
        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.imgs)


def get_transform(train):
    # Training pipeline includes random horizontal flip (pedestrians look
    # equally valid mirrored, so this cheaply doubles effective data
    # variety on a small ~170-image dataset). Eval pipeline omits it
    # deliberately -- augmenting validation data would make metrics vary
    # run-to-run from randomness alone, corrupting comparisons between
    # experiments.
    transforms = [T.ToDtype(torch.float, scale=True)]
    if train:
        transforms.append(T.RandomHorizontalFlip(0.5))
    transforms.append(T.ToPureTensor())
    return T.Compose(transforms)


def collate_fn(batch):
    # Faster R-CNN expects a LIST of per-image tensors/targets, not one
    # stacked batch tensor -- box counts vary per image, so the default
    # collate (which tries to torch.stack everything) would crash on
    # differently-shaped box tensors. zip(*batch) just regroups the batch
    # into (images_tuple, targets_tuple) without stacking anything.
    return tuple(zip(*batch))


def get_dataset(root, train_split, seed):
    # Two separate dataset instances over the SAME files -- one with
    # augmentation (train), one without (val) -- since train/val need
    # different transform pipelines despite sharing the same underlying data.
    train_data = PennFudanDataset(root, transforms=get_transform(train=True))
    val_data = PennFudanDataset(root, transforms=get_transform(train=False))

    n = len(train_data)
    n_train = int(n * train_split)

    # Use a dedicated Generator (not the global RNG) so this split is
    # reproducible in isolation -- independent of whatever other random
    # calls happen elsewhere in the training script, regardless of order.
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=generator)

    train_data = torch.utils.data.Subset(train_data, indices[:n_train])
    val_data = torch.utils.data.Subset(val_data, indices[n_train:])

    return train_data, val_data