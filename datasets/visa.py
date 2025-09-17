"""
Module for loading VisA zero-shot dataset in the same way as MVTec
"""

import os
from enum import Enum
from pathlib import Path

import PIL
import torch
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DatasetSplit(Enum):
    K_SHOT = "k_shot"
    VAL = "val"
    TEST = "test"


class FolderNames(Enum):
    GT = "gt"


VISA_CLASSNAMES = [
    'candle', 'capsules', 'cashew', 'chewinggum', 'fryum',
    'macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3',
    'pcb4', 'pipe_fryum',
]


class VisADataset(torch.utils.data.Dataset):
    def __init__(
            self,
            source,
            class_name,
            imagesize=None,
            split=DatasetSplit.TEST,
            clip_transformer=None
    ):
        super().__init__()
        self.source = source
        self.split = split
        self.class_name = class_name if class_name is not None else VISA_CLASSNAMES
        self.folders = self._get_folders()

        self.data_to_iterate = get_image_info(source, class_name, split)

        if split == DatasetSplit.TEST:
            self.transform_img = [
                transforms.Resize((imagesize, imagesize)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
            self.transform_img = transforms.Compose(self.transform_img)

            self.transform_mask = [
                transforms.Resize((37, 37), interpolation=InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ]
            self.transform_mask = transforms.Compose(self.transform_mask)

        else:
            self.transform_img = clip_transformer
            self.transform_mask = [
                transforms.Resize((37, 37), interpolation=InterpolationMode.NEAREST),
                transforms.ToTensor(),
            ]
            self.transform_mask = transforms.Compose(self.transform_mask)

        self.imagesize = imagesize

    def __getitem__(self, idx):
        image_path = self.data_to_iterate[idx]["img"]
        gt_path = self.data_to_iterate[idx]["gt"]

        image = PIL.Image.open(image_path).convert("RGB")

        try:
            image = self.transform_img(image)
        except TypeError as e:
            print(f"CLIP_TRANSFORMER = {self.transform_img}, please setup clip_transfomer first: {e}")

        if not os.path.exists(gt_path):
            gt_mask = torch.zeros((1, int(self.imagesize / 16), int(self.imagesize / 16)))
        else:
            gt_mask = PIL.Image.open(gt_path)
            gt_mask = self.transform_mask(gt_mask)

        # Extract anomaly type from filename
        filename = image_path.split("/")[-1]
        # For VisA, anomaly type is the part before the first underscore
        anomaly_type = filename.split("_")[0] if "_" in filename else "unknown"
        # Check if it's a  sample (normal) or anomaly
        is_anomaly = int("normal" not in filename.lower())

        return {
            "index": idx,
            "img": image,
            "gt": gt_mask,
            "name": filename,
            "anomaly_type": anomaly_type,
            "is_anomaly": is_anomaly,
            "gt_path": gt_path,
            "image_path": image_path
        }

    def __len__(self):
        return len(self.data_to_iterate)

    def get_cls_names(self):
        return self.class_name

    def _get_folders(self):
        return _get_folders(self.source, self.class_name, self.split)

    def original_size(self):
        gt_path = self.data_to_iterate[0]["gt"]
        gt_mask = PIL.Image.open(gt_path)
        return gt_mask.size


def _get_folders(data_source, class_name, split=DatasetSplit.TEST, folder_names=None):
    data_source = os.path.join(data_source, class_name)
    partition = split.value

    img_folder = os.path.join(data_source, partition)  # folder of images
    gt_folder = os.path.join(data_source, FolderNames.GT.value, partition)

    if folder_names is None:
        return {'img_folder': img_folder, 'gt_folder': gt_folder}
    else:
        folders = {}
        for folder_name in folder_names:
            if folder_name == 'img_folder':
                folders['img_folder'] = img_folder
            elif folder_name == 'gt_folder':
                folders['gt_folder'] = gt_folder
            else:
                raise ValueError(f"Unknown folder name: {folder_name}")
        return folders


def get_image_info(data_source, class_name, split=DatasetSplit.TEST):
    all_paths = {}

    all_folder = _get_folders(data_source, class_name, split)

    # Check if the folder exists
    if not os.path.exists(all_folder['img_folder']):
        return []

    file_names = sorted(os.listdir(os.path.join(all_folder['img_folder'])))

    paths = list(map(lambda folder, names: [os.path.join(folder, name) for name in names],
                     [all_folder[key] for key in ['img_folder', 'gt_folder']], [file_names for _ in range(2)]))

    for i, key in enumerate(['img_folder', 'gt_folder']):
        all_paths[key] = paths[i]

    zip_paths = zip(*(all_paths[key] for key in ['img_folder', 'gt_folder']))
    data_to_iterate = [{"img": path_1, "gt": path_2} for path_1, path_2 in zip_paths]
    return data_to_iterate


if __name__ == "__main__":
    source = os.path.join(Path.home(), "Documents/path/to/visa_zero_shot")

    data = VisADataset(source=source, class_name="pcb1", imagesize=224)

    dataloader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=False, pin_memory=True)
    tensor_to_pil = transforms.ToPILImage()

    for i, image_info in enumerate(dataloader):
        if i > 1:
            break
        img = image_info['img']
        mask = image_info['gt']
        print(f"Anomaly type: {image_info['anomaly_type'][0]}")
        print(f"Is anomaly: {image_info['is_anomaly'][0]}")
        img = tensor_to_pil(img[0])
        mask = tensor_to_pil(mask[0])
        img.show()
        mask.show()
