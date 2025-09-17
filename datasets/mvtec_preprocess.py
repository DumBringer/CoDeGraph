"""
for construct zero-shot test dataset like MUSC
"""
import os
import random
import cv2
import numpy as np
from pathlib import Path
import shutil

CLASSNAMES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]


class MVtecSolver(object):
    def __init__(
            self,
            source,
            out_folder="mvtec_custom",
            seed=58939
    ):
        self.source = source
        self.out_folder = out_folder
        self.seed = seed

    def save_images(self, img_paths, gt_paths, class_name, split: str):
        if os.path.exists(os.path.join(self.source, self.out_folder, class_name, split)):
            proceed = show_warning_with_confirmation(f"This will delete the folder {self.out_folder}/{class_name}.")
            if proceed:
                shutil.rmtree(os.path.join(self.source, self.out_folder, class_name))
                os.makedirs(os.path.join(self.source, self.out_folder, class_name, split))
                os.makedirs(os.path.join(self.source, self.out_folder, class_name, "gt", split))

            else:
                raise FileExistsError("Folder already exists.")

        else:
            os.makedirs(os.path.join(self.source, self.out_folder, class_name, split))
            os.makedirs(os.path.join(self.source, self.out_folder, class_name, "gt", split))

        for i, (img_path, gt_path) in enumerate(zip(img_paths, gt_paths)):
            img = cv2.imread(img_path)
            anomaly_type = os.path.basename(os.path.dirname(img_path))
            new_name = f"{anomaly_type}_{i:03d}.png"
            save_img_dir = os.path.join(self.source, self.out_folder, class_name, split)
            save_gt_dir = os.path.join(self.source, self.out_folder, class_name, "gt", split)
            cv2.imwrite(os.path.join(save_img_dir, new_name), img)
            if gt_path is None:
                gt = np.zeros((img.shape[0], img.shape[1])).astype(np.uint8)
            else:
                gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(os.path.join(save_gt_dir, new_name), gt)

    def run(self, class_name):
        train_img_paths, train_gt_paths, test_img_paths, test_gt_paths = self.get_paths(class_name)

        # Move all anomaly and normal samples in test to the new test folder
        self.save_images(test_img_paths, test_gt_paths, class_name, "test")
        self.save_images(train_img_paths, train_gt_paths, class_name, "train")

    @staticmethod
    def map_to_mask_name(name):
        name, extension = name.split(".")
        return name + "_mask." + extension

    def get_paths(self, class_name):
        random.seed(self.seed)
        train_img_paths, train_gt_paths, test_img_paths, test_gt_paths = [], [], [], []

        source_folder = os.path.join(self.source, "mvtec", class_name)

        # Separate data into train and test
        test_folder = os.path.join(source_folder, "test")
        gt_folder = os.path.join(source_folder, "ground_truth")
        anomaly_types = sorted(os.listdir(test_folder))

        for anomaly in anomaly_types:
            file_names = sorted(os.listdir(os.path.join(test_folder, anomaly)))
            this_img_paths = [os.path.join(test_folder, anomaly, name) for name in file_names]
            if anomaly != "good":
                this_gt_paths = [os.path.join(gt_folder, anomaly, self.map_to_mask_name(name)) for name in file_names]
                test_img_paths.extend(this_img_paths)
                test_gt_paths.extend(this_gt_paths)
            else:
                # All good samples go to train initially
                test_img_paths.extend(this_img_paths)
                test_gt_paths.extend([None for _ in range(len(this_img_paths))])

        train_folder = os.path.join(source_folder, "train")
        condition_type = os.listdir(train_folder)[0]
        assert condition_type == "good"

        file_names = sorted(os.listdir(os.path.join(train_folder, condition_type)))
        this_img_paths = [os.path.join(train_folder, condition_type, name) for name in file_names]
        # number of samples.
        train_img_paths.extend(this_img_paths)
        train_gt_paths.extend([None for _ in range(len(this_img_paths))])

        return train_img_paths, train_gt_paths, test_img_paths, test_gt_paths


def show_warning_with_confirmation(message):
    while True:
        # Display the warning message
        print("Warning:", message)

        # Prompt the user for input
        choice = input("Do you want to continue? (Y/N): ").strip().lower()

        if choice.lower() == 'y':
            # If the user chooses 'yes', return True to indicate proceeding
            return True
        elif choice.lower() == 'n':
            # If the user chooses 'no', return False to indicate not proceeding
            return False
        else:
            # If the user enters an invalid choice, display an error message and prompt again
            print("Invalid choice. Please enter 'y' or 'n'.")


if __name__ == "__main__":
    source = os.path.join(Path.home(), "Documents/path/to/")
    mvtec_solver = MVtecSolver(source=source, out_folder="mvtec_zero_shot")
    for class_name in CLASSNAMES:
        mvtec_solver.run(class_name)
