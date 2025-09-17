"""
Generate zero-shot test datasets for MVTec LOCO dataset
- Creates two datasets: one for logical anomalies and one for structural anomalies
- Handles multiple ground truth masks per image
"""
import os
import random
import cv2
import numpy as np
from pathlib import Path
import shutil
import glob

# MVTec LOCO class names
CLASSNAMES = [   
    "pushpins",
]


class MVtecLocoSolver(object):
    def __init__(
            self,
            source,
            out_folder_logical="mvtec_loco_logical",
            out_folder_structural="mvtec_loco_structural",
            k_shots=None,
            seed=58939
    ):
        self.source = source
        self.k_shots = k_shots
        self.out_folder_logical = out_folder_logical
        self.out_folder_structural = out_folder_structural
        self.seed = seed

    def save_images(self, img_paths, gt_paths, class_name, split, anomaly_type=None):
        # Determine which output folder to use based on anomaly type
        out_folder = self.out_folder_logical if anomaly_type == "logical" else self.out_folder_structural
        
        if os.path.exists(os.path.join(self.source, out_folder, class_name, split)):
            proceed = show_warning_with_confirmation(f"This will delete the folder {out_folder}/{class_name}.")
            if proceed:
                shutil.rmtree(os.path.join(self.source, out_folder, class_name))
                os.makedirs(os.path.join(self.source, out_folder, class_name, split))
                os.makedirs(os.path.join(self.source, out_folder, class_name, "gt", split))
            else:
                raise FileExistsError("Folder already exists.")
        else:
            os.makedirs(os.path.join(self.source, out_folder, class_name, split), exist_ok=True)
            os.makedirs(os.path.join(self.source, out_folder, class_name, "gt", split), exist_ok=True)

        for img_path, gt_mask_dir in zip(img_paths, gt_paths):
            img = cv2.imread(img_path)
            cv2.imwrite(os.path.join(self.source, out_folder, class_name,
                                     split, self.custom_name(img_path)), img)
            
            if gt_mask_dir is None:
                # Create empty mask for normal samples
                gt = np.zeros((img.shape[0], img.shape[1])).astype(np.uint8)
            else:
                # Combine multiple masks if they exist
                gt = self.combine_masks(gt_mask_dir, img.shape[:2])

            cv2.imwrite(os.path.join(self.source, out_folder, class_name,
                                     "gt", split, self.custom_name(img_path)), gt)

    def combine_masks(self, mask_dir, img_shape):
        """Combine multiple mask files into a single binary mask"""
        mask_files = glob.glob(os.path.join(mask_dir, "*.png"))
        
        if not mask_files:
            # If no mask files found, return an empty mask
            return np.zeros(img_shape, dtype=np.uint8)
        
        # Initialize with zeros
        combined_mask = np.zeros(img_shape, dtype=np.uint8)
        
        # Read and combine all masks with logical OR
        for mask_file in mask_files:
            mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
            # Make sure the mask is binary (0 or 255)
            mask = (mask > 0).astype(np.uint8) * 255
            combined_mask = cv2.bitwise_or(combined_mask, mask)
            
        return combined_mask

    def run(self, class_name):
        # Get paths for logical and structural anomalies along with normal samples
        k_shot_img_paths, k_shot_gt_paths, test_normal_img_paths, test_normal_gt_paths, \
            test_logical_img_paths, test_logical_gt_paths, test_structural_img_paths, \
            test_structural_gt_paths = self.get_paths(class_name)

        # Create the logical anomalies dataset (normal + logical anomalies)
        logical_test_imgs = test_normal_img_paths + test_logical_img_paths
        logical_test_gts = test_normal_gt_paths + test_logical_gt_paths
        self.save_images(logical_test_imgs, logical_test_gts, class_name, "test", "logical")

        # Create the structural anomalies dataset (normal + structural anomalies)
        structural_test_imgs = test_normal_img_paths + test_structural_img_paths
        structural_test_gts = test_normal_gt_paths + test_structural_gt_paths
        self.save_images(structural_test_imgs, structural_test_gts, class_name, "test", "structural")

        # Handle k-shot samples if specified
        if self.k_shots is not None and self.k_shots > 0:
            self.save_images(k_shot_img_paths, k_shot_gt_paths, class_name, "k_shot", "logical")
            self.save_images(k_shot_img_paths, k_shot_gt_paths, class_name, "k_shot", "structural")

    @staticmethod
    def custom_name(path: str):
        # Extract the anomaly type and file name from the path
        path_parts = path.split("/")
        for i, part in enumerate(path_parts):
            if part in ["test", "train"]:
                anomaly = path_parts[i+1]
                file_name = path_parts[-1]
                return anomaly + "_" + file_name
        return path_parts[-1]  # Fallback to just the filename

    def get_paths(self, class_name):
        random.seed(self.seed)
        k_shot_img_paths, k_shot_gt_paths = [], []
        test_normal_img_paths, test_normal_gt_paths = [], []
        test_logical_img_paths, test_logical_gt_paths = [], []
        test_structural_img_paths, test_structural_gt_paths = [], []

        source_folder = os.path.join(self.source, class_name)

        # Process test data
        test_folder = os.path.join(source_folder, "test")
        gt_folder = os.path.join(source_folder, "ground_truth")
        
        # Get anomaly types: typically 'good', 'logical_anomaly', and 'structural_anomaly'
        anomaly_types = sorted(os.listdir(test_folder))

        for anomaly in anomaly_types:
            anomaly_path = os.path.join(test_folder, anomaly)
            if not os.path.isdir(anomaly_path):
                continue
                
            file_names = sorted(os.listdir(anomaly_path))
            this_img_paths = [os.path.join(test_folder, anomaly, name) for name in file_names]
            
            if anomaly == "good":
                # Process normal (good) samples
                test_normal_img_paths.extend(this_img_paths)
                test_normal_gt_paths.extend([None for _ in range(len(this_img_paths))])
            else:
                # For anomalous samples, we need to get the directories containing mask files
                if "logical" in anomaly.lower():
                    # For logical anomalies
                    for img_path in this_img_paths:
                        # Get the base name without extension
                        base_name = os.path.basename(img_path).split('.')[0]
                        # Path to the directory containing masks for this image
                        mask_dir = os.path.join(gt_folder, anomaly, base_name)
                        test_logical_img_paths.append(img_path)
                        test_logical_gt_paths.append(mask_dir)
                elif "structural" in anomaly.lower():
                    # For structural anomalies
                    for img_path in this_img_paths:
                        base_name = os.path.basename(img_path).split('.')[0]
                        mask_dir = os.path.join(gt_folder, anomaly, base_name)
                        test_structural_img_paths.append(img_path)
                        test_structural_gt_paths.append(mask_dir)

        # Handle k_shots logic if needed
        if self.k_shots is not None and self.k_shots > 0:
            random.seed(self.seed)
            train_folder = os.path.join(source_folder, "train")
            
            if os.path.exists(os.path.join(train_folder, "good")):
                # If train has specific 'good' folder
                file_names = sorted(os.listdir(os.path.join(train_folder, "good")))
                this_img_paths = [os.path.join(train_folder, "good", name) for name in file_names]
            else:
                # If all train samples are good (no subfolder structure)
                file_names = sorted(os.listdir(train_folder))
                this_img_paths = [os.path.join(train_folder, name) for name in file_names]
                
            random.shuffle(this_img_paths)
            this_img_paths = this_img_paths[:self.k_shots]
            k_shot_img_paths.extend(this_img_paths)
            k_shot_gt_paths.extend([None for _ in range(len(this_img_paths))])

        return (k_shot_img_paths, k_shot_gt_paths, 
                test_normal_img_paths, test_normal_gt_paths,
                test_logical_img_paths, test_logical_gt_paths,
                test_structural_img_paths, test_structural_gt_paths)


def show_warning_with_confirmation(message):
    while True:
        print("Warning:", message)
        choice = input("Do you want to continue? (Y/N): ").strip().lower()
        if choice.lower() == 'y':
            return True
        elif choice.lower() == 'n':
            return False
        else:
            print("Invalid choice. Please enter 'y' or 'n'.")


if __name__ == "__main__":
    source = os.path.join(Path.home(), "Downloads")
    mvtec_loco_solver = MVtecLocoSolver(
        source=source, 
        out_folder_logical="loco_logical_1", 
        out_folder_structural="loco_structural_1", 
        k_shots=10
    )
    
    for class_name in CLASSNAMES:
        print(f"Processing {class_name}...")
        mvtec_loco_solver.run(class_name)
