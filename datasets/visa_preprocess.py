"""
Create visa_zero_shot dataset with only test images for each class
"""
import os
import json
from pathlib import Path
import cv2
import numpy as np


class VisaZeroShotCreator:
    CLSNAMES = [
        'candle', 'capsules', 'cashew', 'chewinggum', 'fryum',
        'macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3',
        'pcb4', 'pipe_fryum',
    ]

    def __init__(self, source, output_folder="visa_zero_shot"):
        self.source = source
        self.output_folder = output_folder
        self.meta_path = os.path.join(source, "meta.json")
        
        # Create output directory if it doesn't exist
        if not os.path.exists(os.path.join(source, output_folder)):
            os.makedirs(os.path.join(source, output_folder))

    def create_custom_name(self, img_path):
        """Create a custom name based on the original path"""
        # Extract the base filename
        filename = os.path.basename(img_path)
        # Get parent directory name (anomaly type if exists)
        parts = img_path.split('/')
        for part in reversed(parts):
            if part not in [filename, "test", "train"]:
                anomaly_type = part
                return f"{anomaly_type}_{filename}"
        # If no anomaly type found
        return filename

    def save_images(self, img_data, class_name):
        """Save images and masks to the output folder"""
        # Create directories for this class
        class_dir = os.path.join(self.source, self.output_folder, class_name)
        test_dir = os.path.join(class_dir, "test")
        gt_test_dir = os.path.join(class_dir, "gt", "test")
        
        # Create directories if they don't exist
        os.makedirs(test_dir, exist_ok=True)
        os.makedirs(gt_test_dir, exist_ok=True)
        
        # Process each image in the test set
        for item in img_data:
            img_path = os.path.join(self.source, item['img_path'])
            mask_path = os.path.join(self.source, item['mask_path']) if item['mask_path'] else None
            
            # Create custom filename
            custom_name = self.create_custom_name(img_path)
            
            # Copy/convert image
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not read image {img_path}")
                continue
            
            out_img_path = os.path.join(test_dir, custom_name)
            cv2.imwrite(out_img_path, img)
            
            # Create or normalize mask
            out_mask_path = os.path.join(gt_test_dir, custom_name)
            if mask_path and os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    # Convert mask from 0-1 to 0-255 range
                    # First check if it's already in 0-255 range
                    max_val = np.max(mask)
                    if max_val == 1:
                        # If mask values are 0/1, convert to 0/255
                        mask = (mask > 0).astype(np.uint8) * 255
                    elif 1 < max_val < 255:
                        # If mask values are in a different range, normalize to 0-255
                        mask = ((mask / max_val) * 255).astype(np.uint8)
                    cv2.imwrite(out_mask_path, mask)
                else:
                    print(f"Warning: Could not read mask {mask_path}")
                    # Create an empty mask
                    mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
                    cv2.imwrite(out_mask_path, mask)
            else:
                # Create an empty mask for normal images
                mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
                cv2.imwrite(out_mask_path, mask)
                
    def run(self):
        """Process all classes and create the zero-shot dataset"""
        # Load metadata
        with open(self.meta_path, 'r') as f:
            meta_data = json.load(f)
            
        # Extract and process test data for each class
        for class_name in self.CLSNAMES:
            if class_name in meta_data['test']:
                print(f"Processing {class_name}...")
                test_data = meta_data['test'][class_name]
                self.save_images(test_data, class_name)
            else:
                print(f"Warning: Class {class_name} not found in test data")
        
        print(f"Visa zero-shot dataset created at {os.path.join(self.source, self.output_folder)}")


if __name__ == "__main__":
    source = os.path.join(Path.home(), "Documents/path/to/visa")
    creator = VisaZeroShotCreator(source=source)
    creator.run()
