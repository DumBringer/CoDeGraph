import os
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import auc, roc_auc_score, average_precision_score, precision_recall_curve
from skimage import measure
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import loco, mvtec, visa
from models.modules.RsCIN import RsCIN


def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    """
    :param masks:
    :param amaps:
    :param max_step:
    :param expect_fpr:
    :return: pro scores or Per-Region Overlap scores
    """

    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / max_step
    pros, fprs, ths = [], [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th], binary_amaps[amaps > th] = 0, 1
        pro = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                pro.append(tp_pixels / region.area)
        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()
        pros.append(np.array(pro).mean())
        fprs.append(fpr)
        ths.append(th)
    pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
    idxes = fprs < expect_fpr
    fprs = fprs[idxes]
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    pro_auc = auc(fprs, pros[idxes])
    return pro_auc


def compute_metrics(gt_img, pr_img, gt_pix, pr_pix):
    # classification
    if gt_img.sum() == 0 or gt_img.sum() == gt_img.shape[0]:
        auroc_sp, f1_sp, ap_sp, recall_sp = 0, 0, 0, 0
    else:
        auroc_sp = roc_auc_score(gt_img, pr_img)
        ap_sp = average_precision_score(gt_img, pr_img)
        precisions, recalls, thresholds = precision_recall_curve(gt_img, pr_img)
        f1_scores = (2 * precisions * recalls) / (precisions + recalls)
        f1_sp = np.max(f1_scores[np.isfinite(f1_scores)])
        # Find the recall at the threshold that gives the best F1 score
        best_f1_idx = np.argmax(f1_scores[np.isfinite(f1_scores)])
        recall_sp = recalls[best_f1_idx]
    
    # segmentation
    auroc_px = roc_auc_score(gt_pix.ravel(), pr_pix.ravel())
    ap_px = average_precision_score(gt_pix.ravel(), pr_pix.ravel())
    precisions, recalls, thresholds = precision_recall_curve(gt_pix.ravel(), pr_pix.ravel())
    f1_scores = (2 * precisions * recalls) / (precisions + recalls)
    f1_px = np.max(f1_scores[np.isfinite(f1_scores)])
    # Find the recall at the threshold that gives the best F1 score
    best_f1_idx = np.argmax(f1_scores[np.isfinite(f1_scores)])
    recall_px = precisions[best_f1_idx]
    aupro = cal_pro_score(gt_pix.squeeze(), pr_pix.squeeze())

    image_metrics = [auroc_sp, f1_sp, ap_sp, recall_sp]
    pixel_metrics = [auroc_px, f1_px, ap_px, recall_px, aupro]
    
    return image_metrics, pixel_metrics


def compute_image_metrics(gt_img, pr_img):
    """
    Compute image-level metrics for anomaly detection.
    
    Args:
        gt_img: Ground truth image-level labels (1 for normal, 0 for anomaly)
        pr_img: Predicted image-level anomaly scores
        
    Returns:
        List containing [auroc, f1, ap, recall]
    """
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
    import numpy as np
    
    # If all samples are of the same class, metrics are undefined
    if gt_img.sum() == 0 or gt_img.sum() == gt_img.shape[0]:
        auroc_sp, f1_sp, ap_sp, recall_sp = 0, 0, 0, 0
    else:
        # Compute AUROC
        auroc_sp = roc_auc_score(gt_img, pr_img)
        
        # Compute Average Precision
        ap_sp = average_precision_score(gt_img, pr_img)
        
        # Compute F1 score and recall at optimal threshold
        precisions, recalls, thresholds = precision_recall_curve(gt_img, pr_img)
        f1_scores = (2 * precisions * recalls) / (precisions + recalls)
        f1_sp = np.max(f1_scores[np.isfinite(f1_scores)])
        
        # Find the recall at the threshold that gives the best F1 score
        best_f1_idx = np.argmax(f1_scores[np.isfinite(f1_scores)])
        recall_sp = recalls[best_f1_idx]
    
    return [auroc_sp, f1_sp, ap_sp, recall_sp]


def get_per_ap(folder_name, class_name):
    """
    Args:
        folder_name: name of custom folder
        class_name: name of object

    Returns:

    """
    folder = os.path.join(Path.home(), f"Documents/path/to/{folder_name}/{class_name}/gt/train")
    file_names = os.listdir(folder)

    abnormal_pixels = 0
    total_pixels = 0

    for name in file_names:
        file_path = os.path.join(folder, name)
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        abnormal_pixels += img.sum() / 255
        total_pixels += img.shape[0] * img.shape[1]

    return float(abnormal_pixels / total_pixels)


def get_eval_metrics_with_rscin(
    msm_scores,
    gt_img,
    image_size,
    pixel_metrics,
    cls_tokens=None,
    dataset_name=None,
    verbose=True
):
    """Evaluate metrics with option to apply RsCIN for improved image-level detection."""
    import torch.nn.functional as F

    # Ensure msm_scores is a torch tensor
    if not isinstance(msm_scores, torch.Tensor):
        msm_scores = torch.tensor(msm_scores)

    num_samples = msm_scores.shape[0]
    # Resize scores to match image size
    processed_msm_scores = F.interpolate(
        msm_scores.view(num_samples, 1, 37, 37),
        size=image_size,
        mode="bilinear",
        align_corners=True,
    )
    processed_msm_scores = processed_msm_scores.squeeze().cpu().numpy()

    # Prepare image-level scores (max anomaly score per image)
    pr_img = processed_msm_scores.reshape(num_samples, -1).max(axis=-1)

    # Determine appropriate k_values based on dataset
    if dataset_name == 'visa':
        k_values = [1, 8, 9]
    else:  # Default for other datasets including mvtec_ad
        k_values = [1, 2, 3]

    # Apply RsCIN to improve image-level scores
    pr_img = RsCIN(pr_img, cls_tokens, k_list=k_values)

    # Prepare data format
    gt_img = np.array(gt_img).squeeze()

    # For image metrics, always compute them
    image_metrics = compute_image_metrics(gt_img=gt_img, pr_img=pr_img)

    if verbose:
        method_name = "RsCIN"
        print(f"\n{method_name} Evaluation:")
        print(
            f"Image-level - AUROC: {image_metrics[0]:.4f}, F1: {image_metrics[1]:.4f}, AP: {image_metrics[2]:.4f}, "
            f"Recall: {image_metrics[3]:.4f}"
        )
        print(
            f"Pixel-level - AUROC: {pixel_metrics[0]:.4f}, F1: {pixel_metrics[1]:.4f}, "
            f"AP: {pixel_metrics[2]:.4f}, Recall: {pixel_metrics[3]:.4f}, AUPRO: {pixel_metrics[4]:.4f}"
        )

    metrics_dict = {
        "image": {
            "auroc": float(image_metrics[0]),
            "f1": float(image_metrics[1]),
            "ap": float(image_metrics[2]),
            "recall": float(image_metrics[3]),
        },
        "pixel": {
            "auroc": float(pixel_metrics[0]),
            "f1": float(pixel_metrics[1]),
            "ap": float(pixel_metrics[2]),
            "recall": float(pixel_metrics[3]),
            "aupro": float(pixel_metrics[4]),
        },
    }

    return metrics_dict


def get_eval_metrics(msm_scores, gt_img, gt_pix, image_size, verbose=True):
    # Assuming dataset_classes and backbone_name are provided or can be derived
    if not isinstance(msm_scores, torch.Tensor):
        msm_scores = torch.tensor(msm_scores)

    num_samples = msm_scores.shape[0]
    # If the score's shape is not (num_samples, 1, 37, 37), resize it using bilinear interpolation
    processed_msm_scores = F.interpolate(
        msm_scores.view(num_samples, 1, 37, 37),
        size=image_size,
        mode="bilinear",
        align_corners=True,
    )
    processed_msm_scores = processed_msm_scores.squeeze().cpu().numpy()

    # Prepare image-level scores (max anomaly score per image)
    pr_img = processed_msm_scores.reshape(num_samples, -1).max(axis=-1)

    # Prepare data format and size
    gt_img = np.array(gt_img).squeeze()

    # Compute metrics
    image_metrics, pixel_metrics = compute_metrics(
        gt_img=gt_img, pr_img=pr_img, gt_pix=gt_pix, pr_pix=processed_msm_scores
    )

    if verbose:
        method_name = "Standard"
        print(f"\n{method_name} Evaluation:")
        print(
            f"Image-level - AUROC: {image_metrics[0]:.4f}, F1: {image_metrics[1]:.4f}, AP: {image_metrics[2]:.4f}, "
            f"Recall: {image_metrics[3]:.4f}"
        )
        print(
            f"Pixel-level - AUROC: {pixel_metrics[0]:.4f}, F1: {pixel_metrics[1]:.4f}, "
            f"AP: {pixel_metrics[2]:.4f}, Recall: {pixel_metrics[3]:.4f}, AUPRO: {pixel_metrics[4]:.4f}"
        )

    metrics_dict = {
        "image": {
            "auroc": float(image_metrics[0]),
            "f1": float(image_metrics[1]),
            "ap": float(image_metrics[2]),
            "recall": float(image_metrics[3]),
        },
        "pixel": {
            "auroc": float(pixel_metrics[0]),
            "f1": float(pixel_metrics[1]),
            "ap": float(pixel_metrics[2]),
            "recall": float(pixel_metrics[3]),
            "aupro": float(pixel_metrics[4]),
        },
    }

    return metrics_dict


def get_dataloader(dataset_name, data_folder, class_name, image_size):
    if dataset_name == "mvtec_ad":
        dataset = mvtec.MVTecDataset(
            source=os.path.join(Path.home(), f"Documents/path/to/{data_folder}"),
            class_name=class_name,
            split=mvtec.DatasetSplit.TEST,
            imagesize=image_size,
            clip_transformer=None,
        )
    elif dataset_name == "visa":
        # Implement VISA dataset handling (assuming similar structure)
        dataset = visa.VisADataset(
            source=os.path.join(Path.home(), f"Documents/path/to/{data_folder}"),
            class_name=class_name,
            split=visa.DatasetSplit.TEST,
            imagesize=image_size,
            clip_transformer=None,
        )
    elif dataset_name == "loco":
        dataset = loco.LocoDataset(
            source=os.path.join(Path.home(), f"Documents/path/to/{data_folder}"),
            class_name=class_name,
            split=loco.DatasetSplit.TEST,
            imagesize=image_size,
            clip_transformer=None,
        )
    elif dataset_name == "custom":
        dataset = mvtec.MVTecDataset(
            source=os.path.join(Path.home(), f"Documents/path/to/{data_folder}"),
            class_name=class_name,
            split=mvtec.DatasetSplit.TEST,
            imagesize=image_size,
            clip_transformer=None,
        )
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")

    dataloader = DataLoader(dataset, shuffle=False)
    return dataloader


def get_gt_data(dataloader, image_size):
    """
    This get_gt map gt mask to the config.image_size for evaluation
    """
    # Initialize arrays for ground truth masks and image-level scores
    num_samples = len(dataloader.dataset)
    gt_pix = np.empty((num_samples, image_size, image_size))
    gt_img = []

    # Collect and resize ground truth masks
    for sample in tqdm(dataloader, desc="Processing Ground-Truth Masks"):
        idx = sample["index"].item()

        # Load mask using cv2 from the file path provided by the dataset
        mask_path = sample["gt_path"][0]
        original_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if original_mask is None:
            raise FileNotFoundError(f"Mask file not found at {mask_path}")

        # Resize ground truth mask to the specified image size
        if original_mask.shape != (image_size, image_size):
            original_mask = cv2.resize(
                original_mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST
            )

        original_mask = np.where(original_mask > 0, 1.0, 0.0)
        gt_pix[idx] = original_mask

        # Collect ground truth image-level scores
        gt_img.append(sample["is_anomaly"].numpy())

    # Convert gt_img to a numpy array and squeeze it
    gt_img = np.array(gt_img).squeeze()

    return gt_pix, gt_img
