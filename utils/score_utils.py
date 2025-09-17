import torch
import torch.nn.functional as F
from configs import CNST_PATCHES_PER_IMAGE as PATCHES_PER_IMAGE


def anomaly_score_calculator(
    layers_patch_dis: torch.Tensor,
    layers_global_patch_idx: torch.Tensor,
    exclude_nodes: set = set(),
    exclude_patches: set = set(),
    top_k: int = None
) -> torch.Tensor:
    """
    Anomaly scores function that has the option to exlucde patches/images from the base set B.

    Args:
        layers_patch_dis: Patch distances tensor [layers, images, patches, neighbors]
        layers_global_patch_idx: Global patch indices tensor [layers, images, patches, neighbors]
        exclude_nodes: Set of node indices to exclude from calculation (optional)
        exclude_patches: Set of specific patch indices to exclude (optional)
        top_k: Number of nearest neighbors to consider

    Returns:
        torch.Tensor: Anomaly scores (either per image or per patch depending on return_patch_scores)
    """
    device = layers_patch_dis.device

    # Initialize exclusion mask
    exclusion_mask = torch.zeros_like(layers_global_patch_idx, dtype=torch.bool)

    # Add node-level exclusions if provided
    if exclude_nodes and len(exclude_nodes) > 0:
        node_exclusion_mask = torch.isin(
            layers_global_patch_idx // PATCHES_PER_IMAGE,
            torch.tensor(list(exclude_nodes), device=device),
        )
        exclusion_mask = exclusion_mask | node_exclusion_mask

    # Add patch-level exclusions if provided
    if exclude_patches and len(exclude_patches) > 0:
        patch_exclusion_mask = torch.isin(
            layers_global_patch_idx,
            torch.tensor(list(exclude_patches), device=device),
        )
        exclusion_mask = exclusion_mask | patch_exclusion_mask

    # Calculate scores using excluded patches/nodes
    valid_mask = ~exclusion_mask

    # Use cumulative sum to efficiently find the top_k valid distances
    cumsum_valid = torch.cumsum(valid_mask, dim=-1)
    valid_topk_mask = (cumsum_valid <= top_k) & valid_mask

    # Apply mask and calculate means
    masked_distances = torch.where(valid_topk_mask, layers_patch_dis, torch.nan)
    patch_scores = torch.nanmean(masked_distances, dim=-1)  # Mean across neighbors

    return torch.mean(patch_scores, dim=0)  # Mean across layers


def build_excluded_patches(
    layers_patch_dis, layers_global_patch_idx, candidate_communities, top_k, use_filtering=True
):
    """
    Optimized version: Identify patches from suspicious communities that show
    significant changes when their communities are excluded.
    When use_filtering is False, set threshold = 0 so that all patches in candidate communities are excluded.
    This function is used for targeted patches filtering.
    
    Returns:
        set: Set of patch indices to exclude from final calculation
    """
    if not candidate_communities:
        return set()

    num_images = layers_patch_dis.shape[1]
    num_patches = PATCHES_PER_IMAGE
    device = layers_patch_dis.device
    patches_to_exclude = set()

    # If no filtering is used, simply add all patches in candidate communities
    if not use_filtering:
        for community in candidate_communities:
            # Create community mask for fast operations
            community_mask = torch.zeros(num_images, dtype=torch.bool, device=device)
            community_mask[list(community)] = True
            global_indices = torch.arange(num_images * num_patches, device=device).view(num_images, num_patches)
            community_patch_mask = community_mask.unsqueeze(1).expand(-1, num_patches)
            selected = global_indices[community_patch_mask]
            patches_to_exclude.update(selected.cpu().numpy().tolist())
        print(f"Total patches excluded (no filtering): {len(patches_to_exclude)}")
        return patches_to_exclude

    # Calculate base scores (no exclusions) once and reuse
    scores_with = anomaly_score_calculator(
        layers_patch_dis,
        layers_global_patch_idx,
        exclude_nodes=set(),
        exclude_patches=None,
        top_k=top_k
    )

    # Reshape to [layers, images, patches]
    scores_with = scores_with.view(-1, num_images, num_patches)

    print(f"\n--- Patch Filtering Process for {len(candidate_communities)} communities ---")

    # Process each community
    for i, community in enumerate(candidate_communities):
        community_set = set(community)

        # Create community mask for fast operations
        community_mask = torch.zeros(num_images, dtype=torch.bool, device=device)
        community_mask[list(community)] = True

        # Calculate scores without the community
        scores_without = anomaly_score_calculator(
            layers_patch_dis,
            layers_global_patch_idx,
            exclude_nodes=community_set,
            exclude_patches=None,
            top_k=top_k
        )

        # Reshape to match previous shape
        scores_without = scores_without.view(-1, num_images, num_patches)

        # Average across layers
        avg_scores_with = scores_with.mean(dim=0)  # [images, patches]
        avg_scores_without = scores_without.mean(dim=0)  # [images, patches]

        # Create ratio tensor with vectorized operations
        valid_scores = avg_scores_with > 0
        score_ratios = torch.ones_like(avg_scores_with)
        score_ratios[valid_scores] = (
            avg_scores_without[valid_scores] / avg_scores_with[valid_scores]
        )

        # Separate community and non-community ratios
        community_patch_mask = community_mask.unsqueeze(1).expand(-1, num_patches)
        community_ratios = score_ratios[community_patch_mask]
        non_community_ratios = score_ratios[~community_patch_mask]

        # Calculate threshold using quantile of non-community ratios
        threshold = 1 + 2*(torch.quantile(non_community_ratios, 0.99) - 1) 

        # Identify significant patches in community
        significant_change_mask = community_ratios > threshold

        # Get the global indices of significant patches
        global_indices = torch.arange(num_images * num_patches, device=device).view(
            num_images, num_patches
        )
        significant_patch_indices = global_indices[community_patch_mask][
            significant_change_mask
        ]

        # Track statistics

        num_significant = significant_change_mask.sum().item()
        total_community_patches = community_patch_mask.sum().item()
    
        print(
            f"Patches to be excluded from communitiy #{i}: {num_significant}/{total_community_patches} "
            f"({num_significant/total_community_patches:.2%})"
        )

        # Add to exclusion set
        patches_to_exclude.update(significant_patch_indices.cpu().numpy().tolist())

    print(f"Total patches excluded from final calculation: {len(patches_to_exclude)}")
    return patches_to_exclude


def interpolate_scores(
        score: torch.Tensor,
        method: str = 'window'
) -> torch.Tensor:
    """
    Interpolate MSM scores for patches not selected in the masks.
    """
    interpolated_scores = score.clone()

    if method == "window":

        def fill_missing_pixels_fast(mask, window_size=3):
            """
            Fill missing pixels (zeros) in a mask using window averaging.

            Args:
                mask: torch.Tensor of size (p, p) on GPU with missing values as zeros
                window_size: Size of the window for averaging (odd number)

            Returns:
                torch.Tensor with filled values
            """
            # Ensure the mask is on GPU
            if not mask.is_cuda:
                mask = mask.cuda()

            # Create a binary mask of missing pixels
            missing_pixels = (mask == 0).float()
            valid_pixels = (mask != 0).float()

            # Pad the mask for window operations
            pad_size = window_size // 2
            padded_mask = F.pad(mask.unsqueeze(0).unsqueeze(0),
                                (pad_size, pad_size, pad_size, pad_size),
                                mode='reflect')

            # Create unfold view for window operations
            windows = F.unfold(padded_mask,
                               kernel_size=(window_size, window_size),
                               padding=0)

            # Reshape windows for easier processing
            windows = windows.squeeze(0).T.reshape(-1, window_size, window_size)

            # Create corresponding windows for valid pixels
            padded_valid = F.pad(valid_pixels.unsqueeze(0).unsqueeze(0),
                                 (pad_size, pad_size, pad_size, pad_size),
                                 mode='reflect')
            valid_windows = F.unfold(padded_valid,
                                     kernel_size=(window_size, window_size),
                                     padding=0)
            valid_windows = valid_windows.squeeze(0).T.reshape(-1, window_size, window_size)

            # Calculate window averages (excluding missing pixels)
            window_sums = (windows * valid_windows).sum(dim=(1, 2))
            valid_counts = valid_windows.sum(dim=(1, 2))
            valid_counts = torch.where(valid_counts == 0, torch.ones_like(valid_counts), valid_counts)
            window_averages = window_sums / valid_counts

            # Reshape back to original size
            filled_values = window_averages.reshape(mask.shape)

            # Only replace missing pixels
            result = torch.where(missing_pixels == 1, filled_values, mask)

            return result

        score = score.reshape(-1, 37, 37).squeeze()
        interpolated_scores = fill_missing_pixels_fast(mask=score, window_size=5).unsqueeze(0).reshape(-1, 1369)

    else:
        ValueError(f"Currently, {method} is not supported")

    return interpolated_scores
