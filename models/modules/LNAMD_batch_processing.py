import math
import torch
from typing import List, Tuple


class PatchMaker:
    def __init__(self, patchsize, stride=None):
        self.patchsize = patchsize
        self.stride = stride
        self.padding = int((patchsize - 1) / 2)

    @torch.no_grad()
    def patchify(self, features: torch.Tensor, return_spatial_info: bool = False) -> Tuple[torch.Tensor, List[int]]:
        # Pre-compute unfolder once during initialization
        if not hasattr(self, 'unfolder'):
            self.unfolder = torch.nn.Unfold(
                kernel_size=self.patchsize,
                stride=self.stride,
                padding=self.padding,
                dilation=1
            )

        # Use unfold operation directly on batched input
        unfolded_features = self.unfolder(features)

        # Calculate patches info
        h, w = features.shape[-2:]
        n_patches_h = (h + 2 * self.padding - (self.patchsize - 1) - 1) // self.stride + 1
        n_patches_w = (w + 2 * self.padding - (self.patchsize - 1) - 1) // self.stride + 1

        # Reshape in one operation
        unfolded_features = unfolded_features.reshape(
            features.shape[0],  # batch
            features.shape[1],  # channels
            self.patchsize,
            self.patchsize,
            -1
        ).permute(0, 4, 1, 2, 3)

        if return_spatial_info:
            return unfolded_features, [int(n_patches_h), int(n_patches_w)]
        return unfolded_features


class MeanMapper(torch.nn.Module):
    def __init__(self, preprocessing_dim: int):
        super().__init__()
        self.preprocessing_dim = preprocessing_dim
        self.pool = torch.nn.AdaptiveAvgPool1d(preprocessing_dim)

    @torch.no_grad()
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Reshape and pool in one operation
        return self.pool(features.reshape(features.shape[0], 1, -1)).squeeze(1)


class LNAMD:
    def __init__(self, device, feature_dim=1024, feature_layer=[1, 2, 3, 4], r=3, patchstride=1):
        super(LNAMD, self).__init__()
        self.device = device
        self.patch_maker = PatchMaker(r, stride=patchstride)
        self.MeanMapper = MeanMapper(feature_dim)
        self.feature_layers = feature_layer

    def process_batch(self, batch_features: List[torch.Tensor]) -> torch.Tensor:
        """Process a single batch of features."""
        batch_outputs = []

        for layer_idx in range(len(batch_features)):
            # Remove cls token and reshape
            feature = batch_features[layer_idx][:, 1:, :]  # [batch_size, 64, hidden_dim]
            size = int(math.sqrt(feature.shape[1]))
            feature = feature.reshape(feature.shape[0], size, size, feature.shape[2])
            feature = feature.permute(0, 3, 1, 2)  # [batch_size, hidden_dim, size, size]

            # Layer normalization
            feature = torch.nn.LayerNorm([feature.shape[1], feature.shape[2],
                                          feature.shape[3]]).to(self.device)(feature)

            # Patchify
            patches, number_of_total_patches = self.patch_maker.patchify(feature, return_spatial_info=True)
            total_patches = patches.shape[1]

            # Reshape patches
            patches = patches.reshape(-1, *patches.shape[-3:])  # [batch_size * total_patches, hidden_dim, r, r]

            # Mean mapping
            patches = self.MeanMapper(patches)  # [batch_size * total_patches, feature_dim]

            # Reshape to match original format
            patches = patches.reshape(feature.shape[0], total_patches, -1)  # [batch_size, total_patches, feature_dim]
            batch_outputs.append(patches)

        # Stack along patches dimension (dim=2 as specified)
        return torch.stack(batch_outputs, dim=2)  # [batch_size, total_patches, n_layers, feature_dim]

    def embed(self, features: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Process features in batches to avoid memory issues."""
        total_samples = features[0].shape[0]
        processed_features = []

        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)

            # Extract batch for each layer
            batch_features = [
                layer_features[start_idx:end_idx].to(self.device) for layer_features in features
            ]

            # Process batch
            with torch.no_grad(), torch.amp.autocast('cuda'):
                batch_output = self.process_batch(batch_features)
                batch_output = batch_output.to(dtype=torch.float16)
                processed_features.append(batch_output.cpu())

        # Concatenate all batches
        return torch.cat(processed_features, dim=0).detach().cpu()
