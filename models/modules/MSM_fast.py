import torch
import numpy as np
from tqdm import tqdm
from typing import List, Tuple, Optional
from utils.common import FaissNN
from models.modules.LNAMD_batch_processing import LNAMD


INTERNAL_AVERAGE_PARAM = 0.3
TOP_NN_PARAM = 1.


class ChunkedMSMProcessor:
    def __init__(
            self,
            configs,
            device: Optional[torch.device] = None
    ):
        self.configs = configs
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.feature_layers = [la + 1 for la in configs.models.feature_layers]
        self.receptive_field_sizes = configs.models.r_list

    def process_dataset(
            self,
            pretrained_model: torch.nn.Module,
            dataloader: torch.utils.data.DataLoader,
            num_chunks: int = 4
    ) -> np.ndarray:
        """
        Process dataset in chunks to compute MSM scores.
        """
        final_msm_scores = {}
        current_chunk_features = []
        current_chunk_patches = []
        current_chunk_indices = []
        chunk_count = 0

        total_samples = len(dataloader.dataset)

        # Calculate balanced chunk sizes
        base_chunk_size = total_samples // num_chunks
        remainder = total_samples % num_chunks
        chunk_sizes = [base_chunk_size + (1 if i < remainder else 0) for i in range(num_chunks)]

        # Process batches
        pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Processing dataset")
        for _, batch_data in pbar:
            # Extract features for current batch
            batch_features, batch_patches = self._extract_batch_features(
                pretrained_model,
                batch_data
            )

            # Get original indices from batch data
            original_indices = batch_data.get("index", None)
            if original_indices is None:
                raise ValueError(
                    "Dataloader must provide sample indices. Add 'index' to your dataset __getitem__ method.")

            # Add to current chunk
            current_chunk_features.extend(batch_features)
            current_chunk_patches.extend(batch_patches)
            current_chunk_indices.extend(original_indices.tolist())

            # Update progress information
            samples_in_chunk = len(current_chunk_features)
            pbar.set_postfix({
                'chunk': chunk_count + 1,
                'chunk_size': f"{chunk_sizes[chunk_count]}",
                'memory': f"{torch.cuda.memory_allocated() / 1e9:.1f}GB"
            })

            # Process chunk if full
            if samples_in_chunk >= chunk_sizes[chunk_count]:
                print(f"\nProcessing chunk {chunk_count + 1} with {samples_in_chunk} samples")

                # Calculate MSM for current chunk
                chunk_msm = self._process_chunk(
                    current_chunk_features,
                    current_chunk_patches
                )

                # Store results with original indices
                for idx, score in zip(current_chunk_indices, chunk_msm):
                    final_msm_scores[idx] = score

                # Reset chunk containers
                current_chunk_features = []
                current_chunk_patches = []
                current_chunk_indices = []
                chunk_count += 1

                torch.cuda.empty_cache()

        # Combine results in original order
        print("Reordering results to match original sample order...")
        combined_msm = np.array([final_msm_scores[i] for i in range(total_samples)])

        return combined_msm

    def _extract_batch_features(
            self,
            model: torch.nn.Module,
            batch_data: dict
    ) -> Tuple[List, List]:
        """Extract features from a single batch."""
        if not isinstance(batch_data, dict):
            raise ValueError(f"Batch data should be dict, got {type(batch_data)}")

        images = batch_data["img"].to(torch.float).to(self.device)
        batch_features = []
        batch_patches = []

        with torch.no_grad(), torch.amp.autocast("cuda"):
            if 'dinov2' in self.configs.models.backbone_name:
                patches = model.get_intermediate_layers(
                    x=images,
                    n=[la - 1 for la in self.feature_layers],
                    return_class_token=False
                )
                features = model(images)
                patches = [patches[la].cpu() for la in range(len(self.feature_layers))]

            elif 'dino' in self.configs.models.backbone_name:
                all_patches = model.get_intermediate_layers(
                    x=images,
                    n=max(self.feature_layers)
                )
                features = model(images)
                patches = [all_patches[la - 1].cpu() for la in self.feature_layers]

            else:  # clip
                features, patches = model.encode_image(images, self.feature_layers)
                features /= features.norm(dim=-1, keepdim=True)
                patches = [patches[la].cpu() for la in range(len(self.feature_layers))]

            batch_features.append(features.squeeze().cpu().numpy())
            batch_patches.append(patches)

        return batch_features, batch_patches

    def _process_chunk(
            self,
            chunk_features: List,
            chunk_patches: List
    ) -> np.ndarray:
        """Process a single chunk to compute MSM scores."""
        # Find nearest neighbors within chunk
        nn_method = FaissNN()
        chunk_features_array = np.array(chunk_features).astype(np.float32)
        k_neighbors = max(int((len(chunk_features)-1) * TOP_NN_PARAM), 1)  # At least 1 neighbor
        nearest_indices = self._find_nearest_neighbors(chunk_features_array, nn_method, k_neighbors)

        anomaly_maps = torch.tensor([])

        # Process each receptive field size
        for r_size in self.receptive_field_sizes:
            print(f"Processing receptive field size {r_size}")
            lnamd = LNAMD(
                device=self.device,
                r=r_size,
                feature_dim=chunk_patches[0][0].shape[-1],
                feature_layer=self.feature_layers
            )

            # Process features for each layer
            layer_maps = self._process_layers(
                chunk_patches,
                lnamd,
                r_size,
                nearest_indices
            )

            # Average across layers
            anomaly_maps = torch.cat((
                anomaly_maps,
                torch.mean(layer_maps, 0).unsqueeze(0)
            ), dim=0)

        # Average across receptive fields
        final_maps = torch.mean(anomaly_maps, 0).cpu().numpy()

        return final_maps

    def _find_nearest_neighbors(
            self,
            features: np.ndarray,
            nn_method: FaissNN, 
            k: int
    ) -> np.ndarray:
        """Find k nearest neighbors for each feature vector."""
        nn_method.fit(features)
        _, indices = nn_method.run(k + 1, features)  # +1 because first neighbor is self
        return indices[:, 1:]  # Exclude self from neighbors

    def _process_layers(
            self,
            patches: List,
            lnamd: LNAMD,
            r_size: int,
            nearest_indices: np.ndarray
    ) -> torch.Tensor:
        """Process features for each layer and compute MSM scores."""
        layer_features = {str(la): [] for la in range(len(self.feature_layers))}

        # Aggregate features for each layer
        for sample_patches in patches:
            patch_tensors = [p.to(self.device) for p in sample_patches]

            with torch.no_grad(), torch.amp.autocast('cuda'):
                if r_size != 1:
                    features = lnamd.embed(patch_tensors)
                else:
                    features = torch.cat(patch_tensors, dim=0).squeeze()
                    features = features.permute(1, 0, 2)[1:, :, :].detach().cpu()

                features /= features.norm(dim=-1, keepdim=True)

                for layer_idx in range(len(self.feature_layers)):
                    layer_features[str(layer_idx)].append(features[:, layer_idx, :])

        # Compute MSM for each layer
        layer_maps = torch.tensor([])
        for layer_idx, layer_feature_list in layer_features.items():
            print(f"Computing MSM for layer {layer_idx}")
            feature_tensor = torch.stack(layer_feature_list, dim=0).to(self.device)

            anomaly_scores = self._compute_msm_scores(
                feature_tensor,
                nearest_indices
            )

            layer_maps = torch.cat((
                layer_maps,
                anomaly_scores.unsqueeze(0).cpu()
            ), dim=0)

            torch.cuda.empty_cache()

        return layer_maps

    def _compute_msm_scores(
            self,
            features: torch.Tensor,
            nearest_indices: np.ndarray
    ) -> torch.Tensor:
        """Compute MSM scores for the given features."""
        all_scores = torch.tensor([]).double().to(self.device)

        for idx in range(features.shape[0]):
            neighbor_distances = torch.tensor([]).to(self.device)

            for neighbor_idx in nearest_indices[idx]:
                min_distances = torch.min(
                    torch.cdist(features[idx], features[neighbor_idx]),
                    1
                )[0].unsqueeze(1)

                neighbor_distances = torch.cat((neighbor_distances, min_distances), dim=1)

            # Calculate top distance scores
            k_max = int((neighbor_distances.shape[1] - 1) * INTERNAL_AVERAGE_PARAM)
            top_distances, _ = torch.topk(neighbor_distances.float(), k_max, largest=False, sorted=True)

            sample_scores = torch.mean(top_distances, dim=1).unsqueeze(0)
            all_scores = torch.cat((all_scores, sample_scores.double()), dim=0)

        return all_scores
