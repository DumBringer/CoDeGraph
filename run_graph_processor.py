import argparse
from collections import Counter
import os
from pathlib import Path
import time
from typing import List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from datasets import mvtec, visa, loco
from models.backbone import open_clip
from models.modules.LNAMD_batch_processing import LNAMD
from models.modules.MSM_fast import ChunkedMSMProcessor
from utils.common import FaissNN, load_config
from utils.experiment_manager import ExperimentManager
from utils.graph_utils import (
    get_metadata,
    build_anomaly_similarity_graph,
    analyze_comm,
    plot_graph,
    find_candidate_communities
)
from utils.score_utils import build_excluded_patches, anomaly_score_calculator
from configs import INTERNAL_AVERAGE, TOP_NN_CLS


class GraphProcessor(ChunkedMSMProcessor):
    """
    GraphProcessing that will run:
    - MSM
    - Weighted Relative Ratio
    - Coverage-based for suspicious links
    - Targeted patch filtering
    Reorganize functions in original script for optimization
    """

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.configs = config
        self.draw_option = config.draw
        self.save_option = config.save
        self.experiment_manager = ExperimentManager(
            base_path=os.path.join(Path.home(), config.output_dir),
            dataset_folder=config.data_folder,
            class_name=config.class_name,
            backbone_model=config.models.backbone_name,
        )

    def process_dataset(
        self,
        pretrained_model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        num_chunks: int = 4,
    ) -> Tuple[np.ndarray, np.ndarray]:
        anomaly_scores = {}
        current_chunk_cls = []
        current_chunk_patches = []
        current_chunk_indices = []
        self.metadata_dict = get_metadata(dataloader)
        chunk_count = 0

        total_samples = len(dataloader.dataset)
        base_chunk_size = total_samples // num_chunks
        remainder = total_samples % num_chunks
        chunk_sizes = [
            base_chunk_size + (1 if i < remainder else 0) for i in range(num_chunks)
        ]

        pbar = tqdm(enumerate(dataloader), total=len(dataloader))
        for _, batch_data in pbar:
            batch_cls, batch_patches = self._extract_batch_features(
                pretrained_model, batch_data
            )
            original_indices = batch_data["index"]

            current_chunk_cls.extend(batch_cls)
            current_chunk_patches.extend(batch_patches)
            current_chunk_indices.extend(original_indices.tolist())

            samples_in_chunk = len(current_chunk_cls)
            if samples_in_chunk >= chunk_sizes[chunk_count]:
                # Process chunk
                current_chunk_anomaly_scores = self._process_chunk(
                    current_chunk_cls, current_chunk_patches
                )

                # Store results
                for idx, score in zip(
                    current_chunk_indices, current_chunk_anomaly_scores
                ):
                    anomaly_scores[idx] = score

                # Reset chunk containers
                current_chunk_cls = []
                current_chunk_patches = []
                current_chunk_indices = []
                chunk_count += 1
                torch.cuda.empty_cache()

        anomaly_scores = np.array([anomaly_scores[i] for i in range(total_samples)])
        self.experiment_manager.save_anomaly_scores(anomaly_scores)

        # Optionally save data for further experiments
        if self.save_option:
            self.experiment_manager.save_metadata(self.metadata_dict)

        return anomaly_scores

    def _process_chunk(
        self, chunk_cls: List, chunk_patches: List
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Process a single chunk to compute MSM scores."""
        # Find nearest neighbors within chunk
        chunk_cls = np.array(chunk_cls).astype(np.float32)
        k_neighbors = max(int(len(chunk_cls) * TOP_NN_CLS) - 1, 1)
        nearest_indices = self._find_nearest_neighbors(
            chunk_cls, FaissNN(), k_neighbors
        )

        if self.save_option:
            self.experiment_manager.save_cls_tokens(chunk_cls)

        self.top_iavg = int(k_neighbors * INTERNAL_AVERAGE)
        final_scores = []

        # Process each receptive field size
        print(f"List of receptive field sizes: {self.receptive_field_sizes}")
        for r_size in self.receptive_field_sizes:
            print(f"\n\n---Processing receptive field size {r_size} ---")
            lnamd = LNAMD(
                device=self.device,
                r=r_size,
                feature_dim=chunk_patches[0][0].shape[-1],
                feature_layer=self.feature_layers,
            )

            if r_size == 1:
                # Process features for each layer, layer_nn_matrices size [b, p, nn]
                layers_patch_dis, layers_global_patch_idx = self._process_layers(
                    chunk_patches, lnamd, r_size, nearest_indices
                )

                # Create suspicious graph
                anomaly_graph, _ = build_anomaly_similarity_graph(
                    layers_patch_dis, layers_global_patch_idx, self.metadata_dict
                )
                if self.save_option:
                    self.experiment_manager.save_graph(anomaly_graph)
                    self.experiment_manager.save_sorted_distances(
                        sorted_distances=layers_patch_dis, r_size=r_size
                    )
                    self.experiment_manager.save_sorted_indices(
                        sorted_indices=layers_global_patch_idx, r_size=r_size
                    )

                # Get communities and their analysis
                communities, analysis_stats = analyze_comm(anomaly_graph)

                # Plot graph along its communities
                if self.draw_option:
                    plot_graph(
                        suspicious_graph=anomaly_graph,
                        communities=communities,
                        analysis_stats=analysis_stats,
                        filename=f"{self.configs.dataset}_{self.configs.class_name}_"
                        f"{self.configs.models.backbone_name}",
                    )

                # Find candidate communities using the new method
                candidate_communities, candidate_community_indices = find_candidate_communities(
                    communities, analysis_stats
                )

                # Print anomaly types in candidate communities
                print(
                    f"\n--- Anomaly Types in Candidate Communities (Total: {len(candidate_communities)}) ---"
                )
                if not candidate_communities:
                    print("No candidate communities found based on density threshold.")
                else:
                    for i, community in enumerate(candidate_communities):
                        original_comm_idx = candidate_community_indices[i]
                        anomaly_counts = Counter()
                        for node_idx in community:
                            node_meta = self.metadata_dict.get(node_idx)
                            if node_meta:
                                anomaly_type = node_meta.get("anomaly_type", "Unknown")
                                anomaly_counts[anomaly_type] += 1

                        # Get density for this community
                        community_density = analysis_stats["metrics"][original_comm_idx][
                            "weighted_density"
                        ]

                        print(
                            f"Candidate Community #{original_comm_idx} (Size: {len(community)}, "
                            f"Density: {community_density:.2f}):"
                        )
                        if not anomaly_counts:
                            print("  No anomaly types found or metadata missing.")
                        else:
                            for anomaly_type, count in anomaly_counts.items():
                                print(f"  - {anomaly_type}: {count}")
                print("----------------------------------------------------\n")

                # find patches to be exlcude from anomaly score calculation
                patches_to_exclude = build_excluded_patches(
                    layers_patch_dis,
                    layers_global_patch_idx,
                    candidate_communities,
                    self.top_iavg,
                )

                # Compute final scores using the unified calculator
                anomaly_scores = anomaly_score_calculator(
                    layers_patch_dis,
                    layers_global_patch_idx,
                    exclude_nodes=set(),
                    exclude_patches=patches_to_exclude,
                    top_k=self.top_iavg
                )
                final_scores.append(anomaly_scores)

            else:
                layers_patch_dis, layers_global_patch_idx = self._process_layers(
                    chunk_patches, lnamd, r_size, nearest_indices
                )

                if self.save_option:
                    self.experiment_manager.save_sorted_distances(
                        sorted_distances=layers_patch_dis, r_size=r_size
                    )
                    self.experiment_manager.save_sorted_indices(
                        sorted_indices=layers_global_patch_idx, r_size=r_size
                    )

                # Compute final scores using the unified calculator
                anomaly_scores = anomaly_score_calculator(
                    layers_patch_dis,
                    layers_global_patch_idx,
                    exclude_nodes=None,
                    exclude_patches=patches_to_exclude,
                    top_k=self.top_iavg
                )
                final_scores.append(anomaly_scores)

        # Average across receptive fields
        final_scores = torch.stack(final_scores, dim=0).mean(dim=0).cpu().numpy()
        print(f"Final scores shape: {final_scores.shape}")

        return final_scores

    def _process_layers(
        self, patches: List, lnamd: LNAMD, r_size: int, nearest_indices: np.ndarray
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # Reorganize patches
        batched_patches = []
        for layer_idx in range(len(self.feature_layers)):
            layer_patches = torch.cat(
                [sample_patches[layer_idx] for sample_patches in patches], dim=0
            )
            # batched_patches.append(layer_patches.to(self.device))
            batched_patches.append(layer_patches)

        batched_patches = torch.stack(batched_patches, dim=0).squeeze().detach()

        with torch.no_grad(), torch.amp.autocast("cuda"):
            if r_size == 1:
                features = (
                    batched_patches.permute(1, 2, 0, 3)[:, 1:, :, :].detach().cpu()
                )
            else:
                features = lnamd.embed(batched_patches, batch_size=1)

            features /= features.norm(dim=-1, keepdim=True)
            layer_features = {
                str(la): features[:, :, la, :] for la in range(len(self.feature_layers))
            }

        # Compute MSM for each layer
        layers_global_patch_idx = []  # Store patch indices for each layer
        layers_patch_dis = []  # Store patch distances for each layer

        for layer_idx, feature_tensor in layer_features.items():
            start = time.time()
            feature_tensor = feature_tensor.to(self.device)
            # Compute MSM scores and get patch indices
            msm_dis, global_patch_indices = self._compute_msm_dis(
                feature_tensor, nearest_indices
            )
            print(f"\nComputing MSM for layer {layer_idx} takes {time.time() - start:.2f}s")

            # Store full scores and patch indices
            layers_patch_dis.append(msm_dis)
            layers_global_patch_idx.append(global_patch_indices)

            torch.cuda.empty_cache()

        return torch.stack(layers_patch_dis), torch.stack(layers_global_patch_idx)

    def _compute_msm_dis(
        self, features: torch.Tensor, nearest_indices: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_images = features.shape[0]
        num_patches = features.shape[1]
        full_scores = torch.zeros(
            [num_images, num_patches, nearest_indices.shape[-1]]
        ).to(self.device)
        full_patch_indices = torch.zeros_like(full_scores, dtype=torch.int).to(
            self.device
        )

        for idx in range(num_images):
            neighbor_distances = []
            neighbor_patch_indices = torch.tensor([], dtype=torch.int).to(self.device)

            # Compare current patch with all patches from neighbor images
            for neighbor_idx in nearest_indices[idx]:
                min_distances, min_patch_indices = torch.min(
                    torch.cdist(features[idx], features[neighbor_idx]), 1
                )

                # Calculate global patch indices: num_patches * image_index + patch_index
                global_patch_indices = neighbor_idx * num_patches + min_patch_indices
                neighbor_distances.append(min_distances)
                neighbor_patch_indices = torch.cat(
                    (neighbor_patch_indices, global_patch_indices.unsqueeze(1)), dim=1
                )

            # Stack and sort by distance
            neighbor_distances = torch.stack(neighbor_distances, dim=1)
            sorted_distances, sorted_indices = torch.sort(neighbor_distances, dim=-1)

            # Gather the corresponding patch indices after sorting
            selected_patch_indices = torch.gather(
                neighbor_patch_indices, 1, sorted_indices
            )

            full_patch_indices[idx] = selected_patch_indices
            full_scores[idx] = sorted_distances
        return full_scores, full_patch_indices


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MSM Generation")
    parser.add_argument("--configs", type=str, default="./configs/seiko.yaml")
    parser.add_argument("--save", type=bool, default=False)
    parser.add_argument("--draw", type=bool, default=False)
    parser.add_argument(
        "--evaluate-all",
        action="store_true",
        help="Run on all classes of the selected dataset",
    )
    # parser.add_argument("--class_name", type=str, default=None, help="Specific class to run")
    args = parser.parse_args()

    configs = load_config(args.configs)
    configs.save = args.save
    configs.draw = args.draw

    # Define class lists for each dataset
    dataset_classes = {
        "mvtec_ad": [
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
        ],
        "visa": [
            "candle",
            "capsules",
            "cashew",
            "chewinggum",
            "fryum",
            "macaroni1",
            "macaroni2",
            "pcb1",
            "pcb2",
            "pcb3",
            "pcb4",
            "pipe_fryum",
        ],
        "loco": [
            "breakfast_box",
            "juice_bottle",
        ]
    }

    # Set dataset path based on dataset type
    if configs.dataset == "mvtec_ad":
        dataset_class = mvtec.MVTecDataset
    elif configs.dataset == "visa":  # visa
        # Note: You would need to import or implement a VisaDataset class similar to MVTecDataset
        dataset_class = visa.VisADataset  # Replace with appropriate Visa dataset class
    elif configs.dataset == "loco":
        dataset_class = loco.LocoDataset
    else:
        raise ValueError(f"Dataset {configs.dataset} is not supported")

    dataset_path = os.path.join(Path.home(), f"Documents/path/to/{configs.data_folder}")

    # Get model
    model, _, preprocess = open_clip.create_model_and_transforms(
        configs.models.backbone_name,
        configs.image_size,
        pretrained=configs.models.pretrained,
    )
    model = model.to("cuda:0")

    # Determine classes to process
    classes_to_process = []
    if args.evaluate_all:
        classes_to_process = dataset_classes[configs.dataset]
    else:
        classes_to_process = [configs.class_name]

    # Process each class
    for class_name in classes_to_process:
        print(f"\n{'='*50}")
        print(f"Processing class: {class_name}")
        print(f"{'='*50}\n")

        # Update configs with current class
        configs.class_name = class_name

        # Initialize the processor for current class
        processor = GraphProcessor(config=configs)

        # Create dataset and dataloader
        dataset = dataset_class(
            source=dataset_path,
            class_name=class_name,
            imagesize=configs.image_size,
            clip_transformer=preprocess,
        )

        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True
        )

        # Process the dataset
        processor.process_dataset(
            pretrained_model=model, dataloader=dataloader, num_chunks=configs.chunks
        )

        # Clear cache between classes
        torch.cuda.empty_cache()

    print("\nAll classes processed successfully!")
