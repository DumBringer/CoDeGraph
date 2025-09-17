from pathlib import Path
from typing import Any, Dict

import torch


class ExperimentManager:
    def __init__(self, base_path: str, dataset_folder: str, class_name: str, backbone_model: str):
        """
        Initialize experiment manager for saving and loading results

        Args:
            base_path: Root directory for experiments
            dataset_name: Name of the dataset (e.g., 'mvtec')
            class_name: Class name being processed
            backbone_model: Name of the backbone model (e.g., 'ViT-L-14/336', 'ViT-B-16')
        """
        self.base_dir = Path(base_path)
        self.dataset_name = dataset_folder
        self.class_name = class_name

        # Create experiment directory structure
        self.exp_dir = self.base_dir / dataset_folder / class_name / backbone_model
        print(f"Main exp_director of experiment manager: {self.exp_dir}")
        self.anomaly_scores_dir = self.exp_dir / 'anomaly_scores'
        self.distances_dir = self.exp_dir / 'distances'
        self.metadata_dir = self.exp_dir / 'metadata'
        self.ablation_dir = self.exp_dir / 'ablations'
        self.graph_dir = self.exp_dir / 'graph'  # New directory for raw graph

        # Create directories
        for directory in [
            self.exp_dir, self.anomaly_scores_dir, self.distances_dir, self.metadata_dir, self.graph_dir
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    def save_unsorted_distances(self, full_scores: torch.Tensor, r_size: int):
        """Save unsorted distances for each receptive field size"""
        filename = f'unsorted_distances_r{r_size}.pt'
        torch.save(full_scores.cpu(), self.distances_dir / filename)

    def load_unsorted_distances(self, r_size: int) -> torch.Tensor:
        """Load unsorted distances for given receptive field size"""
        filename = f'unsorted_distances_r{r_size}.pt'
        return torch.load(self.distances_dir / filename)

    def save_anomaly_scores(self, anomaly_scores: Dict[str, Any]):
        """Save final anomaly scores for benchmark"""
        filename = 'anomaly_scores.pt'
        torch.save(anomaly_scores, self.anomaly_scores_dir / filename)

    def load_anomaly_scores(self) -> Dict[str, Any]:
        """Load final anomaly scores for benchmark"""
        filename = 'anomaly_scores.pt'
        return torch.load(self.anomaly_scores_dir / filename)

    def save_sorted_distances(self, sorted_distances: torch.Tensor, r_size: int):
        """Save sorted distances, for graph analysis"""
        filename = f'sorted_distances_r{r_size}.pt'
        torch.save(sorted_distances.cpu(), self.distances_dir / filename)

    def load_sorted_distances(self, r_size: int) -> torch.Tensor:
        """Load sorted distances at r=1, for graph analysis"""
        filename = f'sorted_distances_r{r_size}.pt'
        return torch.load(self.distances_dir / filename)

    def save_sorted_indices(self, sorted_indices: torch.Tensor, r_size: int):
        """Save layer full patches indices of sorted distances"""
        filename = f'sorted_indices_r{r_size}.pt'
        torch.save(sorted_indices.cpu(), self.distances_dir / filename)

    def load_sorted_indices(self, r_size: int) -> torch.Tensor:
        """Load layer full patches indices of sorted distances"""
        filename = f'sorted_indices_r{r_size}.pt'
        return torch.load(self.distances_dir / filename)
    
    def save_cls_tokens(self, cls_tokens: torch.Tensor):
        """Save CLS TOKENS, for RsCIN and further investigations"""
        filename = 'cls_tokens.pt'
        try:
            torch.save(cls_tokens, self.metadata_dir / filename)
            print(f"Successfully save CLS TOKENS at {self.metadata_dir / filename}")
        except FileExistsError:
            pass
   
    def load_cls_tokens(self):
        """Load CLS TOKENS"""
        filename = 'cls_tokens.pt'
        return torch.load(self.metadata_dir / filename)

    # Additional function for experiment_managers
    def save_graph(self, graph_data: Dict[str, Any]):
        """Save graph data"""
        filename = 'initial_graph.pt'
        torch.save(graph_data, self.graph_dir / filename)

    def load_graph(self) -> Dict[str, Any]:
        """Load graph data"""
        filename = 'initial_graph.pt'
        return torch.load(self.graph_dir / filename)

    def save_metadata(self, metadata: Dict[int, Dict[str, Any]]):
        """Save image metadata"""
        filename = 'metadata.pt'
        torch.save(metadata, self.metadata_dir / filename)

    def load_metadata(self) -> Dict[int, Dict[str, Any]]:
        """Load image metadata"""
        filename = 'metadata.pt'
        return torch.load(self.metadata_dir / filename)
