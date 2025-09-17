import os
from typing import Any, List, Dict, Tuple
from collections import Counter

import cv2
from matplotlib import cm
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import igraph as ig
import leidenalg
import torch
from collections import defaultdict

from configs import CNST_PATCHES_PER_IMAGE as PATCHES_PER_IMAGE
from configs import DEFAULT_OMEGA_RATIO as OMEGA_RATIO
from configs import ALPHA, TUKEY_FENCE


def compute_weighted_relative_ratio(
    avg_scores: torch.Tensor, alpha: float
) -> torch.Tensor:
    """
    Compute the weighted relative ratio for anomaly detection.
    """
    # d(x, I(i))^(1-alpha) / d(x, I(omega))
    return avg_scores[..., :-1] ** (1 - alpha) / (avg_scores[..., -1][..., None] + 1e-8)
    # return avg_scores[..., :-1] ** (1 - alpha)


def build_anomaly_similarity_graph(
    layer_scores: torch.Tensor,
    layer_indices: torch.Tensor,
    metadata_dict: Dict[str, Any],
    omega_ratio: float = OMEGA_RATIO,
    alpha: float = ALPHA,  # Added alpha parameter
) -> nx.Graph:
    """
    Create a suspicious graph using the enhanced coverage-based link detection.
    This method overrides the parent class method to use our improved suspicious link detection.
    """
    # Average scores across layers
    averaged_scores = layer_scores.mean(dim=0)

    # Get suspicious connections with coverage guarantee
    relative_window_size = int(averaged_scores.size(0) * omega_ratio)
    suspicious_links = build_suspicious_links(
        layer_scores=layer_scores,
        layer_indices=layer_indices,
        relative_window_size=relative_window_size,
        min_coverage_percentage=0.95,
        alpha=alpha,
    )

    suspicious_edges = {}
    node_metadata = {}
    batch_idx, patch_idx, pos_idx = torch.where(suspicious_links)

    print(f"Found {len(batch_idx)} suspicious links")

    # Process each layer efficiently
    for layer_idx in range(layer_indices.size(0)):
        layer_indices_curr = layer_indices[layer_idx]

        if len(batch_idx) > 0:
            # Get source and target nodes
            source_nodes = batch_idx
            target_nodes = (
                layer_indices_curr[batch_idx, patch_idx, pos_idx] // PATCHES_PER_IMAGE
            )

            # Add valid edges with weights
            for src, tgt in zip(source_nodes, target_nodes):
                edge = tuple(sorted([src.item(), tgt.item()]))
                suspicious_edges[edge] = suspicious_edges.get(edge, 0) + 1

                # Store node metadata
                for node in edge:
                    if node not in node_metadata:
                        metadata = metadata_dict.get(node)  # O(1) dictionary lookup
                        if metadata:
                            node_metadata[node] = {
                                "index": node,
                                "name": metadata["name"],
                                "anomaly_type": metadata["anomaly_type"],
                            }

    # Add images as nodes
    # Create node metadata for ALL images in the dataset
    for node_idx in metadata_dict.keys():
        metadata = metadata_dict.get(node_idx)
        if metadata:
            node_metadata[node_idx] = {
                "index": node_idx,
                "name": metadata["name"],
                "anomaly_type": metadata["anomaly_type"],
            }
    
    # Build suspicious graph with weights
    anomaly_graph = nx.Graph()
    anomaly_graph.add_nodes_from([(node, data) for node, data in node_metadata.items()])

    # Add edges with weights
    for (src, tgt), weight in suspicious_edges.items():
        anomaly_graph.add_edge(src, tgt, weight=weight)

    # Check and print connectivity information
    connected_nodes = [n for n in anomaly_graph.nodes() if anomaly_graph.degree(n) > 0]
    print(
        f"Connected nodes: {len(connected_nodes)}/{anomaly_graph.number_of_nodes()} "
        f"({len(connected_nodes)/anomaly_graph.number_of_nodes():.2%})"
    )
    print("----------------------------------------------------\n")

    return anomaly_graph, suspicious_links


def build_suspicious_links(
    layer_scores: torch.Tensor,
    layer_indices: torch.Tensor,
    relative_window_size: int,
    min_coverage_percentage: float,
    initial_constraint_factor: float = 1.0,
    increment_step: float = 1.0,
    max_iterations: int = 20,
    alpha: float = 0.0,  # Added alpha parameter
) -> torch.Tensor:
    """
    Get suspicious links with adaptive coverage ensuring a minimum percentage
    of images have at least one connection in the graph.
    """
    n_layers, n_imgs, _, _ = layer_scores.size()

    # Base constraint calculation (original formula)
    base_constraint = int(n_imgs * (n_imgs - 1) / (2 * n_layers))

    # Calculate percentages relative to the reference value
    avg_scores = layer_scores.mean(dim=0)
    avg_scores = avg_scores[..., :relative_window_size]
    # weighted relative ratio with strength alpha
    weighted_relative_ratio = compute_weighted_relative_ratio(avg_scores, alpha)

    # Sort all relative ratios
    flat_ratios = weighted_relative_ratio.view(-1)
    _, sorted_indices = torch.sort(flat_ratios)

    # Track best result
    best_suspicious_links = None
    best_coverage = 0.0
    print("\n\n--- Building suspicious link set ---")
    # Try different constraints until reaching desired coverage
    for iteration in range(max_iterations):
        # Increase constraint progressively
        constraint_factor = initial_constraint_factor + iteration * increment_step

        w_constraint = int(base_constraint * constraint_factor)
        w_constraint = min(w_constraint, len(sorted_indices))

        # Get indices with lowest ratios (most suspicious)
        topk_indices = sorted_indices[:w_constraint]
        suspicious_links = torch.zeros_like(weighted_relative_ratio, dtype=torch.bool)
        suspicious_links.view(-1)[topk_indices] = True

        # Calculate coverage by simulating graph construction
        connected_nodes = set()
        batch_idx, patch_idx, pos_idx = torch.where(suspicious_links)

        # Process each layer to identify connected nodes
        for layer_idx in range(layer_indices.size(0)):
            layer_indices_curr = layer_indices[layer_idx]

            if len(batch_idx) > 0:
                # Get source and target nodes
                source_nodes = batch_idx
                target_nodes = (
                    layer_indices_curr[batch_idx, patch_idx, pos_idx]
                    // PATCHES_PER_IMAGE
                )

                # Add both source and target to connected nodes set
                for src, tgt in zip(source_nodes.tolist(), target_nodes.tolist()):
                    connected_nodes.add(src)
                    connected_nodes.add(tgt)

        # Calculate coverage based on actual graph connectivity
        unique_images = len(connected_nodes)
        coverage = unique_images / n_imgs

        print(
            f"Iteration {iteration}: w={w_constraint}, coverage={coverage:.4f}, ",
            f"unique_images={unique_images}/{n_imgs}",
        )

        # Update best result
        if coverage > best_coverage:
            best_suspicious_links = suspicious_links.clone()
            best_coverage = coverage

        # Check if target coverage reached
        if coverage >= min_coverage_percentage:
            print(
                f"Target coverage of {min_coverage_percentage:.2f} achieved with {w_constraint} connections"
            )
            break

    if best_coverage < min_coverage_percentage:
        print(
            f"Warning: Could not reach target coverage. Best achieved: {best_coverage:.4f}"
        )

    return best_suspicious_links


def get_metadata(dataloader: torch.utils.data.DataLoader) -> List[Dict[str, Any]]:
    """
    Extracts metadata from a given dataloader.

    Args:
    - dataloader (torch.utils.data.DataLoader): The dataloader to extract metadata from.

    Returns:
    - List[Dict[str, Any]]: A list of dictionaries containing metadata for each data sample.

    Notes:
    - The metadata includes the index, name, anomaly type, and ground truth mask for each sample.
    - Ground truth masks are loaded from the paths provided in the dataloader and resized to 37x37.
    - If a ground truth mask path does not exist, a zero mask is used.
    """
    metadata = {}

    # Load ground truth masks
    gt_masks = []
    for _, batch_data in enumerate(dataloader):
        gt_path = batch_data["gt_path"][0]
        if not os.path.exists(gt_path):
            gt = torch.zeros((1, 37, 37))
        else:
            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            # Resize to match patch dimensions (default to 37x37)
            gt = cv2.resize(gt, (37, 37), interpolation=cv2.INTER_NEAREST_EXACT)
        gt_masks.append(gt)

    gt_masks = np.array(gt_masks)
    gt_masks = np.where(gt_masks > 0, 1, 0)

    # Rebuild dataloader to get the metadata
    for idx, batch_data in enumerate(dataloader):
        batch_metadata = {
            idx.item(): {
                "index": idx.item(),
                "name": name,
                "anomaly_type": anomaly_type,
                "ground_truth": (
                    gt_masks[idx.item()] if idx.item() < len(gt_masks) else None
                ),
            }
            for idx, name, anomaly_type in zip(
                batch_data["index"], batch_data["name"], batch_data["anomaly_type"]
            )
        }
        metadata.update(batch_metadata)

    return metadata


def compute_community_stats(graph: nx.Graph, community: List[int]) -> Dict[str, Any]:
    """Compute statistics for a single community."""
    # Analyze anomaly type composition
    anomaly_types = [graph.nodes[node]["anomaly_type"] for node in community]
    type_distribution = Counter(anomaly_types)

    # Calculate network metrics
    subgraph = graph.subgraph(community)
    n_nodes = subgraph.number_of_nodes()
    n_edges = subgraph.number_of_edges()
    max_possible_edges = (n_nodes * (n_nodes - 1)) / 2

    # Calculate basic and weighted metrics
    edge_density = n_edges / max_possible_edges if max_possible_edges > 0 else 0
    avg_clustering = nx.average_clustering(subgraph)
    edge_weights = [graph[u][v]["weight"] for u, v in subgraph.edges()]
    total_weight = sum(edge_weights) if edge_weights else 0
    weighted_density = (
        total_weight / max_possible_edges if max_possible_edges > 0 else 0
    )

    return {
        "size": len(community),
        "type_distribution": dict(type_distribution),
        "nodes": n_nodes,
        "edges": n_edges,
        "edge_density": edge_density,
        "weighted_density": weighted_density,
        "avg_clustering": avg_clustering,
    }


def analyze_comm(graph: nx.Graph) -> Tuple[List[List[int]], Dict[str, Any]]:

    # Convert NetworkX graph to igraph for Leiden algorithm
    mapping = dict(zip(graph.nodes(), range(len(graph))))
    reverse_mapping = dict(zip(range(len(graph)), graph.nodes()))

    nx_graph_relabeled = nx.relabel_nodes(graph, mapping)
    ig_graph = ig.Graph.from_networkx(nx_graph_relabeled)

    # Transfer edge weights to igraph
    ig_graph.es["weight"] = [
        nx_graph_relabeled.edges[edge]["weight"] for edge in nx_graph_relabeled.edges()
    ]
    quantile = np.quantile(ig_graph.es["weight"], 0.25)
    print(f"The selected resolution is: {quantile}")
    # Run Leiden community detection
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.CPMVertexPartition,
        weights=ig_graph.es["weight"],
        resolution_parameter=quantile,
        n_iterations=-1,
    )

    # Convert partition back to original node labels
    communities = [
        [reverse_mapping[node] for node in community] for community in partition
    ]

    # Initialize analysis statistics
    analysis_stats = {
        "num_communities": len(communities),
        "community_sizes": [len(community) for community in communities],
        "community_composition": [],
        "metrics": [],
    }

    # Analyze each community
    for idx, community in enumerate(communities):
        stats = compute_community_stats(graph, community)

        analysis_stats["community_composition"].append(
            {
                "community_id": idx,
                "size": stats["size"],
                "type_distribution": stats["type_distribution"],
            }
        )

        analysis_stats["metrics"].append(
            {
                "community_id": idx,
                "nodes": stats["nodes"],
                "edges": stats["edges"],
                "edge_density": stats["edge_density"],
                "weighted_density": stats["weighted_density"],
                "avg_clustering": stats["avg_clustering"],
            }
        )

    return communities, analysis_stats


def find_candidate_communities(communities, analysis_stats):
    """
    Identify candidate communities using IQR outlier detection on weighted densities.

    Args:
        communities: List of community structures
        analysis_stats: Dictionary containing community metrics

    Returns:
        Tuple of (candidate_communities, candidate_metrics)
    """
    # Get densities of non-singleton communities
    non_singleton_densities = [
        metrics["weighted_density"]
        for metrics in analysis_stats["metrics"]
        if metrics["nodes"] > 1
    ]

    if not non_singleton_densities:
        return [], []

    # Calculate IQR statistics
    non_singleton_densities = np.array(non_singleton_densities)
    q1 = np.percentile(non_singleton_densities, 25)
    q3 = np.percentile(non_singleton_densities, 75)
    iqr = q3 - q1
    upper_bound = q3 + TUKEY_FENCE * iqr  # Standard outlier threshold

    # Find candidate communities
    candidate_communities = []
    candidate_community_indices = []  # Keep track of original indices

    print("\n--- Suspicious Nodes in Candidate Communities---")

    for community_idx, metrics in enumerate(analysis_stats["metrics"]):
        if metrics["nodes"] > 1 and metrics["weighted_density"] > upper_bound:
            print(
                f"Community #{community_idx}: {sorted(communities[community_idx])} \n "
                f"Density: {metrics["weighted_density"]:.3f}"
            )
            candidate_communities.append(communities[community_idx])
            candidate_community_indices.append(community_idx)

    print(
        f"IQR statistics: Q1={q1:.4f}, Q3={q3:.4f}, IQR={iqr:.4f}, Upper bound={upper_bound:.4f}"
    )
    print("----------------------------------------------------\n")

    return candidate_communities, candidate_community_indices


def merge_communities(communities_list, similarity_threshold=0.8):
    """
    Efficiently merge communities from multiple resolutions using Union-Find.

    Args:
        communities_list: List of community lists from different resolutions
        similarity_threshold: Jaccard similarity threshold for merging

    Returns:
        List of merged communities (each as sorted list of nodes)
    """
    # Convert all communities to sets and filter non-singletons
    all_communities = []
    for comms in communities_list:
        all_communities.extend([set(c) for c in comms if len(c) > 1])

    if not all_communities:
        return []

    # Union-Find data structure
    parent = {}

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]  # Path compression
            u = parent[u]
        return u

    # Initialize each community as its own parent
    for i, comm in enumerate(all_communities):
        parent[i] = i

    # Compare all pairs of communities
    n = len(all_communities)
    for i in range(n):
        for j in range(i + 1, n):
            comm_i = all_communities[i]
            comm_j = all_communities[j]

            # Calculate Jaccard similarity
            intersection = len(comm_i & comm_j)
            union = len(comm_i | comm_j)
            similarity = intersection / union if union > 0 else 0

            if similarity >= similarity_threshold:
                # Union the two sets
                root_i = find(i)
                root_j = find(j)
                if root_i != root_j:
                    parent[root_j] = root_i

    # Group communities by their root parent
    merged = defaultdict(set)
    for i in range(n):
        root = find(i)
        merged[root].update(all_communities[i])

    # Convert to sorted lists
    return [sorted(list(comm)) for comm in merged.values()]


def plot_graph(
    suspicious_graph,
    communities,
    analysis_stats,
    filename,
    num_top_communities_to_show=3,  # New parameter
):
    """Plot graph with communities of different colors and annotate top communities."""

    # Import heavy or conditional dependencies here if preferred locally
    from scipy.spatial import ConvexHull  # Moved here for encapsulation

    # Dynamic figure size based on number of nodes
    plt.figure(figsize=(10, 10))

    # Filter out nodes with zero degree
    nodes_to_include = [
        node for node in suspicious_graph.nodes() if suspicious_graph.degree(node) > 0
    ]
    filtered_graph = suspicious_graph.subgraph(nodes_to_include)

    print("\n--- Plot the graph ---")
    print(
        f"Filtered out {len(suspicious_graph.nodes()) - len(nodes_to_include)} nodes with zero degree"
    )
    print(
        f"Plotting graph with {len(filtered_graph.nodes())} nodes and {filtered_graph.number_of_edges()} edges"
    )

    # Get top communities by weighted density
    community_metrics = analysis_stats["metrics"]
    community_densities = [
        (i, metrics["weighted_density"])
        for i, metrics in enumerate(community_metrics)
        if metrics.get("nodes", 0) > 1  # Ensure "nodes" key exists
    ]  # Filter out singletons

    # Sort by density and get top N
    top_communities = sorted(community_densities, key=lambda x: x[1], reverse=True)[
        :num_top_communities_to_show
    ]
    top_community_indices = [idx for idx, _ in top_communities]

    print(
        f"Top {len(top_communities)} communities "
        f"(up to {num_top_communities_to_show} requested) by weighted density: {top_communities}"
    )

    # (Removed IQR statistics calculations as they are no longer used in annotations)

    # Generate distinctive colors for top N communities
    if num_top_communities_to_show > 0:
        if num_top_communities_to_show <= 10:
            colormap = cm.get_cmap("tab10", num_top_communities_to_show)
        elif num_top_communities_to_show <= 20:
            colormap = cm.get_cmap("tab20", num_top_communities_to_show)
        else:
            colormap = cm.get_cmap("viridis", num_top_communities_to_show)
        dynamic_top_colors = [colormap(i) for i in range(num_top_communities_to_show)]
    else:
        dynamic_top_colors = []

    other_color = "#AAAAAA"  # Gray for other communities

    # Assign colors to nodes
    node_colors = []
    node_to_community = {}  # Keep track of node-community assignments

    for node in filtered_graph.nodes():
        assigned_color = None
        for i, comm in enumerate(communities):
            if node in comm:
                node_to_community[node] = i
                if i in top_community_indices:
                    try:
                        top_idx = top_community_indices.index(i)
                        assigned_color = dynamic_top_colors[top_idx]
                    except IndexError:  # Should not happen if lists are consistent
                        assigned_color = other_color
                else:
                    # Check if community 'i' is a singleton using metrics if available
                    is_singleton = True  # Default to singleton if metrics not found
                    if i < len(community_metrics):
                        is_singleton = community_metrics[i].get("nodes", 1) <= 1

                    assigned_color = (
                        other_color if not is_singleton else "#DDDDDD"
                    )  # Lighter gray for singletons
                break

        if assigned_color:
            node_colors.append(assigned_color)
        else:
            # Node not in any community or in a filtered-out community
            node_colors.append(
                "lightgray"
            )  # Default for nodes not in any listed community
            node_to_community[node] = -1  # Mark as not in a community or unknown

    # Calculate layout - improved for visibility
    num_layout_nodes = filtered_graph.number_of_nodes()
    if num_layout_nodes > 0:
        k_value = 1.5 / np.sqrt(num_layout_nodes)  # Increased k for more spread
    else:
        k_value = 0.1  # Default k if no nodes

    pos = nx.spring_layout(
        filtered_graph,
        k=k_value,
        iterations=100,  # Increased iterations
        seed=42,
    )

    # Draw graph
    nx.draw(
        filtered_graph,
        pos,
        node_color=node_colors,
        with_labels=False,  # Labels off for better visibility with many nodes
        font_size=6,  # Reduced font size (if labels were on)
        node_size=50,  # Reduced node size
        edge_color="gray",
        width=0.5,
        alpha=0.8,
    )

    # Calculate annotation positions to avoid overlap
    annotation_positions = []

    # Draw lasso around top communities and add annotations
    for rank, (comm_idx, density) in enumerate(top_communities):
        community = communities[comm_idx]
        community_nodes = [node for node in community if node in filtered_graph]

        if not community_nodes:
            continue

        community_pos = [pos[node] for node in community_nodes]
        x_coords = [p[0] for p in community_pos]
        y_coords = [p[1] for p in community_pos]

        if not x_coords or not y_coords:
            continue

        current_comm_color = dynamic_top_colors[rank]

        if len(community_nodes) >= 3:
            # from scipy.spatial import ConvexHull # Already imported
            points = np.array(community_pos)
            try:
                hull = ConvexHull(points)
                hull_points = points[hull.vertices]
                # Assuming _expand_hull is defined elsewhere
                # If _expand_hull is not available, this line will cause an error.
                # You might need to implement or provide it.
                padded_hull = _expand_hull(hull_points, padding=0.03)
                polygon = plt.Polygon(
                    padded_hull,
                    closed=True,
                    fill=False,
                    edgecolor=current_comm_color,
                    linewidth=3,
                    linestyle="-",
                    alpha=0.8,
                )
                plt.gca().add_patch(polygon)
            except Exception as e:  # Catch QhullError if points are collinear, etc.
                print(f"Could not draw polygon for community {comm_idx}: {e}")
                # Fallback to circle or skip highlighting shape
                center_x_fallback = sum(x_coords) / len(x_coords)
                center_y_fallback = sum(y_coords) / len(y_coords)
                radius_fallback = max(
                    0.05,
                    (
                        max(
                            [
                                np.sqrt(
                                    (x - center_x_fallback) ** 2
                                    + (y - center_y_fallback) ** 2
                                )
                                for x, y in zip(x_coords, y_coords)
                            ]
                        )
                        + 0.03
                        if x_coords
                        else 0.05
                    ),
                )
                circle = plt.Circle(
                    (center_x_fallback, center_y_fallback),
                    radius_fallback,
                    fill=False,
                    edgecolor=current_comm_color,
                    linewidth=3,
                    alpha=0.8,
                )
                plt.gca().add_patch(circle)

        elif community_nodes:  # For 1 or 2 nodes, draw a circle
            center_x = sum(x_coords) / len(x_coords)
            center_y = sum(y_coords) / len(y_coords)
            # Calculate radius based on node positions or fixed if single node
            if len(community_nodes) > 1:
                radius = max(
                    0.05,
                    max(
                        [
                            np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                            for x, y in zip(x_coords, y_coords)
                        ]
                    )
                    + 0.03,
                )
            else:
                radius = 0.05  # Fixed radius for single node community highlight

            circle = plt.Circle(
                (center_x, center_y),
                radius,
                fill=False,
                edgecolor=current_comm_color,
                linewidth=3,
                alpha=0.8,
            )
            plt.gca().add_patch(circle)

        # Collect anomaly types in this community
        anomaly_counts = {}
        for node_id in community:  # Iterate over original community nodes
            if (
                node_id in filtered_graph.nodes()
                and "anomaly_type" in filtered_graph.nodes[node_id]
            ):
                anomaly_type = filtered_graph.nodes[node_id]["anomaly_type"]
                if anomaly_type:  # Ensure anomaly_type is not None or empty
                    anomaly_counts[anomaly_type] = (
                        anomaly_counts.get(anomaly_type, 0) + 1
                    )

        # Create annotation text (modified)
        center_x_text = sum(x_coords) / len(x_coords)
        center_y_text = sum(y_coords) / len(y_coords)

        annotation = f"Community #{comm_idx} (Rank {rank + 1})\n"
        annotation += f"Weighted Density: {density:.4f}\n"
        annotation += "Anomalies:\n"
        if anomaly_counts:
            sorted_anomaly_items = sorted(anomaly_counts.items())
            annotation += "\n".join(
                [f"- {atype}: {count}" for atype, count in sorted_anomaly_items]
            )
        else:
            annotation += "  None"

        # Find a position for the annotation (existing logic)
        angles = [0, 90, 180, 270, 45, 135, 225, 315]
        distances = [0.15, 0.25, 0.35, 0.45]  # Adjusted distances slightly
        overlap_check_dist = 0.15  # Check distance for overlap

        found_position = False
        final_pos_x, final_pos_y = None, None

        for dist_factor in distances:
            for angle_deg in angles:
                angle_rad = np.radians(angle_deg)
                # Try to position annotations away from the center of the plot as well
                # This is a simple heuristic, might need refinement
                plot_center_x, plot_center_y = (
                    0.5,
                    0.5,
                )  # Assuming spring_layout centers around (0.5,0.5) roughly

                # Further push away if community is near center
                push_factor = 1.0 + 0.5 * (
                    1 - 2 * abs(center_x_text - plot_center_x)
                ) * (1 - 2 * abs(center_y_text - plot_center_y))

                pos_x = center_x_text + dist_factor * push_factor * np.cos(angle_rad)
                pos_y = center_y_text + dist_factor * push_factor * np.sin(angle_rad)

                if all(
                    np.sqrt((pos_x - ax) ** 2 + (pos_y - ay) ** 2) > overlap_check_dist
                    for ax, ay in annotation_positions
                ):
                    final_pos_x, final_pos_y = pos_x, pos_y
                    found_position = True
                    break
            if found_position:
                break

        if not found_position:  # Fallback if no good position found
            offset_x = 0.15 + (rank % 3) * 0.1  # Stagger fallback positions
            offset_y = 0.15 - (rank % 4) * 0.1
            final_pos_x = center_x_text + offset_x * (-1 if center_x_text > 0.5 else 1)
            final_pos_y = center_y_text + offset_y * (-1 if center_y_text > 0.5 else 1)

        annotation_positions.append((final_pos_x, final_pos_y))

        plt.annotate(
            annotation,
            xy=(center_x_text, center_y_text),
            xytext=(final_pos_x, final_pos_y),
            bbox=dict(
                boxstyle="round,pad=0.3", fc="white", ec=current_comm_color, alpha=0.9
            ),
            fontsize=9,  # Slightly reduced font size for annotations
            arrowprops=dict(
                arrowstyle="->",
                connectionstyle="arc3,rad=0.2",
                color=current_comm_color,
            ),
            zorder=5,  # Ensure annotations are on top
        )

    plt.title(
        f"Suspicious Graph with Top {len(top_communities)} Communities by Weighted Density",
        fontsize=16,
    )

    # Add color legend for top communities
    legend_elements = []
    for i, (comm_idx, density) in enumerate(top_communities):
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=dynamic_top_colors[i],
                markersize=10,  # Adjusted marker size
                label=f"Top {i+1}: Comm. #{comm_idx} (Density={density:.4f})",
            )
        )

    legend_elements.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=other_color,
            markersize=8,  # Adjusted marker size
            label="Other non-singleton communities",
        )
    )
    legend_elements.append(
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#DDDDDD",  # Lighter gray for singletons legend
            markersize=8,
            label="Singleton communities",
        )
    )

    if legend_elements:
        plt.legend(handles=legend_elements, loc="best", fontsize=10)

    plt.savefig(
        f"exp_materials/exps/{filename}_top_communities.png",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close()

    print("----------------------------------------------------\n")


def _expand_hull(hull_points, padding=0.03):
    """Expand the convex hull by moving each point away from centroid."""
    centroid = np.mean(hull_points, axis=0)
    expanded_hull = []

    for point in hull_points:
        # Vector from centroid to point
        vector = point - centroid
        # Normalized vector
        length = np.linalg.norm(vector)
        if length > 0:
            norm_vector = vector / length
            # Expand point outward
            expanded_point = point + norm_vector * padding
            expanded_hull.append(expanded_point)
        else:
            expanded_hull.append(point)

    return np.array(expanded_hull)
