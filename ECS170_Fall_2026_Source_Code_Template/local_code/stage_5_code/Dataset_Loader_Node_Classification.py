"""Load the instructor's citation graphs and shared node partitions."""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from local_code.base_class.dataset import dataset


DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "stage_5_data"
# Number of classes, features per node, and required test nodes per class.
DATASETS = {"cora": (7, 1433, 150), "citeseer": (6, 3703, 200), "pubmed": (3, 500, 200)}
TRAIN_PER_CLASS = 20


def read_node_metadata(path):
    """Read original integer IDs and labels without retaining feature strings."""
    node_ids, labels = [], []
    with path.open(encoding="utf-8") as rows:
        for row in rows:
            fields = row.split(maxsplit=1)
            if fields:
                node_ids.append(int(fields[0]))
                labels.append(fields[1].rsplit(maxsplit=1)[-1])
    if len(set(node_ids)) != len(node_ids):
        raise ValueError(f"Duplicate node IDs in {path}")
    return node_ids, np.asarray(labels)


def _read_partitions(path, name, node_to_row, labels, class_count, test_count):
    split = json.loads(path.read_text(encoding="utf-8"))
    if split["dataset"] != name:
        raise ValueError(f"Split {path} belongs to {split['dataset']}, expected {name}")
    partitions, seen = {}, set()
    for partition, per_class in (
        ("train", TRAIN_PER_CLASS), ("test", test_count), ("val", None)
    ):
        ids = split.get(partition, []) if partition == "val" else split[partition]
        unique_ids = set(ids)
        if len(unique_ids) != len(ids) or seen.intersection(unique_ids):
            raise ValueError(f"Duplicate or overlapping {partition} node IDs in {path}")
        if not unique_ids.issubset(node_to_row):
            raise ValueError(f"Unknown {partition} node ID in {path}")
        seen.update(unique_ids)
        rows = np.asarray([node_to_row[node_id] for node_id in ids], dtype=np.int64)
        counts = np.bincount(labels[rows], minlength=class_count)
        if per_class is not None and not np.all(counts == per_class):
            raise ValueError(f"Expected {per_class} {partition} nodes per class in {path}")
        partitions[f"idx_{partition}"] = torch.from_numpy(rows)
    return partitions


class Dataset_Loader(dataset):
    """Return the template graph dictionary and saved train/test/val indices."""

    def __init__(self, dName, dDescription=None, data_root=DATA_ROOT, split_path=None):
        super().__init__(dName, dDescription)
        if dName not in DATASETS:
            raise ValueError(f"Unknown Stage 5 dataset: {dName}")
        root = Path(data_root)
        self.dataset_source_folder_path = root / dName
        self.split_path = Path(split_path) if split_path is not None else root / "splits" / f"{dName}.json"

    def load(self):
        name = self.dataset_name
        class_count, feature_count, test_count = DATASETS[name]
        folder = Path(self.dataset_source_folder_path)
        node_path = folder / "node"
        node_ids, raw_labels = read_node_metadata(node_path)
        node_to_row = {node_id: row for row, node_id in enumerate(node_ids)}
        class_names, labels = np.unique(raw_labels, return_inverse=True)
        if len(class_names) != class_count:
            raise ValueError(f"Expected {class_count} classes in {node_path}")
        features = np.loadtxt(node_path, dtype=np.float32, usecols=range(1, feature_count + 1), ndmin=2)
        if features.shape != (len(node_ids), feature_count) or not np.isfinite(features).all():
            raise ValueError(f"Invalid feature matrix in {node_path}")

        link_path = folder / "link"
        links = np.loadtxt(link_path, dtype=np.int64, ndmin=2)
        if links.shape[1] != 2:
            raise ValueError(f"Expected two node IDs per link in {link_path}")
        try:
            edges = np.asarray([node_to_row[int(i)] for i in links.flat], dtype=np.int64).reshape(-1, 2)
        except KeyError as error:
            raise ValueError(f"Unknown link endpoint {error.args[0]} in {link_path}") from error

        shape = (len(node_ids), len(node_ids))
        adjacent = sp.csr_matrix((np.ones(len(edges), dtype=np.float32), edges.T), shape=shape)
        adjacent = adjacent.maximum(adjacent.T) + sp.eye(len(node_ids), dtype=np.float32, format="csr")
        scale = sp.diags(np.asarray(adjacent.sum(axis=1)).ravel() ** -0.5)
        normalized = (scale @ adjacent @ scale).tocoo()
        adjacency = torch.sparse_coo_tensor(
            np.stack((normalized.row, normalized.col)),
            normalized.data,
            size=shape,
            check_invariants=True,
        ).coalesce()
        graph = {
            "node": node_to_row,
            "edge": edges,
            "X": torch.from_numpy(features),
            "y": torch.from_numpy(labels.astype(np.int64)),
            "utility": {
                "A": adjacency,
                "reverse_idx": dict(enumerate(node_ids)),
                "class_names": class_names.tolist(),
            },
        }
        return {
            "graph": graph,
            "train_test_val": _read_partitions(
                self.split_path, name, node_to_row, labels, class_count, test_count
            ),
        }
