"""Generate or verify the shared Stage 5 partitions and inspect each graph."""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

TEMPLATE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEMPLATE_ROOT))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import (
    DATA_ROOT, DATASETS, TRAIN_PER_CLASS, Dataset_Loader, read_node_metadata,
)


def make_split(data_root, name, seed):
    ids, labels = read_node_metadata(data_root / name / "node")
    by_class = defaultdict(list)
    for node_id, label in zip(ids, labels):
        by_class[label].append(node_id)

    rng = random.Random(seed)
    test_count = DATASETS[name][2]
    test_end = TRAIN_PER_CLASS + test_count
    val_end = test_end + 10
    split = {"dataset": name, "seed": seed, "train": [], "test": [], "val": []}
    for label, class_ids in sorted(by_class.items()):
        if len(class_ids) < val_end:
            raise ValueError(f"{name} class {label} needs {val_end} nodes")
        sampled = rng.sample(sorted(class_ids), val_end)
        split["train"].extend(sampled[:TRAIN_PER_CLASS])
        split["test"].extend(sampled[TRAIN_PER_CLASS:test_end])
        split["val"].extend(sampled[test_end:])
    return split


def inspect(name, data_root, seed, write_splits):
    split_path = data_root / "splits" / f"{name}.json"
    if write_splits:
        split = make_split(data_root, name, seed)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")

    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split != make_split(data_root, name, split["seed"]):
        raise ValueError(f"Saved split does not match generation from its seed: {split_path}")
    loaded = Dataset_Loader(name, data_root=data_root).load()
    graph = loaded["graph"]
    adjacency = graph["utility"]["A"]
    transpose = adjacency.transpose(0, 1).coalesce()
    if (not torch.isfinite(adjacency.values()).all()
            or not torch.equal(adjacency.indices(), transpose.indices())
            or not torch.allclose(adjacency.values(), transpose.values())):
        raise ValueError(f"{name} adjacency must be finite and symmetric")
    return {
        "seed": split["seed"],
        "nodes": graph["X"].shape[0],
        "features": graph["X"].shape[1],
        "link_rows": len(graph["edge"]),
        "raw_self_links": int((graph["edge"][:, 0] == graph["edge"][:, 1]).sum()),
        "adjacency_nonzero": adjacency._nnz(),
        "class_counts": dict(zip(graph["utility"]["class_names"], graph["y"].bincount().tolist())),
        "partitions": {key: len(rows) for key, rows in loaded["train_test_val"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--write-splits", action="store_true", help="Regenerate saved splits")
    parser.add_argument("--seed", type=int, default=2, help="Seed used with --write-splits")
    args = parser.parse_args()
    names = [args.dataset] if args.dataset else DATASETS
    summary = {
        name: inspect(name, args.data_root, args.seed, args.write_splits) for name in names
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
