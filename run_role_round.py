"""Resume fixed ten-split structure experiments and store each completed split."""
import argparse
import gc
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from config import (CONFIGS, DEFAULT_DATASETS, EPOCHS, ROLE_ENCODINGS, ROLE_PAIR_ENCODINGS,
                    ROLE_STAT_ENCODINGS, ROOT)
from data import load_dataset
from main import train_split


BASELINES = ("backbone", "stats", "table-2", "edge-joint")
GROUPS = (("backbone",), ("stats",), ("table-2",), ("edge-joint",) + ROLE_PAIR_ENCODINGS,
          ROLE_STAT_ENCODINGS, ("role-pooling", "role-sum", "adaptive-role-aggregation"),
          ("closure-feature",))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_manifest():
    paths = [ROOT / filename for filename in ("config.py", "data.py", "main.py", "run_role_round.py")]
    paths += sorted((ROOT / "models").glob("*.py"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def data_manifest(dataset):
    source = ROOT / "data" / CONFIGS[dataset].graph_file
    paths = sorted(source.glob("*.txt")) if source.is_dir() else [source]
    paths += sorted((ROOT / "data/random_splits/fixed_splits").glob(f"{dataset}_*-48-32-splitsx10.npy"))
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASETS, default=DEFAULT_DATASETS)
    parser.add_argument("--modes", nargs="+", choices=BASELINES + ROLE_ENCODINGS,
                        default=BASELINES + ROLE_ENCODINGS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Two epochs, split 0, separate output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    epochs = 2 if args.smoke else EPOCHS
    splits = [0] if args.smoke else list(range(10))
    manifest = dict(source_sha256=source_manifest(), max_epochs=epochs, splits=splits,
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    scipy=scipy.__version__, device=args.device,
                    gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None)
    # Do not mix code versions or interrupted smoke checks with formal runs.
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Source or environment mismatch for {manifest_path}")
    save(manifest_path, manifest)

    for name in args.datasets:
        for group in GROUPS:
            jobs = []
            for mode in group:
                if mode not in args.modes:
                    continue
                path = args.output / mode / f"{name}.json"
                result = dict(dataset=name, structure_encoding=mode, config=asdict(CONFIGS[name]),
                              max_epochs=epochs, splits=splits, device=args.device, torch_version=torch.__version__,
                              data_sha256=data_manifest(name), records=[])
                if path.exists():
                    result = json.loads(path.read_text(encoding="utf-8"))
                completed = {r["split"] for r in result["records"]}
                if completed != set(splits):
                    jobs.append((mode, path, result, completed))
            if not jobs:
                continue
            start = perf_counter()
            data = load_dataset(name, device=args.device, structure_encoding=jobs[0][0])
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)
            prep_seconds = perf_counter() - start
            print(f"Prepared {name} {jobs[0][0]} group in {prep_seconds:.2f}s", flush=True)
            for mode, path, result, completed in jobs:
                result["graph_preprocessing_seconds"] = prep_seconds
                result["graph_preprocessing_shared_with"] = jobs[0][0]
                save(path, result)
                for split in splits:
                    if split in completed:
                        continue
                    row = train_split(name, args.device, epochs, mode, split, prepared_data=data)
                    row["graph_preprocessing_seconds"] = prep_seconds
                    result["records"].append(row)
                    result["records"].sort(key=lambda r: r["split"])
                    save(path, result)
                    print(f"{name} {mode} split={split} seed={row['seed']} "
                          f"val={row['best_val_accuracy']:.4f} acc={row['test_accuracy']:.4f} "
                          f"f1={row['test_macro_f1']:.4f} epoch={row['best_epoch']}/{row['epochs']} "
                          f"train={row['training_seconds']:.2f}s "
                          f"completed={len(result['records'])}/{len(splits)}", flush=True)
            del data
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
