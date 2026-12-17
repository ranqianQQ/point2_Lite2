"""Train MOFI on fixed node classification splits."""
import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache, partial
from itertools import chain
from statistics import mean, stdev
from time import perf_counter

import torch
from torch.nn import functional as F

from config import CONFIGS, DEFAULT_DATASETS, EPOCHS, ROOT
from data import load_dataset
from models import RouteQK


@lru_cache(maxsize=1)
def prepare_graph(name, device, structure_encoding):
    """Reuse the same 27 orbit operators across splits within each worker."""
    torch.set_num_threads(1)
    started = perf_counter()
    data = load_dataset(name, device=device, structure_encoding=structure_encoding)
    print(f"Prepared {name} ({structure_encoding}) in {perf_counter() - started:.2f}s", flush=True)
    return data


def macro_f1(pred, labels, classes):
    correct = torch.bincount(labels[pred == labels], minlength=classes)
    counts = torch.bincount(pred, minlength=classes) + torch.bincount(labels, minlength=classes)
    return (2 * correct / counts.clamp_min(1)).mean().item()


def train_split(name, device, max_epochs, structure_encoding, split):
    cfg = CONFIGS[name]
    data = prepare_graph(name, device, structure_encoding)
    x, y = data.features, data.labels
    train, val, test = data.masks[split]
    classes, seed = data.num_classes, 42 + split
    torch.manual_seed(seed)
    model = RouteQK(x.size(1), classes, cfg, structure_encoding).to(device)
    backbone = chain(model.first.parameters(), model.layers.parameters(), model.classifier.parameters())
    groups = [{"params": backbone},
              {"params": model.attention.parameters(), "lr": cfg.learning_rate * cfg.orbit_lr_multiplier}]
    optimizer = torch.optim.Adam(groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    # Keep the dropout sequence independent of parameter initialization.
    torch.manual_seed(seed)
    best_val, best_epoch = -1.0, 0
    started = perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, data.operators)
        loss = F.cross_entropy(logits[train], y[train])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} split {split}, epoch {epoch}")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(x, data.operators).argmax(dim=1)
            score = (pred[val] == y[val]).float().mean().item()
        if score > best_val:
            best_val, best_epoch, best_pred = score, epoch, pred
        if epoch - best_epoch >= cfg.patience:
            break

    prediction = best_pred[test]
    return dict(split=split, seed=seed, epochs=epoch, best_epoch=best_epoch,
                training_seconds=perf_counter() - started,
                parameters=sum(p.numel() for p in model.parameters()),
                split_hash=hashlib.sha256(data.masks[split].cpu().numpy().tobytes()).hexdigest(),
                best_val_accuracy=best_val,
                test_accuracy=(prediction == y[test]).float().mean().item(),
                test_macro_f1=macro_f1(prediction, y[test], classes),
                test_prediction_counts=torch.bincount(prediction, minlength=classes).tolist())


def run(name, args, output, map_splits):
    records = []
    result = dict(dataset=name, config=asdict(CONFIGS[name]), max_epochs=args.max_epochs,
                  structure_encoding=args.structure_encoding, records=records)
    path = output / f"{name}.json"
    fit = partial(train_split, name, args.device, args.max_epochs, args.structure_encoding)
    print(f"Training {name}", flush=True)
    for row in map_splits(fit, range(10)):
        records.append(row)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
        print(f"{name} [{len(records)}/10] Acc {row['test_accuracy']:.2%}  "
              f"Macro-F1 {row['test_macro_f1']:.2%}  Epoch {row['best_epoch']}", flush=True)
    for metric in ("test_accuracy", "test_macro_f1"):
        values = [100 * r[metric] for r in records]
        print(f"{name} {metric} (%)  {mean(values):.2f} ± {stdev(values):.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=CONFIGS, default=DEFAULT_DATASETS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-epochs", type=int, default=EPOCHS)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent splits per dataset")
    parser.add_argument("--structure-encoding", choices=("none", "stats", "profile"), default="stats",
                        help="Use the baseline, relation statistics, or cross-relation profile")
    args = parser.parse_args()
    if args.max_epochs < 1 or not 1 <= args.workers <= 10:
        parser.error("Use positive epochs and 1 to 10 workers")
    output = ROOT / "exp_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    for name in dict.fromkeys(args.datasets):
        if args.workers == 1:
            run(name, args, output, map)
            prepare_graph.cache_clear()
        else:
            with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
                run(name, args, output, pool.map)


if __name__ == "__main__":
    main()
