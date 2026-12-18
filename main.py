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

from config import CONFIGS, DEFAULT_DATASETS, EPOCHS, ROOT, STRUCTURE_ENCODINGS
from data import load_dataset
from models import RouteQK


INTERVENTIONS = {"edge-joint": ("edge-triples", "edge-marginal"), "table-3": ("table-2", "table-1")}


@lru_cache(maxsize=1)
def prepare_graph(name, device, structure_encoding):
    """Reuse the selected graph operators across splits within each worker."""
    torch.set_num_threads(1)
    started = perf_counter()
    data = load_dataset(name, device=device, structure_encoding=structure_encoding)
    print(f"Prepared {name} ({structure_encoding}) in {perf_counter() - started:.2f}s", flush=True)
    return data


def macro_f1(pred, labels, classes):
    correct = torch.bincount(labels[pred == labels], minlength=classes)
    counts = torch.bincount(pred, minlength=classes) + torch.bincount(labels, minlength=classes)
    return (2 * correct / counts.clamp_min(1)).mean().item()


def profile_gradient_norms(model):
    """Gradient norms after backward, before the next gradient reset."""
    norms = {}
    for key, parameter in model.attention.named_parameters():
        if key.startswith(("profile.", "profile_hidden.", "profile_output.")) or key == "structure_scale":
            norms[key] = None if parameter.grad is None else parameter.grad.detach().norm().item()
    return norms


@torch.no_grad()
def pairing_interventions(model, data, test):
    """Keep the fitted parameters fixed and reduce the available joint information."""
    route = model.attention
    original = route.structure_encoding
    if original not in INTERVENTIONS or model.training:
        raise ValueError("Interventions require edge-joint or table-3 in eval mode")
    labels = data.labels[test]
    full = model(data.features, data.operators)[test]
    predictions = full.argmax(1)
    result = {}
    try:
        for mode in INTERVENTIONS[original]:
            route.structure_encoding = mode
            altered = model(data.features, data.operators)[test]
            pred = altered.argmax(1)
            distance = (altered.softmax(1) - full.softmax(1)).abs().sum(1) / 2
            result[mode] = dict(test_accuracy=(pred == labels).float().mean().item(),
                                test_macro_f1=macro_f1(pred, labels, data.num_classes),
                                mean_probability_tv=distance.mean().item(),
                                changed_predictions=(pred != predictions).sum().item(),
                                test_size=labels.numel())
    finally:
        route.structure_encoding = original
    return result


def train_split(name, device, max_epochs, structure_encoding, split, checkpoint_dir=None,
                interventions=False, prepared_data=None):
    cfg = CONFIGS[name]
    started_preparation = perf_counter()
    data = (prepare_graph(name, device, structure_encoding) if prepared_data is None
            else prepared_data)
    preparation_seconds = perf_counter() - started_preparation
    x, y = data.features, data.labels
    train, val, test = data.masks[split]
    classes, seed = data.num_classes, 42 + split
    torch.manual_seed(seed)
    model = RouteQK(x.size(1), classes, cfg, structure_encoding).to(device)
    backbone = chain(model.first.parameters(), model.layers.parameters(), model.classifier.parameters())
    groups = [{"params": backbone},
              {"params": model.attention.parameters(), "lr": cfg.learning_rate * cfg.orbit_lr_multiplier}]
    optimizer = torch.optim.Adam(groups, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    is_cuda = torch.device(device).type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # Keep the dropout sequence independent of parameter initialization.
    torch.manual_seed(seed)
    best_val, best_epoch = -1.0, 0
    best_state = None
    first_gradients = best_gradients = None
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
            if checkpoint_dir is not None or interventions:
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                if structure_encoding.startswith("profile"):
                    best_gradients = profile_gradient_norms(model)
        if epoch == 1 and checkpoint_dir is not None and structure_encoding.startswith("profile"):
            first_gradients = profile_gradient_norms(model)
        if epoch - best_epoch >= cfg.patience:
            break

    prediction = best_pred[test]
    record = dict(split=split, seed=seed, epochs=epoch, best_epoch=best_epoch,
                training_seconds=perf_counter() - started,
                preparation_seconds=preparation_seconds,
                parameters=sum(p.numel() for p in model.parameters()),
                split_hash=hashlib.sha256(data.masks[split].cpu().numpy().tobytes()).hexdigest(),
                best_val_accuracy=best_val,
                test_accuracy=(prediction == y[test]).float().mean().item(),
                test_macro_f1=macro_f1(prediction, y[test], classes),
                test_prediction_counts=torch.bincount(prediction, minlength=classes).tolist())
    if is_cuda:
        record["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        record["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    if interventions:
        model.load_state_dict(best_state)
        record["interventions"] = pairing_interventions(model, data, test)
    if checkpoint_dir is not None:
        path = checkpoint_dir / f"{name}_split{split}.pt"
        torch.save(dict(model_state_dict=best_state, split=split, seed=seed,
                        best_epoch=best_epoch, best_val_accuracy=best_val,
                        config=asdict(cfg), structure_encoding=structure_encoding), path)
        record["checkpoint"] = path.name
        if structure_encoding.startswith("profile"):
            from models.diagnostics import collect_diagnostics
            model.load_state_dict(best_state)
            model.eval()
            record["diagnostics"] = collect_diagnostics(model, x, data.operators, (train, val, test))
            record["diagnostics"]["gradient_norms"] = {
                "first_epoch": first_gradients, "best_epoch": best_gradients,
                "note": "Training gradients after backward and before the optimizer update for each epoch."
            }
    return record


def run(name, args, output, map_splits):
    records = []
    result = dict(dataset=name, config=asdict(CONFIGS[name]), max_epochs=args.max_epochs,
                  device=args.device, torch_version=torch.__version__, splits=args.splits,
                  structure_encoding=args.structure_encoding, records=records)
    path = output / f"{name}.json"
    fit = partial(train_split, name, args.device, args.max_epochs, args.structure_encoding,
                  checkpoint_dir=None if args.no_checkpoints else output,
                  interventions=args.interventions)
    print(f"Training {name}", flush=True)
    for row in map_splits(fit, args.splits):
        records.append(row)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(path)
        print(f"{name} [{len(records)}/{len(args.splits)}] Acc {row['test_accuracy']:.2%}  "
              f"Macro-F1 {row['test_macro_f1']:.2%}  Epoch {row['best_epoch']}", flush=True)
    for metric in ("test_accuracy", "test_macro_f1"):
        values = [100 * r[metric] for r in records]
        spread = f" ± {stdev(values):.2f}" if len(values) > 1 else ""
        print(f"{name} {metric} (%)  {mean(values):.2f}{spread}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=CONFIGS, default=DEFAULT_DATASETS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-epochs", type=int, default=EPOCHS)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent splits per dataset")
    parser.add_argument("--structure-encoding", choices=STRUCTURE_ENCODINGS, default="stats",
                        help="backbone disables structure entirely. none keeps the 27 orbit messages.")
    parser.add_argument("--splits", type=int, nargs="+", choices=range(10), default=list(range(10)))
    parser.add_argument("--no-checkpoints", action="store_true", help="Save metrics only")
    parser.add_argument("--interventions", action="store_true",
                        help="Evaluate weaker interaction models at fixed weights after selection")
    args = parser.parse_args()
    if args.interventions and args.structure_encoding not in INTERVENTIONS:
        parser.error("--interventions requires edge-joint or table-3")
    if len(set(args.splits)) != len(args.splits):
        parser.error("Split indices must be unique")
    if args.max_epochs < 1 or not 1 <= args.workers <= 10:
        parser.error("Use positive epochs and 1 to 10 workers")
    output = ROOT / "exp_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    print(f"Writing results to {output}", flush=True)
    for name in dict.fromkeys(args.datasets):
        if args.workers == 1:
            run(name, args, output, map)
            prepare_graph.cache_clear()
        else:
            with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
                run(name, args, output, pool.map)


if __name__ == "__main__":
    main()
