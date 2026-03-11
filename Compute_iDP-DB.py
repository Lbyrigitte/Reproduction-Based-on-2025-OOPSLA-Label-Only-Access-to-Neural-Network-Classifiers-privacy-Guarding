import argparse
import warnings
import signal
import time
import os
import shutil
from functools import partial
import numpy as np
import torch
from torch.utils.data import DataLoader
from train import load_model, load_dataset
from utils.help_functions import *
from utils.top_queue import TopQueue
warnings.filterwarnings("ignore")


def has_gurobi_cli():
    return shutil.which("gurobi_cl") is not None


def compute_approx_bound(dataset, model_arch, models_path, source_class, target_class, quantile, device="cpu"):
    # Convert 1-based class ids from CLI to 0-based ids used in tensors.
    source_idx = int(source_class) - 1
    target_idx = int(target_class) - 1
    if source_idx == target_idx:
        raise ValueError("source class and target class must be different")

    _, test_set, dim = load_dataset(dataset)
    model = load_model(model_arch, dim).to(device)
    model_path = os.path.join(models_path, dataset + ".pth")
    model.load_state_dict(torch.load(model_path, map_location=torch.device(device), weights_only=True))
    model.eval()

    margins = []
    correct = 0
    total_source_samples = 0
    test_loader = DataLoader(test_set, batch_size=1024, shuffle=False)
    with torch.no_grad():
        for images, labels in test_loader:
            mask = labels == source_idx
            if not torch.any(mask):
                continue
            total_source_samples += int(mask.sum().item())
            outputs = model(images.to(device))
            preds = torch.argmax(outputs, dim=1).cpu()
            correct += int((preds[mask] == source_idx).sum().item())
            source_scores = outputs[:, source_idx].detach().cpu()
            target_scores = outputs[:, target_idx].detach().cpu()
            margins.extend((source_scores[mask] - target_scores[mask]).numpy().tolist())

    if len(margins) == 0:
        raise ValueError("no samples found for the requested source class")

    m = np.asarray(margins)
    neg_frac = float((m < 0).mean())
    q = float(np.clip(quantile, 0.0, 1.0))
    raw_bound = float(np.quantile(m, q))

    # If the requested quantile lands at or below 0 (model errors dominate that
    # region), automatically bump q to the lowest positive-margin quantile so
    # the inference protection is meaningful instead of being silently disabled.
    used_q = q
    auto_bumped = False
    if raw_bound <= 0:
        # Search for the smallest quantile that gives a positive bound (step 1%).
        for trial_q in np.arange(q, 1.0, 0.01):
            if float(np.quantile(m, trial_q)) > 0:
                used_q = float(trial_q)
                raw_bound = float(np.quantile(m, used_q))
                auto_bumped = True
                break
        else:
            raw_bound = 0.0  # all margins are non-positive; bound stays 0

    bound = float(max(0.0, raw_bound))
    return bound, {
        "source_samples": total_source_samples,
        "class_accuracy": correct / total_source_samples if total_source_samples > 0 else 0.0,
        "neg_margin_frac": neg_frac,
        "margins_count": len(margins),
        "min_margin": float(np.min(m)),
        "mean_margin": float(np.mean(m)),
        "max_margin": float(np.max(m)),
        "requested_quantile": q,
        "used_quantile": used_q,
        "auto_bumped": auto_bumped,
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compute iDP-DB code',  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--dataset', type=str, default="crypto", help='twitter, crypto, adult, or credit')
    parser.add_argument('--model_arch', type=str, default="2x50", help='2x10, 2x50, 2x100, 4x30, or CNN')
    parser.add_argument('--models_path', type=str, default="./model/", help='path of the models')
    parser.add_argument('--worker_timeout', type=int, default=2400, help='worker timeout')
    parser.add_argument('--timeout', type=int, default=8*3600, help='total timeout')
    parser.add_argument('--workers_num', type=int, default=64, help='number of workers to obtain the iDP-DB')
    parser.add_argument('--tmp_path', type=str, default="./tmp", help='directory for temporary files')
    parser.add_argument('--s', type=int, default=2, help='source class')
    parser.add_argument('--t', type=int, default=1, help='target class')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--backend', type=str, default='auto', choices=['auto', 'gurobi', 'approx'], help='bound computation backend')
    parser.add_argument('--approx_quantile', type=float, default=0.10, help='quantile used by approximate backend')
    parser.add_argument('--device', type=str, default='cpu', help='device for approximate backend')

    args = parser.parse_args()
    dataset = args.dataset
    models_path = args.models_path
    model_arch = args.model_arch
    worker_timeout = args.worker_timeout
    workers_num = args.workers_num
    timeout = args.timeout
    tmp_path = args.tmp_path
    source_class = args.s
    target_class = args.t
    seed = args.seed
    backend = args.backend
    approx_quantile = args.approx_quantile
    device = args.device
    np.random.seed(seed)
    torch.manual_seed(seed)

    if backend == 'auto':
        use_approx = not has_gurobi_cli()
    elif backend == 'approx':
        use_approx = True
    else:
        use_approx = False

    if backend == 'gurobi' and not has_gurobi_cli():
        raise RuntimeError("Gurobi backend requested but gurobi_cl was not found. Use --backend approx to run without Gurobi.")

    if use_approx:
        start_time = time.time()
        bound, stats = compute_approx_bound(
            dataset=dataset,
            model_arch=model_arch,
            models_path=models_path,
            source_class=source_class,
            target_class=target_class,
            quantile=approx_quantile,
            device=device,
        )
        print("Running approximate backend (no Gurobi).")
        print("Source class:", source_class, "Target class:", target_class)
        print("Samples used:", stats["source_samples"],
              "| Class accuracy: {:.1f}%".format(stats["class_accuracy"] * 100),
              "| Neg-margin fraction: {:.1f}%".format(stats["neg_margin_frac"] * 100))
        print("Margin stats min/mean/max: {:.4f} / {:.4f} / {:.4f}".format(
            stats["min_margin"], stats["mean_margin"], stats["max_margin"]))
        if stats["auto_bumped"]:
            print("[WARNING] Requested quantile {:.2f} gave bound<=0 (model error rate {:.1f}% for this class)."
                  .format(stats["requested_quantile"], stats["neg_margin_frac"] * 100))
            print("          Auto-bumped quantile to {:.2f} to ensure a positive bound."
                  .format(stats["used_quantile"]))
        else:
            print("Used quantile:", stats["used_quantile"])
        print("Best bound:", bound)
        print("Total time:", time.time() - start_time)
        print("Finished")
        raise SystemExit(0)

    token = str(time.time())
    Q = TopQueue()
    worker_items = [[] for _ in range(workers_num)]
    W, model = load_hyper_dataset(models_path, dataset)

    procs = start_workers(workers_num, tmp_path, token, dataset, models_path, model_arch, worker_timeout, source_class, target_class)
    signal.signal(signal.SIGINT, partial(signal_handler, [procs, tmp_path, token]))

    cl = np.ones(len(W.numpy()))
    Q.push(bound=np.Inf, list_of_indexes=cl, status="waiting")
    start_time = time.time()
    best_bound = np.inf
    finish = False
    while time.time()-start_time < timeout:
        for wi in range(1, workers_num+1):
            if worker_items[wi-1] == [] and not Q.is_empty():
                item = Q.pop()
                if item.status == "finished":
                    if (len(np.where(item.list_of_indexes == 1)[0]) == 1 or item.bound < RESOLUTION) and is_larger_than_being_analyzed(item.bound, worker_items):
                        best_bound = item.bound
                        finish = True
                        break
                    elif len(np.where(item.list_of_indexes == 1)[0]) == 1 or item.bound < RESOLUTION:
                        Q.push(bound=item.bound, list_of_indexes=item.list_of_indexes, status="finished")
                        continue
                    else:
                        S = split_list_with_kmeans(item.list_of_indexes, W, worker_items)
                        for s in S:
                            Q.push(bound=item.bound, list_of_indexes=s, status="waiting")
                        worker_items[wi - 1] = []
                elif item.status == "waiting":
                    print("Worker", wi, "analyzing", len(np.where(item.list_of_indexes == 1)[0]), "networks with parent bound of", item.bound)
                    create_hyper_network(model, W, item.list_of_indexes, tmp_path, token, wi)
                    worker_items[wi - 1] = item
            elif finish_signal(tmp_path, token, wi):
                result = min(get_result(tmp_path, token, wi), worker_items[wi - 1].bound)
                Q.push(bound=result, list_of_indexes=worker_items[wi - 1].list_of_indexes, status="finished")
                networks_number_in_item = len(np.where(worker_items[wi - 1].list_of_indexes == 1)[0])
                worker_items[wi - 1] = []
                clean(tmp_path, token, wi)
                print("Worker", wi, "finished analyzing", networks_number_in_item, "networks with bound of", result, "(best bound", str(get_best_bound(Q, worker_items))+")")
        if finish:
            break
        time.sleep(1)
    if not finish:
        best_bound = get_best_bound(Q, worker_items)

    stop_workers(procs, tmp_path, token)
    print("Best bound:", best_bound)
    print("Total time:", time.time()-start_time)
    print("Finished")



















