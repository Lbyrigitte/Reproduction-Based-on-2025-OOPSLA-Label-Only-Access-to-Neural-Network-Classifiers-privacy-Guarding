"""
run_lucid.py  ——  一键完成 iDP-DB 计算 + LUCID 推理

用法示例：
  python run_lucid.py --dataset adult --model_arch 2x50 --eps 1
  python run_lucid.py --dataset crypto --model_arch CNN  --eps 1
  python run_lucid.py --dataset adult --model_arch 2x50 --eps 1 --approx_quantile 0.20
"""
import argparse
import warnings
import importlib
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
warnings.filterwarnings("ignore")

# Compute_iDP-DB.py 文件名含连字符，不能直接 import，用 importlib 加载
_mod = importlib.util.spec_from_file_location("Compute_iDP_DB", "Compute_iDP-DB.py")
_m   = importlib.util.module_from_spec(_mod)
_mod.loader.exec_module(_m)
compute_approx_bound = _m.compute_approx_bound

from train import load_model, load_dataset


def exponential_mechanism(logits, epsilon, bounds, delta_u=1):
    predicted_classes = torch.argmax(logits, dim=1)
    one_hot_outputs = F.one_hot(predicted_classes, num_classes=2)
    utilities = np.array([output.numpy() for output in one_hot_outputs])
    probabilities = np.exp(epsilon * utilities / (2 * delta_u))
    probabilities = np.stack(list(probabilities), axis=0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    for index, p in enumerate(probabilities):
        predicted_class = predicted_classes[index]
        sorted_logits, _ = torch.sort(logits[index], descending=True)
        confidence = sorted_logits[0] - sorted_logits[1]
        if confidence <= bounds[predicted_class]:
            selected_index = np.random.choice(np.array([0, 1]), p=p)
            one_hot_outputs[index] = F.one_hot(
                torch.tensor(selected_index, dtype=torch.long), num_classes=2)
    return torch.argmax(one_hot_outputs, dim=1)


def run_inference(model_path, model_arch, dataset, bounds, eps, device, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    _, test_set, dim = load_dataset(dataset)
    model = load_model(model_arch, dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    test_loader = DataLoader(test_set, batch_size=1024, shuffle=False)

    correct = correct_protected = total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted.cpu() == labels).sum().item()
            protected = exponential_mechanism(outputs.data, eps, bounds)
            correct_protected += (protected.cpu() == labels).sum().item()

    print(f"  Test accuracy              : {100*correct/total:.4f}%")
    print(f"  Test accuracy (iDP, ε={eps}) : {100*correct_protected/total:.4f}%")


# ── 主程序 ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="One-command LUCID pipeline (no Gurobi required)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset",         type=str,   default="adult",
                        help="adult | credit | crypto | twitter")
    parser.add_argument("--model_arch",      type=str,   default="2x50",
                        help="2x50 | 2x100 | 4x30 | CNN")
    parser.add_argument("--models_path",     type=str,   default="./model/",
                        help="directory containing <dataset>.pth")
    parser.add_argument("--eps",             type=float, default=1.0,
                        help="privacy budget ε (0 = strongest privacy)")
    parser.add_argument("--approx_quantile", type=float, default=0.10,
                        help="quantile for approximate bound; auto-bumped if it gives 0")
    parser.add_argument("--device",          type=str,   default="cpu")
    parser.add_argument("--seed",            type=int,   default=42)
    args = parser.parse_args()

    import os
    model_path = os.path.join(args.models_path, args.dataset + ".pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run train.py first:  python train.py --dataset <ds> --model_arch <arch> "
            "--output_dir ./model/ --start 0 --end 0"
        )

    # ── Step 1: compute bounds for both class directions ──────────────────────
    print("=" * 60)
    print(f"[Step 1] Computing iDP-DB bounds  ({args.dataset}, {args.model_arch})")
    print("=" * 60)

    print("\n→ Direction  class 1 → class 2")
    b1, stats1 = compute_approx_bound(
        dataset=args.dataset, model_arch=args.model_arch,
        models_path=args.models_path, source_class=1, target_class=2,
        quantile=args.approx_quantile, device=args.device,
    )
    print(f"  Samples: {stats1['source_samples']}  |  "
          f"Class acc: {stats1['class_accuracy']*100:.1f}%  |  "
          f"Neg-margin fraction: {stats1['neg_margin_frac']*100:.1f}%")
    if stats1["auto_bumped"]:
        print(f"  [WARNING] quantile auto-bumped  "
              f"{stats1['requested_quantile']:.2f} → {stats1['used_quantile']:.2f}")
    print(f"  Bound (b1) = {b1}")

    print("\n→ Direction  class 2 → class 1")
    b2, stats2 = compute_approx_bound(
        dataset=args.dataset, model_arch=args.model_arch,
        models_path=args.models_path, source_class=2, target_class=1,
        quantile=args.approx_quantile, device=args.device,
    )
    print(f"  Samples: {stats2['source_samples']}  |  "
          f"Class acc: {stats2['class_accuracy']*100:.1f}%  |  "
          f"Neg-margin fraction: {stats2['neg_margin_frac']*100:.1f}%")
    if stats2["auto_bumped"]:
        print(f"  [WARNING] quantile auto-bumped  "
              f"{stats2['requested_quantile']:.2f} → {stats2['used_quantile']:.2f}")
    print(f"  Bound (b2) = {b2}")

    bounds = [b1, b2]
    print(f"\n  --bounds {b1},{b2}")

    # ── Step 2: run iDP-protected inference ───────────────────────────────────
    print()
    print("=" * 60)
    print(f"[Step 2] LUCID iDP inference  (ε={args.eps})")
    print("=" * 60)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_inference(
        model_path=model_path,
        model_arch=args.model_arch,
        dataset=args.dataset,
        bounds=bounds,
        eps=args.eps,
        device=args.device,
        seed=args.seed,
    )
    print()
    print("Done.")
