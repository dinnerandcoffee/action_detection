from __future__ import annotations
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm

from utils import load_config, set_seed, ensure_dir

def build_model(backbone: str, num_classes: int) -> nn.Module:
    if backbone == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"Unsupported backbone: {backbone}")

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / max(1, total)

def main(cfg_path: str = "configs/config.yaml") -> None:
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])

    classes = cfg["classes"]
    img_size = int(cfg["img_size"])

    train_dir = "data/crops/train"
    val_dir = "data/crops/val"

    for split_dir in [train_dir, val_dir]:
        for c in classes:
            if not os.path.isdir(os.path.join(split_dir, c)):
                raise RuntimeError(f"Missing class folder: {split_dir}/{c}")

    tf_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    ds_train = datasets.ImageFolder(train_dir, transform=tf_train)
    ds_val = datasets.ImageFolder(val_dir, transform=tf_val)

    print("[INFO] class_to_idx:", ds_train.class_to_idx)

    dl_train = DataLoader(ds_train, batch_size=int(cfg["dl"]["batch_size"]), shuffle=True, num_workers=2)
    dl_val = DataLoader(ds_val, batch_size=int(cfg["dl"]["batch_size"]), shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(cfg["dl"]["backbone"], num_classes=len(ds_train.classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["dl"]["lr"]))
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    out_path = cfg["dl"]["out_model_path"]
    ensure_dir(os.path.dirname(out_path))

    for epoch in range(1, int(cfg["dl"]["epochs"]) + 1):
        model.train()
        pbar = tqdm(dl_train, desc=f"Epoch {epoch}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))

        val_acc = evaluate(model, dl_val, device)
        print(f"[VAL] acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "class_to_idx": ds_train.class_to_idx,
                "img_size": img_size,
                "backbone": cfg["dl"]["backbone"],
            }, out_path)
            print(f"[SAVE] best model -> {out_path} (acc={best_acc:.4f})")

    print(f"[DONE] best val acc = {best_acc:.4f}")

if __name__ == "__main__":
    main()
