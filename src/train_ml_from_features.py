from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

from utils import load_config, set_seed, ensure_dir

class ResNetFeature(nn.Module):
    def __init__(self, backbone: str = "resnet18"):
        super().__init__()
        if backbone == "resnet18":
            m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.feature = nn.Sequential(*list(m.children())[:-1])
            self.out_dim = m.fc.in_features
        else:
            raise ValueError("Unsupported backbone")
    def forward(self, x):
        z = self.feature(x)
        return z.flatten(1)

@torch.no_grad()
def extract_features(loader: DataLoader, feat_model: nn.Module, device: torch.device):
    feat_model.eval()
    X_list, y_list = [], []
    for x, y in loader:
        x = x.to(device)
        z = feat_model(x).cpu().numpy()
        X_list.append(z)
        y_list.append(y.numpy())
    return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)

def main(cfg_path: str = "configs/config.yaml") -> None:
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])

    img_size = int(cfg["img_size"])
    train_dir = "data/crops/train"
    val_dir = "data/crops/val"

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    ds_train = datasets.ImageFolder(train_dir, transform=tf)
    ds_val = datasets.ImageFolder(val_dir, transform=tf)

    dl_train = DataLoader(ds_train, batch_size=64, shuffle=False, num_workers=2)
    dl_val = DataLoader(ds_val, batch_size=64, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feat_model = ResNetFeature(cfg["dl"]["backbone"]).to(device)

    Xtr, ytr = extract_features(dl_train, feat_model, device)
    Xva, yva = extract_features(dl_val, feat_model, device)

    pca = PCA(n_components=min(128, Xtr.shape[1]), random_state=cfg["seed"])
    Xtr_p = pca.fit_transform(Xtr)
    Xva_p = pca.transform(Xva)

    models_dict = {
        "logreg": LogisticRegression(max_iter=2000),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "rf": RandomForestClassifier(n_estimators=300, random_state=cfg["seed"]),
    }

    best_name, best_acc, best_model = None, -1, None
    reports = []

    for name, m in models_dict.items():
        m.fit(Xtr_p, ytr)
        pred = m.predict(Xva_p)
        acc = accuracy_score(yva, pred)
        rep = classification_report(yva, pred, target_names=ds_train.classes, digits=4)
        reports.append((name, acc, rep))
        print(f"[{name}] val acc = {acc:.4f}")
        if acc > best_acc:
            best_acc, best_name, best_model = acc, name, m

    out_model = cfg["ml"]["out_model_path"]
    out_report = cfg["ml"]["out_report_path"]
    ensure_dir(os.path.dirname(out_model))

    joblib.dump({
        "pca": pca,
        "model": best_model,
        "model_name": best_name,
        "class_to_idx": ds_train.class_to_idx,
        "classes": ds_train.classes
    }, out_model)

    with open(out_report, "w", encoding="utf-8") as f:
        for name, acc, rep in reports:
            f.write(f"== {name} | val acc={acc:.4f} ==\n{rep}\n\n")
        f.write(f"[BEST] {best_name} acc={best_acc:.4f}\n")

    print(f"[SAVE] best ML -> {out_model}")
    print(f"[SAVE] report -> {out_report}")

if __name__ == "__main__":
    main()
