from __future__ import annotations
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
import joblib
from ultralytics import YOLO
from tqdm import tqdm

from utils import load_config, ensure_dir

def load_dl(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    backbone = ckpt["backbone"]
    if backbone == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(ckpt["class_to_idx"]))
    else:
        raise ValueError("Unsupported backbone")
    m.load_state_dict(ckpt["model_state"])
    idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
    return m, idx_to_class, ckpt["img_size"]

@torch.no_grad()
def predict_dl(model, idx_to_class, tf, crop_bgr, device):
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = tf(crop_rgb).unsqueeze(0).to(device)
    logits = model(x)
    pred = int(logits.argmax(dim=1).item())
    return idx_to_class[pred]

class ResNetFeature(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature = nn.Sequential(*list(m.children())[:-1])
    def forward(self, x):
        z = self.feature(x)
        return z.flatten(1)

@torch.no_grad()
def predict_ml(bundle, feat_model, tf, crop_bgr, device):
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = tf(crop_rgb).unsqueeze(0).to(device)
    z = feat_model(x).cpu().numpy()
    z = bundle["pca"].transform(z)
    pred = int(bundle["model"].predict(z)[0])
    return bundle["classes"][pred]

def main(cfg_path: str = "configs/config.yaml") -> None:
    cfg = load_config(cfg_path)
    use = cfg["demo"]["use"]

    yolo = YOLO(cfg["yolo_model"])

    in_video = cfg["demo"]["in_video"]
    out_video = cfg["demo"]["out_video"]
    ensure_dir(os.path.dirname(out_video))

    cap = cv2.VideoCapture(in_video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {in_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, fps, (w, h))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if use == "dl":
        dl_model, idx_to_class, img_size = load_dl(cfg["dl"]["out_model_path"])
        dl_model = dl_model.to(device).eval()
        tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    elif use == "ml":
        bundle = joblib.load(cfg["ml"]["out_model_path"])
        feat_model = ResNetFeature().to(device).eval()
        img_size = int(cfg["img_size"])
        tf = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    else:
        raise ValueError("demo.use must be 'dl' or 'ml'")

    pbar = tqdm(total=total, desc="Demo rendering")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo.track(
            source=frame,
            persist=True,
            conf=float(cfg["track_conf"]),
            iou=float(cfg["track_iou"]),
            classes=[0],
            verbose=False
        )
        r = results[0]

        if r.boxes is not None and len(r.boxes) > 0:
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().astype(int).tolist()
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(w - 1, x2); y2 = min(h - 1, y2)

                crop = frame[y1:y2, x1:x2]
                tid = -1
                if b.id is not None:
                    tid = int(b.id[0].item())

                if use == "dl":
                    label = predict_dl(dl_model, idx_to_class, tf, crop, device)
                else:
                    label = predict_ml(bundle, feat_model, tf, crop, device)

                if label is None:
                    continue

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"id{tid}:{label}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        writer.write(frame)
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()
    print(f"[DONE] Saved demo video -> {out_video}")

if __name__ == "__main__":
    main()
