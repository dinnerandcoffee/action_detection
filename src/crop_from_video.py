from __future__ import annotations
import os
import cv2
import time
import random
from ultralytics import YOLO
from tqdm import tqdm

from utils import load_config, set_seed, ensure_dir, pick_train_or_val

def main(cfg_path: str = "configs/config.yaml") -> None:
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])

    video_path = cfg["crop"]["video_path"]
    out_train = cfg["crop"]["out_dir_train"]
    out_val = cfg["crop"]["out_dir_val"]

    # 임시 폴더: 먼저 unlabelled로 저장 → 사람이 라벨 폴더로 옮김
    unlabel_train = os.path.join(out_train, "_unlabeled")
    unlabel_val = os.path.join(out_val, "_unlabeled")
    ensure_dir(unlabel_train)
    ensure_dir(unlabel_val)

    yolo = YOLO(cfg["yolo_model"])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    every_n = int(cfg["crop"]["every_n_frames"])
    min_area = int(cfg["crop"]["min_box_area"])
    val_ratio = float(cfg["crop"]["val_ratio"])

    frame_idx = 0
    saved = 0

    pbar = tqdm(total=total, desc="Cropping persons")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % every_n != 0:
            frame_idx += 1
            pbar.update(1)
            continue

        # YOLO tracking: 사람 class=0 (COCO에서 person=0)
        results = yolo.track(
            source=frame,
            persist=True,
            conf=float(cfg["track_conf"]),
            iou=float(cfg["track_iou"]),
            classes=[0],
            verbose=False
        )

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            frame_idx += 1
            pbar.update(1)
            continue

        h, w = frame.shape[:2]

        for b in r.boxes:
            xyxy = b.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy.tolist()
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w - 1, x2); y2 = min(h - 1, y2)

            area = (x2 - x1) * (y2 - y1)
            if area < min_area:
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            split = pick_train_or_val(val_ratio)
            out_dir = unlabel_val if split == "val" else unlabel_train

            tid = -1
            if b.id is not None:
                tid = int(b.id[0].item())

            ts = int(time.time() * 1000)
            fname = f"f{frame_idx:06d}_id{tid}_{ts}_{random.randint(0,9999):04d}.jpg"
            cv2.imwrite(os.path.join(out_dir, fname), crop)
            saved += 1

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    print(f"[DONE] Saved crops: {saved}")
    print("Next: move images from train/_unlabeled and val/_unlabeled into class folders:")
    print("  train/standing, train/walking, train/sitting, train/falling (and same for val)")

if __name__ == "__main__":
    main()
