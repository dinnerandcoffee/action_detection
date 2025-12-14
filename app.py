import os
import time
import tempfile
import cv2
import streamlit as st

import torch
import torch.nn as nn
from torchvision import transforms, models
import joblib
from ultralytics import YOLO
try:
    from yt_dlp import YoutubeDL
except Exception:
    YoutubeDL = None

# 프로젝트 루트는 이 파일이 있는 폴더
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(PROJECT_ROOT, "outputs", "models")
DEMO_DIR = os.path.join(PROJECT_ROOT, "outputs", "demo")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DEMO_DIR, exist_ok=True)

# ----------------------------
# DL/ML 로딩
# ----------------------------
def load_dl(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    backbone = ckpt.get("backbone", "resnet18")

    if backbone == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(ckpt["class_to_idx"]))
    else:
        raise ValueError("Unsupported backbone")

    m.load_state_dict(ckpt["model_state"])
    idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}
    img_size = int(ckpt.get("img_size", 224))
    return m, idx_to_class, img_size


class ResNetFeature(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.feature = nn.Sequential(*list(m.children())[:-1])

    def forward(self, x):
        z = self.feature(x)
        return z.flatten(1)


@torch.no_grad()
def predict_dl(model, idx_to_class, tf, crop_bgr, device):
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = tf(crop_rgb).unsqueeze(0).to(device)
    logits = model(x)
    pred = int(logits.argmax(dim=1).item())
    return idx_to_class[pred]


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

def resolve_path(path: str) -> str:
    path = (path or "").strip()
    if not path:
        return path
    if os.path.isabs(path):
        return path
    candidate = os.path.join(PROJECT_ROOT, path)
    if os.path.exists(candidate):
        return candidate
    return path

def download_youtube(url: str, tmpdir: str) -> tuple[str, str]:
    if YoutubeDL is None:
        raise RuntimeError("yt-dlp가 설치되어 있지 않습니다. `pip install -r requirements.txt`를 먼저 실행하세요.")

    url = (url or "").strip()
    if not url:
        raise ValueError("YouTube URL is empty")

    ydl_opts = {
        "outtmpl": os.path.join(tmpdir, "youtube_%(id)s.%(ext)s"),
        "format": "best[ext=mp4][acodec!=none][vcodec!=none]/best[acodec!=none][vcodec!=none]",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError("yt-dlp returned empty info")
        if isinstance(info, dict) and "entries" in info and info["entries"]:
            info = next(iter(info["entries"]))
        path = ydl.prepare_filename(info)
        title = (info or {}).get("title") or "youtube"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Downloaded file not found: {path}")
    return path, title


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="action_detection", layout="wide")
st.title("🎥 action_detection: YOLO Tracking + 행동 분류 (DL/ML)")

with st.sidebar:
    st.header("입력")
    local_path = st.text_input("로컬 mp4 경로(선택)", value="")
    youtube_url = st.text_input("또는 YouTube URL(선택)", value="")
    uploaded = st.file_uploader("또는 mp4 업로드", type=["mp4", "mov", "mkv"])

    st.divider()
    st.header("YOLO")
    yolo_model_name = st.text_input("YOLO 모델", value="yolov8n.pt")
    conf = st.slider("conf", 0.1, 0.9, 0.35, 0.05)
    iou = st.slider("iou", 0.1, 0.9, 0.5, 0.05)

    st.divider()
    st.header("분류기")
    mode = st.selectbox("모드", ["tracking", "dl", "ml"], index=0)
    allow_missing_ckpt = st.checkbox("ckpt 없으면 분류 생략(트래킹만)", value=True)
    dl_ckpt = st.text_input("DL ckpt 경로", value=os.path.join(MODELS_DIR, "action_classifier.pt"))
    ml_ckpt = st.text_input("ML ckpt 경로", value=os.path.join(MODELS_DIR, "action_ml.joblib"))

    st.divider()
    st.header("데모 옵션")
    fps_limit = st.slider("표시 FPS(데모용)", 1, 15, 6)
    max_frames = st.number_input("최대 처리 프레임(0=무제한)", min_value=0, value=400, step=50)
    save_out = st.checkbox("결과 영상 저장", value=True)
    out_name = st.text_input("저장 파일명", value="demo_out.mp4")

run_btn = st.button("▶️ 실행")

if run_btn:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.info(f"Device: {device}")

    # 1) 비디오 준비
    tmpdir = tempfile.mkdtemp()
    video_path = None

    if uploaded is not None:
        video_path = os.path.join(tmpdir, uploaded.name)
        with open(video_path, "wb") as f:
            f.write(uploaded.read())
        st.success("업로드 비디오 준비 완료")
    elif youtube_url.strip():
        with st.spinner("YouTube 다운로드 중..."):
            try:
                video_path, title = download_youtube(youtube_url, tmpdir)
                st.success(f"YouTube 다운로드 완료: {title}")
            except Exception as e:
                st.error(f"YouTube 다운로드 실패: {e}")
                st.stop()
    elif local_path.strip():
        if not os.path.exists(local_path.strip()):
            st.error("로컬 경로가 존재하지 않습니다.")
            st.stop()
        video_path = local_path.strip()
        st.success("로컬 비디오 경로 사용")
    else:
        st.error("mp4 업로드 또는 로컬 경로 입력 중 하나는 필요합니다.")
        st.stop()

    # 2) 모델 로드
    with st.spinner("YOLO 로딩..."):
        yolo_path = resolve_path(yolo_model_name)
        yolo = YOLO(yolo_path)

    tf = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    mode_effective = mode
    dl_model = None
    idx_to_class = None
    bundle = None
    feat_model = None

    if mode == "dl":
        dl_ckpt = resolve_path(dl_ckpt)
        if not os.path.exists(dl_ckpt):
            msg = f"DL ckpt가 없습니다: {dl_ckpt}"
            if allow_missing_ckpt:
                st.warning(msg + " — 분류를 생략하고 트래킹만 실행합니다.")
                mode_effective = "tracking"
            else:
                st.error(msg)
                st.stop()
        else:
            with st.spinner("DL 분류기 로딩..."):
                try:
                    dl_model, idx_to_class, img_size = load_dl(dl_ckpt)
                    dl_model = dl_model.to(device).eval()
                    tf = transforms.Compose([
                        transforms.ToPILImage(),
                        transforms.Resize((img_size, img_size)),
                        transforms.ToTensor(),
                    ])
                except Exception as e:
                    msg = f"DL ckpt 로딩 실패: {e}"
                    if allow_missing_ckpt:
                        st.warning(msg + " — 분류를 생략하고 트래킹만 실행합니다.")
                        mode_effective = "tracking"
                    else:
                        st.error(msg)
                        st.stop()
    elif mode == "ml":
        ml_ckpt = resolve_path(ml_ckpt)
        if not os.path.exists(ml_ckpt):
            msg = f"ML ckpt가 없습니다: {ml_ckpt}"
            if allow_missing_ckpt:
                st.warning(msg + " — 분류를 생략하고 트래킹만 실행합니다.")
                mode_effective = "tracking"
            else:
                st.error(msg)
                st.stop()
        else:
            with st.spinner("ML 모델 로딩..."):
                try:
                    bundle = joblib.load(ml_ckpt)
                    feat_model = ResNetFeature().to(device).eval()
                except Exception as e:
                    msg = f"ML ckpt 로딩 실패: {e}"
                    if allow_missing_ckpt:
                        st.warning(msg + " — 분류를 생략하고 트래킹만 실행합니다.")
                        mode_effective = "tracking"
                    else:
                        st.error(msg)
                        st.stop()

    # 3) 프레임 처리
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("비디오를 열 수 없습니다.")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(DEMO_DIR, out_name)
    writer = None
    if save_out:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_area = st.empty()
    status = st.empty()
    delay = 1.0 / float(fps_limit)

    processed = 0
    start_t = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO track: 사람 class=0
        results = yolo.track(
            source=frame,
            persist=True,
            conf=float(conf),
            iou=float(iou),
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

                if mode_effective == "dl":
                    label = predict_dl(dl_model, idx_to_class, tf, crop, device)
                elif mode_effective == "ml":
                    label = predict_ml(bundle, feat_model, tf, crop, device)
                else:
                    label = "person"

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

        if writer is not None:
            writer.write(frame)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_area.image(frame_rgb, channels="RGB", use_container_width=True)

        processed += 1
        elapsed = time.time() - start_t
        status.write(f"프레임: {processed} | 경과 {elapsed:.1f}s")

        if max_frames and processed >= int(max_frames):
            break

        time.sleep(delay)

    cap.release()
    if writer is not None:
        writer.release()

    if save_out and os.path.exists(out_path):
        st.success(f"✅ 완료! 결과 영상 저장: {out_path}")
        with open(out_path, "rb") as f:
            st.download_button("📥 결과 영상 다운로드", f, file_name=os.path.basename(out_path))
    else:
        st.success("✅ 완료!")
