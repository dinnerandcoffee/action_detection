# action_detection (YOLO Tracking + 행동 분류) — Streamlit Demo

## 1) 설치
프로젝트 루트에서:

```bash
pip install -r requirements.txt
```

## 2) 데이터 준비 (옵션)
- `data/raw_videos/`에 mp4를 넣고,
- 또는 Streamlit 앱에서 업로드로 시연할 수 있습니다.

## 3) (선택) 학습 파이프라인
프로젝트 루트에서:

```bash
python src/crop_from_video.py
# _unlabeled를 클래스 폴더로 이동 후
python src/train_classifier.py
python src/train_ml_from_features.py
```

## 4) Streamlit 실행
프로젝트 루트에서:

```bash
streamlit run app.py
```

## 폴더 구조
- `configs/` : 설정 파일
- `src/` : 데이터 생성/학습/데모 스크립트
- `outputs/models/` : 학습된 모델 저장 위치
- `outputs/demo/` : 결과 영상 저장 위치
