# action_detection (YOLO Tracking + 행동 분류) — Streamlit Demo

## 1) 설치
프로젝트 루트에서:

```bash
pip install -r requirements.txt
```

## 2) 데이터 준비 (옵션)
- `data/raw_videos/`에 mp4를 넣고,
- 또는 Streamlit 앱에서 업로드/YouTube URL로 시연할 수 있습니다.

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

## 참고: ckpt가 없을 때
처음 클론한 상태에서는 `outputs/models/`가 비어있어서 DL/ML 분류기 ckpt가 없습니다.
- Streamlit 사이드바에서 모드를 `tracking`으로 두면 (또는 `ckpt 없으면 분류 생략` 체크) YOLO 트래킹만으로도 데모를 실행할 수 있습니다.
- 행동 분류까지 하려면 아래 학습 파이프라인(3번)을 실행해 `outputs/models/action_classifier.pt` 또는 `outputs/models/action_ml.joblib`을 생성하세요.

## 폴더 구조
- `configs/` : 설정 파일
- `src/` : 데이터 생성/학습/데모 스크립트
- `outputs/models/` : 학습된 모델 저장 위치
- `outputs/demo/` : 결과 영상 저장 위치
