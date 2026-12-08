# 한국수어 영상 번역 · Korean Sign Language Translation

한국수어 영상을 입력받아 한국어 텍스트 시퀀스를 생성하는 산학 캡스톤 프로젝트입니다. 영상의 시공간 특징을 학습하는 3D-CvT 계열 인코더를 사용하고, 얼굴의 비수지 표현을 반영할 때는 FaceMesh 특징을 추가합니다.

## 모델과 코드

```mermaid
flowchart LR
    V[수어 영상] --> C[3D-CvT 영상 인코더]
    F[FaceMesh 좌표] --> L[얼굴 특징 인코더]
    C --> M[인코더 특징 시퀀스]
    L -. 선택 입력 .-> M
    M --> T[Transformer 디코더]
    T --> K[한국어 문자 시퀀스]
```

| 구성 | 동작 |
| --- | --- |
| [영상 인코더](sign_dual/cvt3d_encoder.py) | `Conv3d`로 프레임의 공간·시간 크기를 줄인 뒤 Transformer 두 단계로 특징 시퀀스를 만듭니다. |
| [FaceMesh 인코더](sign_dual/facemesh_encoder.py) | 프레임당 얼굴 랜드마크 468개의 3차원 좌표를 임베딩하고 프레임 간 문맥을 인코딩합니다. |
| [듀얼 인코더](sign_dual/dual_encoder.py) | 영상과 얼굴 특징을 토큰 축에서 이어 붙입니다. `proj` 옵션은 이어 붙인 특징에 선형 투영을 추가합니다. |
| [텍스트 디코더](sign_dual/nmt_decoder.py) | 인코더 특징을 참고해 문자 단위로 다음 토큰을 예측합니다. 추론은 greedy 또는 beam search를 지원합니다. |

기본 실행은 영상만 사용합니다. `--use_kpt`를 켜면 영상과 FaceMesh 좌표를 함께 사용합니다. 긴 영상은 `--use_sliding`으로 여러 구간으로 분할해 인코딩할 수 있습니다. 초기 영상 전용 실험 코드는 [`baselines/cvt3d/`](baselines/cvt3d/)에 있습니다.

## 데이터 준비

영상 파일과 형태소 JSON을 로컬에서 준비합니다. 인덱서가 공통 파일명으로 영상과 주석을 연결하고, 형태소의 `data[*].attributes[*].name`을 시간순으로 이어 학습 대상 문자열을 만듭니다. 동일 샘플의 여러 촬영 각도는 같은 분할에 배치됩니다.

FaceMesh를 사용하는 경우 영상과 프레임 순서가 일치하는 랜드마크 JSON을 준비합니다. 코드, 모델 정의, 실행 절차를 이 저장소에서 제공하며, 원본 영상·주석 데이터와 학습 체크포인트는 별도로 준비해야 합니다.

```bash
python sign_dual/dataset_index.py \
  --videos_dir dataset/videos \
  --morph_dir dataset/morphemes \
  --kpt_dir dataset/keypoints \
  --out_dir dataset/meta
```

## 실행

Python 3.11 가상환경을 만든 뒤 의존성을 설치합니다. GPU를 사용하는 경우 CUDA 환경에 맞는 PyTorch 배포판을 사용하세요. [PyTorch 설치 안내](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install -r requirements.txt
```

영상 전용 모델을 학습하고 검증 손실이 가장 낮은 체크포인트를 선택하는 예시입니다. 학습과 평가에서 동일한 프레임 수와 영상 크기를 사용합니다.

```bash
python sign_dual/train.py \
  --train_json dataset/meta/train.jsonl --val_json dataset/meta/val.jsonl \
  --save_dir runs/video --frames 16 --size 192

python sign_dual/evaluate_checkpoints.py \
  --val_json dataset/meta/val.jsonl --save_dir runs/video \
  --frames 16 --size 192

python sign_dual/infer.py \
  --video dataset/videos/sample.mp4 --ckpt runs/video/ckpt_best.pt \
  --vocab runs/video/vocab.json --frames 16 --size 192
```

학습은 `vocab.json`과 에폭별 체크포인트를 저장합니다. 평가는 검증 손실과 perplexity를 기록하고 `ckpt_best.pt`를 만듭니다. 듀얼 모델을 사용할 때는 학습·평가·추론 모두에 `--use_kpt`를 지정하고 `--fusion` 설정을 맞춥니다. 듀얼 추론에는 `--kpt_json`으로 입력 영상에 대응하는 좌표 파일을 전달합니다.
