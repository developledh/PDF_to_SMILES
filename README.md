# PDF → SMILES + HOMO/LUMO Pipeline

유기 태양전지(NFA, Non-Fullerene Acceptor) 논문 PDF에서 분자 구조(SMILES)와 에너지 준위(HOMO/LUMO)를 자동 추출하는 파이프라인입니다.

---

## 3단계 워크플로우

```
┌─────────────────────────────────────────────────────────────────┐
│  Stage 1: PDF → 구조식 이미지 검출                              │
│  PyMuPDF 렌더링 → 내장 이미지 추출 + 벡터 경로 스캔            │
│  → 백색도 / 엣지밀도 / 윤곽비 기반 휴리스틱 분류기             │
├─────────────────────────────────────────────────────────────────┤
│  Stage 2: 구조식 이미지 → SMILES                               │
│  MolScribe (primary) → DECIMER (fallback) → RDKit 검증         │
├─────────────────────────────────────────────────────────────────┤
│  Stage 3: HOMO / LUMO 추출 (4단계 cascade)                     │
│  1) PDF 전역 pre-pass: pdfplumber 표 파싱                       │
│  2) Claude Vision으로 이미지 기반 표 추출 (전체 PDF 스캔)       │
│  3) 같은 페이지 OCR 텍스트 패턴 매칭                            │
│  4) Claude Vision per-page fallback                             │
└─────────────────────────────────────────────────────────────────┘
```

출력 CSV 컬럼: `molecule_name`, `smiles`, `homo`, `lumo`, `homo_source`, `lumo_source`, `confidence_smiles`, `valid_smiles`, `num_atoms`, `mol_weight`, ...

---

## 설치

### 0. 환경 요구사항

| 항목 | 버전 |
|------|------|
| Python | 3.10 ~ 3.11 |
| OS | macOS (Apple Silicon MPS) / Linux (CUDA) / CPU |
| Tesseract | 4.x 이상 |

### 1. Tesseract 설치

```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
```

### 2. Python 가상환경 + 패키지 설치

```bash
python3.11 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# MolScribe의 onmt 의존성 패치 (필수)
pip install torchtext==0.5.0 --no-deps
pip install sentencepiece
```

### 3. Claude API 키 설정 (HOMO/LUMO 추출 품질 향상)

```bash
cp .env.example .env
# .env 파일에 ANTHROPIC_API_KEY=sk-ant-... 입력
```

또는 실행 전 환경변수로 설정:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

> Claude API 키 없이도 동작하지만 HOMO/LUMO 추출률이 낮아집니다.

---

## 사용법

### 기본 실행

```bash
# PDF 파일을 pdfs/ 폴더에 넣고 실행
mkdir -p pdfs output
cp /path/to/your_paper.pdf pdfs/

python main.py
```

결과는 `output/results.csv`에 저장됩니다.

### 전체 옵션

```bash
python main.py \
    --pdf-dir  pdfs/           \  # PDF 폴더 경로 (기본: pdfs/)
    --output   output/results.csv \  # 출력 CSV 경로
    --device   mps             \  # mps (Apple Silicon) | cpu | cuda
    --skip-decimer             \  # DECIMER fallback 비활성화 (빠름)
    --no-cache                 \  # OCR 캐시 무시 (재처리)
    --min-conf 0.3             \  # 최소 SMILES 신뢰도 필터
    --verbose                     # 디버그 로그 출력
```

### 결과 필터링 (완전한 레코드만)

```bash
# SMILES + 분자명 + HOMO + LUMO 모두 있는 레코드만 남김
python filter_results.py output/results.csv output/results_clean.csv
```

---

## 설정 튜닝 (`config.py`)

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| `PAGE_RENDER_DPI` | `300` | 렌더링 해상도. 높을수록 OCR 품질 ↑, 속도 ↓ |
| `STRUCTURE_SCORE_THRESHOLD` | `0.45` | 구조 검출 임계값. 낮추면 더 많이 검출 (오탐 증가) |
| `MAX_PROXIMITY_PX` | `200` | 분자명↔구조 매칭 최대 픽셀 거리 |
| `HOMO_LUMO_SEARCH_PX` | `400` | HOMO/LUMO 텍스트 검색 반경 |
| `VECTOR_SCAN_ENABLED` | `True` | 벡터 PDF 구조 스캔 활성화 |
| `CLAUDE_VISION_ENABLED` | `True` | Claude Vision HOMO/LUMO 추출 활성화 |
| `CLAUDE_MODEL` | `claude-opus-4-6` | 사용할 Claude 모델 |
| `DEDUP_TANIMOTO_THRESHOLD` | `0.95` | 중복 제거 Tanimoto 유사도 임계값 |

---

## 파일 구조

```
PDF_to_SMILES/
├── main.py               # 메인 실행 파일 (파이프라인 오케스트레이터)
├── config.py             # 전체 설정값 (여기서 파라미터 조정)
├── filter_results.py     # 결과 후처리 필터
│
├── pdf_processor.py      # PyMuPDF: PDF 열기 / 렌더링 / 이미지 추출
├── structure_detector.py # 구조식 검출 (휴리스틱 분류기 + 벡터 스캔)
├── ocr_extractor.py      # Tesseract OCR + pdfplumber 표 추출
├── spatial_matcher.py    # 구조↔분자명↔HOMO/LUMO 공간 매칭
├── smiles_converter.py   # MolScribe / DECIMER SMILES 변환
├── smiles_validator.py   # RDKit SMILES 검증 / 정규화
├── csv_exporter.py       # 결과 CSV 저장 + 중복 제거
├── claude_extractor.py   # Claude Vision API 기반 데이터 추출
│
├── requirements.txt      # Python 의존성
├── .env.example          # API 키 설정 예시
└── PDF_to_SMILES_Colab.ipynb  # Google Colab 버전 (팀 공유용)
```

---

## Google Colab에서 실행

GPU가 없거나 빠르게 테스트하고 싶을 때:

1. `PDF_to_SMILES_Colab.ipynb`를 Google Colab에 업로드
2. 런타임 → 런타임 유형 변경 → **T4 GPU** 선택
3. 상단부터 순서대로 셀 실행

---

## 논문 유형별 권장 설정

| 논문 유형 | 권장 설정 | 참고 |
|-----------|-----------|------|
| **단일 논문** (개별 실험) | 기본값 | HOMO/LUMO가 구조 근처에 위치 → 높은 추출률 |
| **리뷰 논문** | `HOMO_LUMO_SEARCH_PX=800`, Claude API 필수 | 구조↔데이터 페이지 분리 |
| **스캔 PDF** (이미지) | `--no-cache`, DPI=400 | pdfplumber 표 추출 불가 → Claude Vision 필수 |
| **2단 컬럼 PDF** | 기본값 | OCR은 양쪽 컬럼 섞임, 공간 매칭으로 보완 |

---

## 출력 CSV 컬럼 설명

| 컬럼 | 설명 |
|------|------|
| `molecule_name` | OCR로 추출한 분자 약어 (예: Y6, ITIC, DPNDI) |
| `smiles` | RDKit 정규화된 canonical SMILES |
| `homo` | HOMO 에너지 준위 (eV) |
| `lumo` | LUMO 에너지 준위 (eV) |
| `homo_source` | 추출 방법: `global_table` / `claude_table` / `ocr_text` / `claude_vision` |
| `confidence_smiles` | MolScribe 신뢰도 (0~1) |
| `valid_smiles` | RDKit 유효성 검사 통과 여부 |
| `num_atoms` | 원자 수 |
| `mol_weight` | 분자량 (g/mol) |
| `source_pdf` | 원본 PDF 파일명 |
| `page_num` | 추출된 페이지 번호 |
| `homo_lumo_plausible` | HOMO/LUMO 범위 및 물리적 타당성 |

---

## 문제 해결

**구조가 하나도 검출 안 됨**
```python
# config.py
STRUCTURE_SCORE_THRESHOLD = 0.30  # 기본값 0.45에서 낮춤
MIN_FIGURE_WIDTH_PX = 60          # 기본값 80에서 낮춤
```

**HOMO/LUMO가 추출 안 됨**
```bash
# 1. Claude API 키 설정 확인
export ANTHROPIC_API_KEY="sk-ant-..."

# 2. 검색 반경 넓히기 (config.py)
HOMO_LUMO_SEARCH_PX = 600
```

**MolScribe 로드 실패**
```bash
pip install torchtext==0.5.0 --no-deps
pip install sentencepiece
```

**속도가 너무 느림**
```bash
# DECIMER 비활성화 + GPU 사용
python main.py --skip-decimer --device mps   # Apple Silicon
python main.py --skip-decimer --device cuda  # NVIDIA GPU
```

---

## 라이선스

연구 목적 사용. MolScribe, RDKit, Tesseract 각 라이선스 참조.
