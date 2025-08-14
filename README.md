# Multi‑Perspective Describe & Infer — with InstructBLIP FLAN‑T5‑XL

**이미지 → (Analyst/Narrator/Detective) 3개 캡션 → 텍스트만으로 최종 추론(A/B/C/D)**  
두 단계 파이프라인을 InstructBLIP‑XL로 구성한 프로젝트입니다.

<p align="center">
  <img src="https://img.shields.io/badge/Transformers-4.41.x-blue" />
  <img src="https://img.shields.io/badge/PyTorch-2.1.x-orange" />
  <img src="https://img.shields.io/badge/Python-3.10-green" />
</p>

## Overview
```
[Image]
  ├─ Analyst caption  → 객관적 객체/속성
  ├─ Narrator caption → 장면/활동/상호작용
  └─ Detective caption→ 맥락/의도/결말 추론
        │
        ▼
(3 captions + Q/A choices) → Final reasoning → A/B/C/D
```
- Backbone: `Salesforce/instructblip-flan-t5-xl` (Vision Encoder + Q‑Former + **FLAN‑T5‑XL**)
- Key idea: **Final step uses a dummy white image**, forcing **LLM‑centric textual reasoning** on the 3 captions.

## Folder Layout
```
.
├─ code/                  # inference.py (사용자 제공)
├─ data/                  # test.csv, sample_submission.csv (not included)
├─ model/
│  └─ Salesforce/
│     └─ instructblip-flan-t5-xl/        # local weights
├─ slides/
│  └─ (project_presentation.pdf)
├─ scripts/
│  ├─ download_packages.sh
│  └─ download_packages.ps1
├─ packages/              # (optional) offline wheels
├─ requirements.txt
└─ README.md
```

## Data & Run
- `data/test.csv` : `img_path, Question, A, B, C, D`
- `data/sample_submission.csv` : `ID, answer`

```bash
python ./code/inference.py
# → ./submission.csv
```

## Notes
- **Zero‑shot inference only** (no fine‑tuning).  
- Deterministic generation: `do_sample=False`, small `max_new_tokens`.
- Post‑processing: regex extraction for `A/B/C/D` with a safe fallback.

## Slides
- See `slides/` for a concise visual summary of the pipeline and key decisions.


## Contact
- Email / GitHub / Blog links
