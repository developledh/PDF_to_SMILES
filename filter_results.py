"""
filter_results.py
-----------------
완전한 레코드만 남기는 후처리 필터.

조건 (하나라도 불충족 시 제거):
  1. valid_smiles == True
  2. smiles (canonical)가 존재하고 wildcard(*) 없음
  3. molecule_name이 존재하고 실제 분자명처럼 보임
  4. homo 값이 존재하고 유효 범위 내 (-7.0 ~ -4.0 eV)
  5. lumo 값이 존재하고 유효 범위 내 (-5.0 ~ -2.0 eV)
  6. homo < lumo (물리적으로 HOMO < LUMO)
  7. num_atoms >= 10 (너무 작은 분자 제거)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

import config

# ─── 분자명 정제 ─────────────────────────────────────────────────────────────

# PCE%, EQE%, 효율 수치 패턴 제거: "(25.0%)", "(13.73%)", ...
_PCT_RE  = re.compile(r"\s*\([\d.]+\s*%[^)]*\)")
# 앞뒤 따옴표/공백/특수 제거
_CLEAN_RE = re.compile(r'^["\'`\s\-]+|["\'`\s\-]+$')
# figure caption noise: 숫자+공백+소문자 단어로 시작하는 앞부분 제거
_CAPTION_PREFIX_RE = re.compile(r'^[\d\s"\'(\\]+')


def clean_molecule_name(name: str) -> str:
    """
    OCR로 오염된 분자명에서 진짜 분자 약어를 추출한다.
    예) '"4 on 2FBT2NDI (20.1%) (\\ aw'  →  '2FBT2NDI'
         'DPNDI (25.0%'                   →  'DPNDI'
    """
    if not isinstance(name, str):
        return ""
    # 1. PCE 수치 제거
    name = _PCT_RE.sub("", name)
    # 2. 앞뒤 노이즈 제거
    name = _CLEAN_RE.sub("", name)
    # 3. 공백 기준으로 분리 후 NFA 패턴 토큰 선택
    tokens = name.split()
    nfa_tokens = [t for t in tokens if re.search(r'[A-Z]{2,}|[A-Z]\d', t)]
    if nfa_tokens:
        return nfa_tokens[0]
    return name.strip()


# ─── 분자명 품질 필터 ─────────────────────────────────────────────────────────

# 쓰레기 OCR 패턴: 공백이 많거나, 소문자 단어만 있거나, 특수문자 과다
_GARBAGE_RE = re.compile(
    r"^[a-z\s]+$"           # 전부 소문자 → 영문 문장 조각
    r"|[%\\()\[\]{}<>]{2,}" # 특수문자 2개 이상 연속
    r"|\d{4,}"               # 숫자 4자리 이상 (연도, 인덱스)
    r"|^\W+$"                # 전부 비문자
)

_MIN_NAME_LEN = 2
_MAX_NAME_LEN = 40
_MAX_SPACES   = 2           # 분자명에 공백 2개 초과 → 문장으로 판단


def _is_real_molecule_name(name: str) -> bool:
    if not isinstance(name, str) or not name.strip():
        return False
    name = name.strip()
    if len(name) < _MIN_NAME_LEN or len(name) > _MAX_NAME_LEN:
        return False
    if name.count(" ") > _MAX_SPACES:
        return False
    if _GARBAGE_RE.search(name):
        return False
    return True


# ─── 필터 함수 ────────────────────────────────────────────────────────────────

def filter_complete(df: pd.DataFrame) -> pd.DataFrame:
    """모든 조건을 충족하는 레코드만 반환. 분자명은 정제 후 판단."""
    df = df.copy()
    # 분자명 정제 (원본 컬럼은 유지, 별도 컬럼 사용)
    df["_clean_name"] = df["molecule_name"].apply(
        lambda n: clean_molecule_name(n) if isinstance(n, str) else ""
    )

    mask = (
        # 1. SMILES 유효성
        (df["valid_smiles"] == True)
        # 2. canonical SMILES 존재 + wildcard/fragment 없음
        & df["smiles"].notna()
        & ~df["smiles"].astype(str).str.contains(r"\*", regex=False)
        & ~df["smiles"].astype(str).str.contains(r"\.", regex=False)  # 혼합물(.) 제거
        # 3. 정제된 분자명 품질
        & df["_clean_name"].apply(_is_real_molecule_name)
        # 4. HOMO 존재 및 범위
        & df["homo"].notna()
        & df["homo"].between(config.HOMO_MIN_EV, config.HOMO_MAX_EV)
        # 5. LUMO 존재 및 범위
        & df["lumo"].notna()
        & df["lumo"].between(config.LUMO_MIN_EV, config.LUMO_MAX_EV)
        # 6. 물리적 순서 (HOMO < LUMO)
        & (df["homo"] < df["lumo"])
        # 7. 분자 크기 (atoms >= 10)
        & (df["num_atoms"].fillna(0) >= 10)
    )
    result = df[mask].copy()
    # 정제된 이름으로 덮어쓰기
    result["molecule_name"] = result["_clean_name"]
    result.drop(columns=["_clean_name"], inplace=True)
    return result


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main(input_csv: str, output_csv: str | None = None) -> None:
    df = pd.read_csv(input_csv)
    before = len(df)

    clean = filter_complete(df)

    if output_csv is None:
        stem = Path(input_csv).stem
        output_csv = str(Path(input_csv).parent / f"{stem}_clean.csv")

    clean.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"원본:    {before:>4}개")
    print(f"필터 후: {len(clean):>4}개  ({before - len(clean)}개 제거)")
    print(f"저장:    {output_csv}")

    if len(clean) > 0:
        print()
        print(clean[[
            "molecule_name", "homo", "lumo", "homo_source", "lumo_source",
            "smiles", "num_atoms", "mol_weight", "source_pdf", "page_num"
        ]].to_string(index=False))


if __name__ == "__main__":
    inp = sys.argv[1] if len(sys.argv) > 1 else "output/results.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else None
    main(inp, out)
