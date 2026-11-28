"""Shared fixtures: sample data generators + test-mode environment."""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

# Test-mode env (fast runs) — must be set before app.core.config is imported
os.environ.setdefault("AUTOMODEL_TEST", "1")
os.environ.setdefault("AUTOMODEL_MAX_EPOCHS", "2")
os.environ.setdefault("AUTOMODEL_LORA_EPOCHS", "1")
os.environ.setdefault("AUTOMODEL_SCRATCH_EPOCHS", "1")
os.environ.setdefault("AUTOMODEL_SCRATCH_STEPS", "120")
os.environ.setdefault("AUTOMODEL_MAX_SEQ_LEN", "256")
os.environ.setdefault("AUTOMODEL_HF_SEARCH", "0")  # deterministic: no network in tests
# Keep the Qwen 2.5 context engine ON (models are cached locally) — it is part
# of the spec. Set AUTOMODEL_FORCE_RULES=1 to skip it.

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Sample data generators
# ---------------------------------------------------------------------------


def make_diabetes_csv(path: Path, rows: int = 300, seed: int = 42) -> Path:
    """Realistic diabetes dataset: glucose, BMI, age, blood_pressure, insulin, outcome."""
    rng = random.Random(seed)
    records = []
    for _ in range(rows):
        age = rng.randint(18, 80)
        bmi = round(rng.gauss(28, 5), 1)
        glucose = round(rng.gauss(112, 34), 1)
        blood_pressure = round(rng.gauss(74, 11), 1)
        insulin = round(max(0, rng.gauss(110, 75)), 1)
        risk = (0.22 * (glucose - 100) / 34 + 0.25 * (bmi - 25) / 5
                + 0.15 * (age - 40) / 20 + 0.1 * (blood_pressure - 72) / 11)
        outcome = 1 if (risk + rng.gauss(0, 0.45)) > 0.05 else 0
        rec = {"glucose": glucose, "bmi": bmi, "age": age,
               "blood_pressure": blood_pressure, "insulin": insulin, "outcome": outcome}
        # Inject ~4% missing values + a few duplicates
        if rng.random() < 0.04:
            rec[rng.choice(["glucose", "bmi", "insulin"])] = None
        records.append(rec)
    # exact duplicates
    records += records[:5]
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)
    return path


def make_medical_qa_jsonl(path: Path, rows: int = 120, seed: int = 7) -> Path:
    """Medical FAQ instruction-QA dataset (jsonl)."""
    from app.core.data_sources import _MEDICAL_QA
    rng = random.Random(seed)
    templates = [
        ("{q}", "{a}"),
        ("Can you explain: {q}", "{a}"),
        ("Please answer: {q}", "{a}"),
        ("I have a question. {q}", "{a}"),
        ("What is the answer to: {q}?", "{a}"),
    ]
    records = []
    i = 0
    while len(records) < rows:
        q, a = _MEDICAL_QA[i % len(_MEDICAL_QA)]
        tpl = templates[i % len(templates)]
        records.append({
            "instruction": tpl[0].format(q=q.rstrip("?").strip()),
            "input": "",
            "output": tpl[1].format(a=a.strip()),
        })
        i += 1
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def make_policy_pdf_bytes() -> bytes:
    """Build the policy manual PDF as raw bytes (manual PDF construction)."""
    sections = [
        ("Employee Leave Policy",
         "All full-time employees are entitled to 20 days of paid annual leave per calendar year. "
         "Leave must be requested at least 14 days in advance through the HR portal. "
         "Carried-over leave is capped at 5 days and must be used by March 31 of the following year. "
         "Sick leave is unlimited for the first 5 days per year, after which a doctor's note is required. "
         "Parental leave is 16 weeks fully paid for primary caregivers and 4 weeks for secondary caregivers."),
        ("Expense Reimbursement Policy",
         "Business travel expenses must be submitted within 30 days of the trip. "
         "Meals are reimbursed at 50 percent up to 75 dollars per day. "
         "Airfare must be booked in economy class unless a manager approves an exception. "
         "Hotel rates above 180 dollars per night require prior approval from the finance team. "
         "All receipts must be uploaded as PDF or image files; cash payments are not reimbursable."),
        ("Data Security Policy",
         "All company laptops must use full-disk encryption and a strong password of at least 12 characters. "
         "Employees must not store customer data on personal devices or unapproved cloud services. "
         "Security incidents must be reported to the security team within 24 hours of discovery. "
         "Access to production systems follows the principle of least privilege and is reviewed quarterly. "
         "Remote access requires multi-factor authentication without exception."),
        ("Code of Conduct",
         "Employees must treat colleagues with respect and avoid harassment, discrimination, or retaliation. "
         "Conflicts of interest must be disclosed to the compliance office in writing. "
         "Gifts from vendors are limited to 50 dollars in value and must be logged. "
         "Violations of this code may result in disciplinary action up to and including termination. "
         "Whistleblower reports are protected and may be submitted anonymously through the ethics hotline."),
        ("IT Equipment Policy",
         "The company provides a laptop and monitor to every employee. "
         "Equipment must be returned within 10 business days of departure. "
         "Personal software may only be installed with IT approval. "
         "Lost or stolen devices must be reported immediately so accounts can be locked. "
         "Equipment refresh happens every 3 years or upon major failure, whichever comes first."),
    ]
    objects: list[bytes] = []
    obj_ids: list[int] = []  # (obj_number, kind)

    def add_obj(body: bytes) -> int:
        num = len(objects) + 1
        objects.append(body)
        return num

    # 1: catalog, 2: pages, 3: font
    catalog_n = 1
    pages_n = 2
    font_n = 3
    page_nums = []
    content_nums = []
    # Pre-declare: catalog(1) pages(2) font(3) then per page: page obj + content obj
    n_pages = len(sections)
    for i in range(n_pages):
        page_nums.append(4 + i * 2)
        content_nums.append(5 + i * 2)

    kids = " ".join(f"{n} 0 R" for n in page_nums)
    objects.append(f"<< /Type /Catalog /Pages {pages_n} 0 R >>".encode())
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, (title, body) in enumerate(sections):
        text = f"{title}\n\n{body}"
        lines = text.split("\n")
        cl = ["BT", "/F1 10 Tf", "13 TL", "50 770 Td"]
        for j, line in enumerate(lines):
            safe = line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
            if j == 0:
                cl.append(f"({safe}) Tj")
            else:
                cl.append("T*")
                cl.append(f"({safe}) Tj")
        cl.append("ET")
        stream = "\n".join(cl).encode("latin-1", errors="replace")
        # page object
        objects.append(
            f"<< /Type /Page /Parent {pages_n} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_n} 0 R >> >> "
            f"/Contents {content_nums[i]} 0 R >>".encode())
        # content stream object
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    n = len(objects) + 1
    out += f"xref\n0 {n}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {n} /Root {catalog_n} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF").encode()
    return bytes(out)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def diabetes_csv(tmp_path: Path) -> Path:
    return make_diabetes_csv(tmp_path / "diabetes.csv")


@pytest.fixture()
def medical_qa_jsonl(tmp_path: Path) -> Path:
    return make_medical_qa_jsonl(tmp_path / "medical_qa.jsonl")


@pytest.fixture()
def policy_pdf(tmp_path: Path) -> Path:
    p = tmp_path / "policy_manual.pdf"
    p.write_bytes(make_policy_pdf_bytes())
    return p


@pytest.fixture()
def corpus_txt(tmp_path: Path) -> Path:
    """Sample .txt corpus for the scratch SLM."""
    from app.core.data_sources import _GENERAL_QA, _MEDICAL_QA
    paras = []
    for q, a in _GENERAL_QA + _MEDICAL_QA:
        paras.append(f"Question: {q}\nAnswer: {a}")
    # repeat to give the BPE trainer enough text
    text = "\n\n".join(paras * 4)
    p = tmp_path / "corpus.txt"
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture()
def api_client():
    """FastAPI TestClient for the main app."""
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as client:
        yield client
