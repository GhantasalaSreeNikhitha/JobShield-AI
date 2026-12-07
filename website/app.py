from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import html
import json
import re

import joblib
from flask import Flask, flash, redirect, render_template_string, request, send_file, url_for

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "job_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"
HISTORY_PATH = BASE_DIR / "prediction_history.json"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

app = Flask(__name__)
app.secret_key = "change-this-local-demo-secret"
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

WARNING_PATTERNS = {
    "Upfront payment request": [r"registration fee", r"processing fee", r"pay\s+(?:a\s+)?(?:fee|deposit)", r"security deposit", r"payment to apply", r"training fee"],
    "Guaranteed selection or earnings": [r"guaranteed selection", r"100% placement", r"guaranteed job", r"earn\s+.{0,25}(?:per day|per week|weekly)"],
    "Unusually urgent hiring language": [r"urgent(?:ly)?\s+hiring", r"apply immediately", r"limited vacancies", r"join immediately"],
    "Requests for sensitive information": [r"bank password", r"one[- ]time password", r"otp", r"atm pin", r"share\s+(?:your\s+)?(?:bank|card) details"],
}

SAFETY_ADVICE = {
    "Upfront payment request": "Do not pay registration, interview, training or security fees to obtain a job. Verify the opportunity independently.",
    "Guaranteed selection or earnings": "Treat guaranteed job offers and unusually high earnings claims cautiously. Ask for a written job description and independently verify the employer.",
    "Unusually urgent hiring language": "Do not let urgency pressure you into sharing documents or making payments. Take time to verify the posting.",
    "Requests for sensitive information": "Never share OTPs, banking passwords, card PINs or similar credentials during recruitment.",
}

# Stored results from the completed experiment. This page does not rerun optimizers.
MODEL_RESULTS = [
    {"model": "Baseline Logistic Regression", "accuracy": 97.76, "precision": 71.23, "recall": 90.17, "f1": 79.59, "validation_f1": 74.43},
    {"model": "Linear SVM", "accuracy": 98.52, "precision": 83.71, "recall": 86.13, "f1": 84.90, "validation_f1": 79.04},
    {"model": "Genetic Algorithm (GA)", "accuracy": 98.83, "precision": 95.17, "recall": 79.77, "f1": 86.79, "validation_f1": 80.66},
    {"model": "Particle Swarm Optimization (PSO)", "accuracy": 98.77, "precision": 93.29, "recall": 80.35, "f1": 86.34, "validation_f1": 80.77},
    {"model": "Simulated Annealing (SA)", "accuracy": 98.77, "precision": 93.88, "recall": 79.77, "f1": 86.25, "validation_f1": 80.52},
    {"model": "Bayesian Optimization (BO)", "accuracy": 98.77, "precision": 93.29, "recall": 80.35, "f1": 86.34, "validation_f1": 80.77},
]

MODEL = None
VECTORIZER = None
if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
    MODEL = joblib.load(MODEL_PATH)
    VECTORIZER = joblib.load(VECTORIZER_PATH)

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ page_title }} | JobShield AI</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#f5f7fc;--ink:#18243b;--muted:#68758d;--line:#e5eaf3;--primary:#5b55e7;--green:#16835d;--red:#c33d50;--amber:#a66b08;--shadow:0 12px 35px rgba(29,42,79,.07)}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:radial-gradient(circle at 10% 0%,#eef0ff 0,transparent 29%),var(--bg);color:var(--ink);font:15px/1.6 'DM Sans',Segoe UI,Arial,sans-serif}a{color:inherit;text-decoration:none}button,input,textarea{font:inherit}
.topbar{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.9);backdrop-filter:blur(15px);border-bottom:1px solid #e5eaf3}.nav{max-width:1240px;margin:auto;padding:13px 26px;display:flex;align-items:center;justify-content:space-between;gap:20px}.brand{display:flex;align-items:center;gap:11px;font:800 18px 'Manrope',sans-serif;letter-spacing:-.5px}.brandmark{width:40px;height:40px;border-radius:13px;display:grid;place-items:center;color:white;background:linear-gradient(145deg,#7069f5,#4038c6);box-shadow:0 7px 17px #5b55e744;font-size:21px}.brand small{display:block;font:700 10px 'DM Sans',sans-serif;letter-spacing:1.25px;text-transform:uppercase;color:#8590a5;margin-top:-2px}.navlinks{display:flex;align-items:center;gap:7px;flex-wrap:wrap}.navlinks a{padding:9px 14px;border-radius:10px;color:#64718a;font-size:13px;font-weight:700}.navlinks a:hover,.navlinks a.active{background:#f0efff;color:var(--primary)}
.wrap{max-width:1240px;margin:0 auto;padding:30px 26px 54px}.hero{position:relative;overflow:hidden;padding:32px 34px;border-radius:24px;background:linear-gradient(115deg,#25245d 0%,#4541ae 55%,#5c59d9 100%);color:white;box-shadow:0 18px 45px rgba(57,53,153,.19);margin:8px 0 25px}.hero:after{content:'';position:absolute;width:310px;height:310px;border:1px solid rgba(255,255,255,.12);border-radius:50%;right:6%;top:-190px;box-shadow:0 0 0 35px rgba(255,255,255,.035),0 0 0 70px rgba(255,255,255,.025)}.hero:before{content:'';position:absolute;width:180px;height:180px;border-radius:50%;background:rgba(79,220,207,.12);right:17%;bottom:-130px}.eyebrow{display:inline-flex;align-items:center;gap:8px;color:#d8d8ff;font-size:11px;text-transform:uppercase;letter-spacing:1.6px;font-weight:800}.eyebrow:before{content:'';width:7px;height:7px;border-radius:50%;background:#63e2d3;box-shadow:0 0 0 4px rgba(99,226,211,.15)}.hero h1{position:relative;z-index:1;font:800 clamp(29px,4vw,43px)/1.13 'Manrope',sans-serif;letter-spacing:-1.3px;margin:12px 0 10px;max-width:760px}.hero .sub{position:relative;z-index:1;color:#e1e3ff;max-width:740px;margin:0;font-size:15px}.hero-meta{position:relative;z-index:1;display:flex;gap:10px;flex-wrap:wrap;margin-top:21px}.hero-tag{padding:7px 11px;border:1px solid rgba(255,255,255,.18);border-radius:999px;background:rgba(255,255,255,.09);color:#f1f1ff;font-size:12px;font-weight:650}.page-heading{margin:26px 0 16px}.page-heading h1{font:800 clamp(27px,3vw,36px)/1.2 'Manrope',sans-serif;letter-spacing:-.9px;margin:6px 0}.page-heading .sub{color:var(--muted);margin:0;max-width:760px}.section-kicker{color:var(--primary);font-size:11px;letter-spacing:1.3px;text-transform:uppercase;font-weight:800}
.grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(270px,.75fr);gap:21px;align-items:start}.card{background:#fff;border:1px solid var(--line);border-radius:19px;padding:24px;box-shadow:var(--shadow);margin-bottom:19px}.card h2{font:750 19px 'Manrope',sans-serif;letter-spacing:-.35px;margin:0 0 5px}.card h3{font:750 15px 'Manrope',sans-serif;margin:18px 0 9px}.card-intro{color:var(--muted);font-size:13px;margin:0 0 17px}.form-section-title{font:750 14px 'Manrope',sans-serif;margin:18px 0 9px;display:flex;align-items:center;gap:9px}.step{width:25px;height:25px;border-radius:8px;display:inline-grid;place-items:center;background:#efefff;color:var(--primary);font-size:11px;font-weight:800}.two{display:grid;grid-template-columns:1fr 1fr;gap:15px}.field{min-width:0}label{display:block;font-size:12px;font-weight:800;color:#34415a;margin:10px 0 7px}input:not([type=file]),textarea{width:100%;border:1px solid #dce3ef;border-radius:11px;padding:12px 13px;font:14px 'DM Sans',sans-serif;background:#fbfcff;color:var(--ink);outline:none;transition:border .2s,box-shadow .2s}textarea{min-height:108px;resize:vertical}input:focus,textarea:focus{border-color:#817cf0;box-shadow:0 0 0 4px rgba(91,85,231,.11);background:#fff}input::placeholder,textarea::placeholder{color:#9aa5b7}
.upload-box{margin-top:9px;border:1.5px dashed #b9c1ec;border-radius:15px;padding:18px;background:linear-gradient(135deg,#fafaff,#f4f6ff)}.upload-head{display:flex;align-items:center;gap:12px;margin-bottom:8px}.upload-icon{width:40px;height:40px;border-radius:12px;background:#e9e8ff;color:var(--primary);display:grid;place-items:center;font-size:20px}.upload-title{font-weight:800;font-size:13px}.upload-sub{color:var(--muted);font-size:11px}.upload-box input[type=file]{width:100%;font-size:12px;color:#5a6680;margin-top:8px}.hint{font-size:11px;color:var(--muted);margin-top:8px}.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:19px}.btn{border:0;border-radius:11px;background:linear-gradient(135deg,#625cf0,#4741cf);color:#fff;font-size:13px;font-weight:800;padding:12px 19px;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:9px;box-shadow:0 7px 16px rgba(79,70,229,.2)}.btn:hover{filter:brightness(.97);transform:translateY(-1px)}.btn.secondary{background:#f0f1ff;color:#4944c5;box-shadow:none}.side-card{background:linear-gradient(160deg,#fff,#f9faff)}.side-item{display:flex;gap:12px;margin:17px 0;align-items:flex-start}.side-icon{flex:0 0 34px;width:34px;height:34px;border-radius:11px;background:#edeeff;color:var(--primary);display:grid;place-items:center;font-size:15px}.side-item strong{display:block;font-size:12px;margin:0 0 2px}.side-item span{display:block;color:var(--muted);font-size:11px;line-height:1.5}.trust-note{border-radius:13px;padding:13px;background:#eefaf6;color:#26735c;font-size:11px;line-height:1.55;margin-top:17px}.muted{color:var(--muted)}.small{font-size:11px;color:var(--muted)}.flash{padding:12px 15px;border:1px solid #ffd8d5;border-radius:12px;background:#fff4f3;color:#a32d25;margin-bottom:15px;font-size:13px}
.result-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.result-panel{padding:25px;border-radius:19px;background:linear-gradient(145deg,#f1fbf7,#fff);border:1px solid #d7eee4}.result-panel.fake{background:linear-gradient(145deg,#fff3f3,#fff);border-color:#f3d7dc}.result-label{font:800 22px 'Manrope',sans-serif;letter-spacing:-.5px;margin:11px 0}.pill{display:inline-flex;align-items:center;border-radius:999px;padding:5px 10px;font-size:11px;font-weight:800;background:#e8f7ef;color:var(--green)}.pill.danger{background:#fff0f1;color:var(--red)}.pill.warn{background:#fff4dc;color:var(--amber)}.scoreline{display:flex;align-items:center;gap:18px;margin:17px 0}.score-ring{--score:0%;width:100px;height:100px;border-radius:50%;background:conic-gradient(#5953df var(--score),#e8eaf4 0);display:grid;place-items:center;position:relative;flex:0 0 100px}.score-ring:before{content:'';position:absolute;inset:8px;border-radius:50%;background:#fff}.score-ring strong{position:relative;font:800 20px 'Manrope',sans-serif}.score-caption{font-size:12px;font-weight:800}.meter{height:9px;background:#e9edf5;border-radius:30px;overflow:hidden;margin:9px 0}.meter span{display:block;height:100%;background:linear-gradient(90deg,#6963ed,#22b89f);border-radius:30px}.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin-top:13px}.kpi{padding:14px;border:1px solid var(--line);background:#fafbff;border-radius:13px}.kpi strong{display:block;font:800 23px 'Manrope',sans-serif;letter-spacing:-.7px}.kpi span{font-size:10px;color:var(--muted);font-weight:650}.chip-list{display:flex;gap:7px;flex-wrap:wrap}.chip{display:inline-flex;border-radius:8px;padding:6px 9px;background:#efefff;color:#4841bf;font-size:11px;font-weight:750}.flag{display:flex;gap:10px;padding:12px;border-radius:12px;background:#fff8eb;border:1px solid #f3e3c1;margin:9px 0;color:#73500c;font-size:12px}.quote{background:#fafbff;border:1px solid var(--line);border-radius:13px;padding:16px;white-space:pre-wrap;line-height:1.8;font-size:13px;color:#3c4960}.hl{background:#ffdf80;border-radius:4px;padding:1px 3px;color:#493500}.checks{list-style:none;padding:0;margin:12px 0}.checks li{display:flex;gap:10px;align-items:flex-start;padding:10px 0;border-bottom:1px solid #edf0f5;font-size:12px}.checks li:last-child{border-bottom:0}.check-icon{font-size:15px}.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;padding:13px 12px;border-bottom:1px solid var(--line);white-space:nowrap}th{background:#f7f8fc;color:#68758d;font-size:10px;text-transform:uppercase;letter-spacing:.7px}tbody tr:hover{background:#fbfbff}.barrow{display:grid;grid-template-columns:210px minmax(90px,1fr) 58px;gap:13px;align-items:center;margin:16px 0;font-size:12px}.bar{height:11px;background:#eceef6;border-radius:30px;overflow:hidden}.bar span{display:block;height:100%;border-radius:30px;background:linear-gradient(90deg,#655ff0,#22b6a4)}.metric-strip{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.metric-tile{border:1px solid var(--line);border-radius:14px;padding:15px;background:#fbfcff}.metric-tile strong{font:800 24px 'Manrope',sans-serif;display:block}.metric-tile span{font-size:10px;color:var(--muted)}.footer{text-align:center;color:#8b96a9;font-size:11px;padding:25px 15px 30px}.footer strong{color:#64718a}.empty-state{text-align:center;padding:32px 16px;color:var(--muted)}.empty-icon{width:52px;height:52px;border-radius:16px;display:grid;place-items:center;background:#f0efff;color:var(--primary);margin:0 auto 12px;font-size:22px}
@media(max-width:900px){.grid,.result-grid{grid-template-columns:1fr}.nav{padding:12px 18px}.wrap{padding:24px 18px 42px}}@media(max-width:620px){.nav{align-items:flex-start;flex-direction:column;gap:10px}.navlinks{width:100%;gap:3px}.navlinks a{padding:8px 10px;font-size:12px}.wrap{padding:17px 13px 35px}.hero{padding:25px 21px;border-radius:18px}.card{padding:18px;border-radius:16px}.two,.kpis,.metric-strip{grid-template-columns:1fr}.barrow{grid-template-columns:1fr 54px;gap:6px}.barrow .bar{grid-column:1/-1;grid-row:2}.score-ring{width:86px;height:86px;flex-basis:86px}}
</style></head><body>
<header class="topbar"><div class="nav"><a class="brand" href="{{ url_for('home') }}"><span class="brandmark">🛡</span><span>JobShield AI<small>Smart job screening</small></span></a><nav class="navlinks"><a class="{{ 'active' if request.endpoint == 'home' else '' }}" href="{{ url_for('home') }}">Analyze Job</a><a class="{{ 'active' if request.endpoint == 'history' else '' }}" href="{{ url_for('history') }}">Prediction History</a><a class="{{ 'active' if request.endpoint == 'dashboard' else '' }}" href="{{ url_for('dashboard') }}">Algorithm Dashboard</a></nav></div></header>
<main class="wrap">{% with messages=get_flashed_messages() %}{% for message in messages %}<div class="flash">⚠ &nbsp;{{ message }}</div>{% endfor %}{% endwith %}{{ body|safe }}</main>
<footer class="footer"><strong>JobShield AI</strong> · Academic project demonstration · Predictions support screening and are not proof of fraud.</footer></body></html>'''


def clean_text(value: str) -> str:
    value = (value or "").lower()
    value = re.sub(r"[^a-z\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def read_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history(item: dict) -> None:
    records = read_history()
    records.insert(0, item)
    HISTORY_PATH.write_text(json.dumps(records[:100], indent=2, ensure_ascii=False), encoding="utf-8")


def find_warning_signs(text: str) -> list[str]:
    found = []
    for label, patterns in WARNING_PATTERNS.items():
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            found.append(label)
    return found


def influential_terms(vectorized_row, predicted_class: int) -> list[str]:
    if MODEL is None or VECTORIZER is None or not hasattr(MODEL, "coef_"):
        return []
    contributions = vectorized_row.multiply(MODEL.coef_[0]).tocoo()
    terms = VECTORIZER.get_feature_names_out()
    ranked = sorted(zip(contributions.col, contributions.data), key=lambda pair: pair[1], reverse=(predicted_class == 1))
    output = []
    for index, value in ranked:
        if (predicted_class == 1 and value <= 0) or (predicted_class == 0 and value >= 0):
            break
        term = str(terms[index]).strip()
        if len(term) > 2 and term not in output:
            output.append(term)
        if len(output) == 8:
            break
    return output


def highlight_terms(text: str, terms: list[str]) -> str:
    safe = html.escape(text)
    valid = sorted((term for term in terms if term and re.search(r"[a-z]", term)), key=len, reverse=True)
    if not valid:
        return safe
    pattern = re.compile(r"(?i)(?<![a-z])(" + "|".join(re.escape(t) for t in valid) + r")(?![a-z])")
    return pattern.sub(lambda match: '<mark class="hl">' + match.group(0) + "</mark>", safe)


def parse_uploaded_file(upload) -> str:
    filename = (upload.filename or "").lower()
    raw = upload.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("File is larger than the 5 MB limit.")
    if filename.endswith(".txt"):
        return raw.decode("utf-8", errors="replace")
    if filename.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF support needs pypdf. Run: pip install pypdf") from exc
        try:
            reader = PdfReader(BytesIO(raw))
            return "\n".join(pdf_page.extract_text() or "" for pdf_page in reader.pages)
        except Exception as exc:
            raise ValueError(f"Could not read this PDF: {exc}") from exc
    raise ValueError("Please upload a .txt or .pdf file.")


def page(body: str, title: str):
    return render_template_string(PAGE, body=body, page_title=title)


@app.get("/")
def home():
    if MODEL is None or VECTORIZER is None:
        body = '''<section class="hero"><div class="eyebrow">Fake job detection · Optimization project</div><h1>Check a job posting before you trust it.</h1><p class="sub">Analyze job-posting text, review warning signals and understand the model's prediction.</p></section><div class="card"><h2>Model files are not ready yet</h2><p>Place the deployment model and vectorizer files in this folder, then run <code>export_model.py</code> once. This fits the selected GA configuration; it does not rerun the optimizers.</p></div>'''
        return page(body, "Analyze Job")

    body = '''<section class="hero"><div class="eyebrow">AI-assisted job screening</div><h1>Make your next career move with more confidence.</h1><p class="sub">Analyze a job posting, review model-influential terms and spot common warning signals before you proceed.</p><div class="hero-meta"><span class="hero-tag">✦ ML-powered screening</span><span class="hero-tag">▤ TXT & PDF uploads</span><span class="hero-tag">◈ Explainable prediction</span></div></section>
    <div class="grid"><form class="card" method="post" action="/predict" enctype="multipart/form-data">
      <div class="section-kicker">Start an analysis</div><h2 style="margin-top:4px">Job posting details</h2><p class="card-intro">Fill in the information available in the posting. You can leave unavailable fields blank.</p>
      <div class="form-section-title"><span class="step">01</span> Role information</div>
      <div class="two"><div class="field"><label for="title">Job title</label><input id="title" name="title" placeholder="e.g. Junior Data Analyst"></div><div class="field"><label for="company_profile">Company profile <span class="muted" style="font-weight:500">(optional)</span></label><textarea id="company_profile" name="company_profile" placeholder="Brief company profile, if provided" style="min-height:84px"></textarea></div></div>
      <div class="form-section-title"><span class="step">02</span> Job details</div><label for="description">Job description</label><textarea id="description" name="description" placeholder="Paste the responsibilities, role overview and other job details here..." style="min-height:145px"></textarea>
      <div class="two"><div class="field"><label for="requirements">Requirements</label><textarea id="requirements" name="requirements" placeholder="Skills, qualifications and experience"></textarea></div><div class="field"><label for="benefits">Benefits & salary</label><textarea id="benefits" name="benefits" placeholder="Salary, benefits and perks"></textarea></div></div>
      <div class="form-section-title"><span class="step">03</span> Upload a document</div><div class="upload-box"><div class="upload-head"><div class="upload-icon">⇧</div><div><div class="upload-title">Upload a job posting</div><div class="upload-sub">Choose a TXT or PDF document from your device</div></div></div><input id="job_file" type="file" name="job_file" accept=".txt,.pdf"><div class="hint">Maximum file size: 5 MB. Text-based PDFs are supported; scanned/image-only PDFs may need manual pasting.</div></div>
      <div class="actions"><button class="btn" type="submit">Analyze job posting <span aria-hidden="true">→</span></button><button class="btn secondary" type="reset">Clear form</button></div>
      <p class="small" style="margin:15px 0 0">The model uses job title, company profile, description, requirements and benefits as text inputs. The company profile is an optional model input, not a separate company-verification feature.</p>
    </form><aside><section class="card side-card"><div class="section-kicker">How it works</div><h2 style="margin-top:4px">Three simple steps</h2>
      <div class="side-item"><div class="side-icon">01</div><div><strong>Enter or upload a job</strong><span>Paste the available details or upload a TXT/PDF posting.</span></div></div>
      <div class="side-item"><div class="side-icon">02</div><div><strong>AI-powered analysis</strong><span>The trained model reviews text patterns and generates a prediction.</span></div></div>
      <div class="side-item"><div class="side-icon">03</div><div><strong>Review your result</strong><span>Explore influential terms, warning signals and practical safety guidance.</span></div></div>
      <div class="trust-note">✦ &nbsp;Use this as an initial screening aid. Always verify the employer independently and never pay to secure a job.</div></section>
      <section class="card"><div class="section-kicker">Project toolkit</div><h2 style="margin-top:4px">Explore more</h2><div class="side-item"><div class="side-icon">▤</div><div><strong><a href="/history">Prediction history</a></strong><span>Revisit your latest saved analyses.</span></div></div><div class="side-item"><div class="side-icon">▥</div><div><strong><a href="/dashboard">Algorithm comparison</a></strong><span>Compare the completed GA, PSO, SA, BO and baseline results.</span></div></div></section></aside></div>'''
    return page(body, "Analyze Job")


REPORTS: dict[str, dict] = {}


@app.post("/predict")
def predict():
    if MODEL is None or VECTORIZER is None:
        flash("Model files are missing. Run export_model.py first.")
        return redirect(url_for("home"))

    fields = {name: request.form.get(name, "").strip() for name in ["title", "company_profile", "description", "requirements", "benefits"]}
    upload = request.files.get("job_file")
    if upload and upload.filename:
        try:
            extracted = parse_uploaded_file(upload)
        except ValueError as exc:
            flash(str(exc))
            return redirect(url_for("home"))
        fields["description"] = (fields["description"] + "\n" + extracted).strip()

    original_text = "\n".join(value for value in [fields["title"], fields["company_profile"], fields["description"], fields["requirements"], fields["benefits"]] if value)
    if not original_text.strip():
        flash("Please paste job details or upload a TXT/PDF file before analyzing.")
        return redirect(url_for("home"))

    combined = " ".join(fields[name] for name in ["title", "company_profile", "description", "requirements", "benefits"])
    vector = VECTORIZER.transform([clean_text(combined)])
    prediction = int(MODEL.predict(vector)[0])
    fraud_probability = float(MODEL.predict_proba(vector)[0][1]) if hasattr(MODEL, "predict_proba") else float(prediction)
    risk = "High" if fraud_probability >= 0.70 else ("Medium" if fraud_probability >= 0.30 else "Low")
    warnings = find_warning_signs(original_text)
    terms = influential_terms(vector, prediction)
    highlighted = highlight_terms(original_text, terms)
    advice = [SAFETY_ADVICE[item] for item in warnings]
    if not advice:
        advice = ["Verify the employer through an independently located official website or contact channel.", "Never pay to secure an interview or job offer.", "Read the employment terms carefully before sharing personal documents."]
    checklist = [
        ("Job title or role is described", bool(fields["title"] or fields["description"])),
        ("Responsibilities or job description are provided", len(fields["description"]) >= 80),
        ("Requirements or qualifications are provided", bool(fields["requirements"])),
        ("Benefits or salary details are explained", bool(fields["benefits"])),
        ("No obvious upfront recruitment fee phrase detected", "Upfront payment request" not in warnings),
        ("No request for sensitive banking credentials detected", "Requests for sensitive information" not in warnings),
    ]

    record_id = uuid4().hex[:12]
    timestamp = datetime.now().astimezone().strftime("%d %b %Y, %I:%M %p %Z")
    label = "Potentially Fraudulent" if prediction == 1 else "Likely Genuine"
    summary_record = {"id": record_id, "timestamp": timestamp, "job_title": fields["title"] or "Untitled job posting", "prediction": label, "fraud_probability": round(fraud_probability * 100, 2), "risk": risk}
    save_history(summary_record)
    REPORTS[record_id] = {"record": summary_record, "text": original_text, "warnings": warnings, "terms": terms, "advice": advice, "checklist": checklist}

    prediction_class = "fake" if prediction == 1 else ""
    risk_class = "danger" if risk == "High" else ("warn" if risk == "Medium" else "")
    warning_html = "".join(f'<div class="flag"><span>⚠</span><div><strong>{html.escape(item)}</strong><div class="small">This is a warning signal, not proof of fraud.</div></div></div>' for item in warnings) or '<p class="muted" style="font-size:13px">No phrases from the current warning checklist were detected. This does not guarantee that the job is genuine.</p>'
    term_html = "".join(f'<span class="chip">{html.escape(term)}</span>' for term in terms) or '<span class="muted" style="font-size:12px">No strong feature terms were extracted.</span>'
    checklist_html = "".join(f'<li><span class="check-icon">{"✓" if passed else "!"}</span><span>{html.escape(item)}</span></li>' for item, passed in checklist)
    advice_html = "".join(f'<li><span class="check-icon">›</span><span>{html.escape(item)}</span></li>' for item in advice)
    title_safe = html.escape(fields["title"] or "Untitled job posting")
    body = f'''<section class="page-heading"><div class="section-kicker">Analysis complete</div><h1>Your job posting analysis</h1><p class="sub">Review the model prediction, influential text features and separate warning checks for <strong>{title_safe}</strong>.</p></section>
    <div class="result-grid"><section class="result-panel {prediction_class}"><div class="section-kicker">Model prediction</div><div class="result-label">{label}</div><span class="pill {risk_class}">{risk} risk category</span><div class="scoreline"><div class="score-ring" style="--score:{fraud_probability*100:.1f}%"><strong>{fraud_probability*100:.0f}%</strong></div><div><div class="score-caption">Model-estimated fraud probability</div><div class="small" style="margin-top:5px">A model score, not a verified probability or proof of fraud.</div></div></div><div class="meter"><span style="width:{fraud_probability*100:.1f}%"></span></div><p class="small">Provisional interface bands: Low &lt;30%, Medium 30–69.9%, High ≥70%.</p></section>
    <section class="card" style="margin:0"><div class="section-kicker">At a glance</div><h2 style="margin-top:4px">Analysis summary</h2><div class="kpis"><div class="kpi"><strong>{len(warnings)}</strong><span>Warning categories</span></div><div class="kpi"><strong>{len(terms)}</strong><span>Influential terms</span></div><div class="kpi"><strong>{sum(1 for _, ok in checklist if ok)}/{len(checklist)}</strong><span>Checklist items</span></div></div><div class="actions"><a class="btn" href="/report/{record_id}.pdf">↓ &nbsp;Download PDF report</a><a class="btn secondary" href="/">Analyze another job</a></div></section></div>
    <section class="card"><div class="section-kicker">Explainable AI</div><h2 style="margin-top:4px">Why did the model lean this way?</h2><p class="card-intro">These are the strongest feature contributions supporting the predicted class. They show model influence, not a causal explanation or proof of wrongdoing.</p><div class="chip-list">{term_html}</div><h3>Highlighted job text</h3><div class="quote">{highlighted}</div><p class="small" style="margin-bottom:0">Highlighted terms are features with the strongest contribution in this model for this prediction.</p></section>
    <div class="result-grid"><section class="card"><div class="section-kicker">Text-based screening</div><h2 style="margin-top:4px">Potential warning signs</h2>{warning_html}</section><section class="card"><div class="section-kicker">Posting quality review</div><h2 style="margin-top:4px">Job posting checklist</h2><ul class="checks">{checklist_html}</ul></section></div>
    <section class="card"><div class="section-kicker">Stay alert</div><h2 style="margin-top:4px">Job safety recommendations</h2><ul class="checks">{advice_html}</ul></section><p class="small">JobShield AI is an academic screening prototype. It can make mistakes. Independently verify any employer and job offer before acting.</p>'''
    return page(body, "Analysis Results")


@app.get("/report/<record_id>.pdf")
def download_report(record_id: str):
    report = REPORTS.get(record_id)
    if not report:
        flash("That report is no longer available in this running session. Analyze the job again to generate a new report.")
        return redirect(url_for("home"))
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
    except ImportError:
        flash("PDF report support needs reportlab. Run: pip install reportlab")
        return redirect(url_for("home"))

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    story = [Paragraph("JobShield AI — Job Posting Analysis", styles["Title"]), Spacer(1, 8)]
    rec = report["record"]
    story += [Paragraph(f"<b>Job:</b> {html.escape(rec['job_title'])}", styles["BodyText"]), Paragraph(f"<b>Analyzed:</b> {html.escape(rec['timestamp'])}", styles["BodyText"]), Paragraph(f"<b>Prediction:</b> {html.escape(rec['prediction'])}", styles["BodyText"]), Paragraph(f"<b>Estimated fraud score:</b> {rec['fraud_probability']:.2f}%", styles["BodyText"]), Paragraph(f"<b>Interface risk category:</b> {html.escape(rec['risk'])}", styles["BodyText"]), Spacer(1, 10)]
    story.append(Paragraph("Warning signals", styles["Heading2"]))
    if report["warnings"]:
        story.append(ListFlowable([ListItem(Paragraph(html.escape(item), styles["BodyText"])) for item in report["warnings"]], bulletType="bullet"))
    else:
        story.append(Paragraph("No configured warning phrases were detected.", styles["BodyText"]))
    story += [Spacer(1, 8), Paragraph("Model-influential terms", styles["Heading2"]), Paragraph(html.escape(", ".join(report["terms"]) or "None extracted"), styles["BodyText"]), Spacer(1, 8), Paragraph("Safety recommendations", styles["Heading2"])]
    story.append(ListFlowable([ListItem(Paragraph(html.escape(item), styles["BodyText"])) for item in report["advice"]], bulletType="bullet"))
    story += [Spacer(1, 12), Paragraph("Important: This academic tool is a screening aid. Its prediction and warning signals are not proof of fraud. Verify job offers independently.", styles["Italic"])]
    doc.build(story)
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="job_analysis_report.pdf", mimetype="application/pdf")


@app.get("/history")
def history():
    rows = read_history()
    if rows:
        trs = "".join(f'<tr><td>{html.escape(row.get("timestamp", ""))}</td><td><strong>{html.escape(row.get("job_title", ""))}</strong></td><td><span class="pill {"danger" if row.get("prediction") == "Potentially Fraudulent" else ""}">{html.escape(row.get("prediction", ""))}</span></td><td>{float(row.get("fraud_probability", 0)):.2f}%</td><td>{html.escape(row.get("risk", ""))}</td></tr>' for row in rows)
        table_body = f'<div class="tablewrap"><table><thead><tr><th>Date analyzed</th><th>Job title</th><th>Prediction</th><th>Fraud score</th><th>Risk band</th></tr></thead><tbody>{trs}</tbody></table></div>'
    else:
        table_body = '<div class="empty-state"><div class="empty-icon">◷</div><strong>No saved predictions yet</strong><p class="small">Analyze your first job posting and it will appear here.</p><a class="btn" href="/">Analyze a job</a></div>'
    body = f'''<section class="page-heading"><div class="section-kicker">Your workspace</div><h1>Prediction history</h1><p class="sub">A local registry of your latest saved analyses. Up to 100 records are stored in <code>prediction_history.json</code>.</p></section><section class="card">{table_body}</section>'''
    return page(body, "Prediction History")


@app.get("/dashboard")
def dashboard():
    rows = "".join(f'<tr><td><strong>{html.escape(row["model"])}</strong></td><td>{row["accuracy"]:.2f}%</td><td>{row["precision"]:.2f}%</td><td>{row["recall"]:.2f}%</td><td><strong>{row["f1"]:.2f}%</strong></td><td>{row["validation_f1"]:.2f}%</td></tr>' for row in MODEL_RESULTS)
    bars = "".join(f'<div class="barrow"><span>{html.escape(row["model"].replace("Particle Swarm Optimization", "PSO").replace("Genetic Algorithm", "GA").replace("Simulated Annealing", "SA").replace("Bayesian Optimization", "BO"))}</span><div class="bar"><span style="width:{row["f1"]}%"></span></div><strong>{row["f1"]:.2f}%</strong></div>' for row in MODEL_RESULTS)
    body = f'''<section class="page-heading"><div class="section-kicker">Completed experiment results</div><h1>Algorithm comparison</h1><p class="sub">Compare the held-out test performance of the baseline models and the four optimization approaches. These stored results are displayed as-is; the optimizers are not rerun.</p></section>
    <section class="metric-strip"><div class="metric-tile"><strong>6</strong><span>Models compared</span></div><div class="metric-tile"><strong>40</strong><span>Evaluations per optimizer</span></div><div class="metric-tile"><strong>86.79%</strong><span>Best test F1 · GA</span></div></section>
    <section class="card" style="margin-top:19px"><div class="section-kicker">Primary comparison metric</div><h2 style="margin-top:4px">Test F1-score by model</h2><p class="card-intro">F1 balances precision and recall, which is useful for this imbalanced dataset.</p>{bars}</section>
    <section class="card"><div class="section-kicker">Detailed results</div><h2 style="margin-top:4px">Complete performance comparison</h2><div class="tablewrap"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Test F1</th><th>Validation F1</th></tr></thead><tbody>{rows}</tbody></table></div></section>
    <section class="card"><div class="section-kicker">How to interpret</div><h2 style="margin-top:4px">What the results tell us</h2><ul class="checks"><li><span class="check-icon">✓</span><span>GA achieved the highest test F1-score in this experiment: <strong>86.79%</strong>.</span></li><li><span class="check-icon">✓</span><span>GA achieved <strong>95.17% precision</strong> and <strong>79.77% recall</strong>.</span></li><li><span class="check-icon">✓</span><span>PSO and BO tied for the highest validation F1-score at <strong>80.77%</strong>.</span></li><li><span class="check-icon">i</span><span>These results come from one stratified split and one random seed; they do not establish that an optimizer is universally best.</span></li></ul><p class="small">The dataset is imbalanced, so F1, precision and recall should be interpreted alongside accuracy.</p></section>'''
    return page(body, "Algorithm Dashboard")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
