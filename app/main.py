import io, json, math, os, re, time, uuid
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(os.environ.get("FURFUND_ARTIFACT_DIR", str(BASE_DIR.parent / "artifacts")))
STATIC_DIR = BASE_DIR / "static"

# Load ONNX sessions and metadata once at startup (total < 1 MB RAM)
_so = ort.SessionOptions()
_so.intra_op_num_threads = 1
_so.inter_op_num_threads = 1
sess_a = ort.InferenceSession(str(ARTIFACT_DIR / "model_a_triage.onnx"), sess_options=_so)
sess_b = ort.InferenceSession(str(ARTIFACT_DIR / "model_b_pawpularity.onnx"), sess_options=_so)
sess_c = ort.InferenceSession(str(ARTIFACT_DIR / "model_c_fraud.onnx"), sess_options=_so)

with open(ARTIFACT_DIR / "model_a_meta.json", "r", encoding="utf-8") as f:
    meta_a = json.load(f)
with open(ARTIFACT_DIR / "model_b_meta.json", "r", encoding="utf-8") as f:
    meta_b = json.load(f)
with open(ARTIFACT_DIR / "model_c_meta.json", "r", encoding="utf-8") as f:
    meta_c = json.load(f)
with open(ARTIFACT_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
    metrics_summary = json.load(f)

TFIDF_VOCAB: Dict[str, int] = meta_a["tfidf_vocab"]
TFIDF_IDF = np.asarray(meta_a["tfidf_idf"], dtype=np.float32)
SVD_COMPONENTS = np.asarray(meta_a["svd_components"], dtype=np.float32)  # (12, V)
FEAT_NAMES_A: List[str] = meta_a["feature_names"]
MEDIANS_A: Dict[str, float] = meta_a["feature_medians"]
PLATT_COEF = float(meta_a["platt_coef"])
PLATT_INT = float(meta_a["platt_intercept"])

app = FastAPI(title="FurFund — AI Fundraising & Long-Stay Triage Engine", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory sandbox ledger for demo
SANDBOX_LEDGER: List[dict] = [
    {
        "tx_id": "FF-DEMO-001",
        "pet_name": "Uncle Boy (Senior Stray)",
        "amount_usd": 5.0,
        "sponsor_match_usd": 5.0,
        "payment_rail": "Touch 'n Go eWallet (Sandbox)",
        "fraud_score": 0.012,
        "fraud_decision": "APPROVED",
        "shelter_net_usd": 9.85,
        "timestamp": "Demo Seed"
    }
]


def compute_desc_svd(description: str) -> np.ndarray:
    tokens = re.findall(r"(?u)\b\w\w+\b", (description or "").lower())
    vec = np.zeros(len(TFIDF_IDF), dtype=np.float32)
    counts: Dict[int, int] = {}
    for tok in tokens:
        idx = TFIDF_VOCAB.get(tok)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1
    for idx, c in counts.items():
        vec[idx] = (1.0 + math.log(c)) * TFIDF_IDF[idx]
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return (SVD_COMPONENTS @ vec).astype(np.float32)


def run_model_a_prob(feat_vec: np.ndarray) -> float:
    raw_p = float(sess_a.run(None, {"float_input": feat_vec.reshape(1, -1).astype(np.float32)})[1][0, 1])
    eps = 1e-6
    p_clip = min(max(raw_p, eps), 1.0 - eps)
    logit = math.log(p_clip / (1.0 - p_clip))
    cal_logit = PLATT_COEF * logit + PLATT_INT
    return 1.0 / (1.0 + math.exp(-cal_logit))


class TriageInput(BaseModel):
    name: str = "Lucky"
    pet_type: int = Field(1, description="1=Dog, 2=Cat")
    age_months: float = Field(48.0, ge=0, le=300)
    breed1: int = 307
    breed2: int = 0
    gender: int = 1
    maturity_size: int = 2
    fur_length: int = 1
    vaccinated: int = 2  # 1=Yes, 2=No, 3=Not Sure
    dewormed: int = 2
    sterilized: int = 2
    health: int = 1      # 1=Healthy, 2=Minor Injury, 3=Serious Injury
    quantity: int = 1
    fee: float = 0.0
    state: int = 41326   # Selangor
    photo_amt: int = 1
    video_amt: int = 0
    description: str = "Friendly senior stray rescued near market. Needs vaccines and warm home."


def build_feature_vector_a(inp: TriageInput) -> np.ndarray:
    vals = dict(MEDIANS_A)
    desc = inp.description or ""
    name = inp.name or ""
    vals["Type"] = float(inp.pet_type)
    vals["Age"] = float(inp.age_months)
    vals["log_age"] = math.log1p(max(0.0, inp.age_months))
    vals["is_senior"] = 1.0 if inp.age_months >= 36 else 0.0
    vals["is_baby"] = 1.0 if inp.age_months <= 3 else 0.0
    vals["Breed1"] = float(inp.breed1)
    vals["Breed2"] = float(inp.breed2)
    vals["is_mixed_breed"] = 1.0 if (inp.breed2 > 0 or inp.breed1 == 307) else 0.0
    vals["Gender"] = float(inp.gender)
    vals["MaturitySize"] = float(inp.maturity_size)
    vals["FurLength"] = float(inp.fur_length)
    vals["Vaccinated"] = float(inp.vaccinated)
    vals["Dewormed"] = float(inp.dewormed)
    vals["Sterilized"] = float(inp.sterilized)
    vals["Health"] = float(inp.health)
    vals["med_care_count"] = float(int(inp.vaccinated == 1) + int(inp.dewormed == 1) + int(inp.sterilized == 1))
    vals["has_health_issue"] = 1.0 if inp.health > 1 else 0.0
    vals["Quantity"] = float(inp.quantity)
    vals["log_quantity"] = math.log1p(max(1, inp.quantity))
    vals["Fee"] = float(inp.fee)
    vals["log_fee"] = math.log1p(max(0.0, inp.fee))
    vals["is_free"] = 1.0 if inp.fee == 0 else 0.0
    vals["State"] = float(inp.state)
    vals["VideoAmt"] = float(inp.video_amt)
    vals["PhotoAmt"] = float(inp.photo_amt)
    vals["has_no_photo"] = 1.0 if inp.photo_amt == 0 else 0.0
    vals["has_name"] = 1.0 if len(name.strip()) > 0 else 0.0
    vals["name_len"] = float(len(name))
    vals["desc_len"] = float(len(desc))
    vals["log_desc_len"] = math.log1p(len(desc))
    vals["desc_words"] = float(len(desc.split()))
    vals["desc_exclam"] = float(desc.count("!"))
    vals["desc_upper_ratio"] = sum(1 for c in desc if c.isupper()) / (len(desc) + 1.0)
    vals["desc_has_urgent"] = 1.0 if re.search(r"urgent|rescue|abandon|injur|sick|stray|shelter", desc.lower()) else 0.0

    # Neutral defaults for metadata/sentiment if not uploaded from API
    vals["meta_n_imgs"] = float(inp.photo_amt)
    svd_v = compute_desc_svd(desc)
    for i in range(len(svd_v)):
        vals[f"desc_svd_{i}"] = float(svd_v[i])

    return np.asarray([vals[c] for c in FEAT_NAMES_A], dtype=np.float32)


@app.post("/api/triage")
def predict_triage(inp: TriageInput):
    t0 = time.perf_counter()
    vec = build_feature_vector_a(inp)
    prob = run_model_a_prob(vec)

    # Lightweight per-pet directional attributions via targeted counterfactual perturbations
    checks = [
        ("Age (Senior/Adult vs Young)", {"Age": 3.0, "log_age": math.log1p(3.0), "is_senior": 0.0, "is_baby": 1.0}),
        ("Photo Coverage (Current vs 5 Photos)", {"PhotoAmt": 5.0, "has_no_photo": 0.0, "meta_n_imgs": 5.0}),
        ("Medical Care (Vaccinated/Dewormed/Sterilized)", {"Vaccinated": 1.0, "Dewormed": 1.0, "Sterilized": 1.0, "med_care_count": 3.0}),
        ("Health Status (Healthy vs Injury)", {"Health": 1.0, "has_health_issue": 0.0}),
        ("Breed Mix (Purebred vs Mixed)", {"is_mixed_breed": 0.0, "Breed1": 266.0, "Breed2": 0.0}),
        ("Profile Story & Description", {"desc_len": 250.0, "log_desc_len": math.log1p(250.0), "desc_words": 45.0}),
    ]
    drivers = []
    for label, overrides in checks:
        alt = vec.copy()
        for k, v in overrides.items():
            if k in FEAT_NAMES_A:
                alt[FEAT_NAMES_A.index(k)] = v
        alt_p = run_model_a_prob(alt)
        delta = prob - alt_p  # positive means current value increases long-stay risk
        if abs(delta) >= 0.005:
            drivers.append({"factor": label, "risk_delta_pct": round(delta * 100, 1)})
    drivers.sort(key=lambda d: -abs(d["risk_delta_pct"]))

    if prob >= 0.50:
        tier = "CRITICAL"
        rec_usd = 5.0
        pkg = "Urgent Long-Stay Care & Vet Boost ($5 — 1:1 Sponsor Matched)"
    elif prob >= 0.30:
        tier = "ELEVATED"
        rec_usd = 3.0
        pkg = "Shelter Food & Visibility Boost ($3 — 1:1 Sponsor Matched)"
    else:
        tier = "STANDARD"
        rec_usd = 2.0
        pkg = "Community Starter Micro-Sponsorship ($2)"

    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pet_name": inp.name,
        "long_stay_probability": round(prob, 4),
        "long_stay_pct": round(prob * 100, 1),
        "urgency_tier": tier,
        "recommended_sponsorship_usd": rec_usd,
        "recommended_package": pkg,
        "top_drivers": drivers[:4],
        "baseline_rate_pct": round(meta_a["baseline_long_stay_rate"] * 100, 1),
        "inference_ms": round(lat_ms, 2)
    }


def extract_image_features_bytes(raw_bytes: bytes):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode uploaded image. Please upload a valid JPG or PNG.")
    h, w = img_bgr.shape[:2]
    aspect = float(w) / max(float(h), 1.0)
    log_area = math.log1p(float(w * h))

    scale = 256.0 / max(h, w)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
    h_ch, s_ch, v_ch = img_hsv[:, :, 0] / 180.0, img_hsv[:, :, 1] / 255.0, img_hsv[:, :, 2] / 255.0

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(np.log1p(lap.var()))
    edges = cv2.Canny(gray, 80, 160)
    edge_density = float((edges > 0).mean())

    ch, cw = gray.shape
    y0, y1 = ch // 4, 3 * ch // 4
    x0, x1 = cw // 4, 3 * cw // 4
    center_v = float(v_ch[y0:y1, x0:x1].mean())
    border_mask = np.ones_like(v_ch, dtype=bool)
    border_mask[y0:y1, x0:x1] = False
    border_v = float(v_ch[border_mask].mean()) if border_mask.any() else center_v
    center_v_diff = center_v - border_v

    center_lap = float(np.log1p(lap[y0:y1, x0:x1].var()))
    border_lap = float(np.log1p(lap[border_mask].var())) if border_mask.any() else center_lap
    center_sharp_ratio = center_lap / (border_lap + 0.1)

    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    colorfulness = float(np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))

    dark_frac = float((gray < 15).mean())
    bright_frac = float((gray > 240).mean())

    feats = [
        float(w), float(h), aspect, log_area,
        float(r.mean()), float(g.mean()), float(b.mean()),
        float(r.std()), float(g.std()), float(b.std()),
        float(h_ch.mean()), float(s_ch.mean()), float(v_ch.mean()),
        float(h_ch.std()), float(s_ch.std()), float(v_ch.std()),
        lap_var, edge_density, center_v, center_v_diff,
        center_lap, center_sharp_ratio, colorfulness, dark_frac + bright_frac
    ]
    diag = {
        "width": w, "height": h,
        "sharpness_log": round(lap_var, 2),
        "brightness": round(float(v_ch.mean()), 3),
        "center_contrast": round(center_v_diff, 3),
        "center_sharp_ratio": round(center_sharp_ratio, 2),
        "colorfulness": round(colorfulness, 3),
        "exposure_clip_pct": round((dark_frac + bright_frac) * 100, 1)
    }
    return feats, diag


@app.post("/api/photo-coach")
async def photo_coach(
    file: UploadFile = File(...),
    subject_focus: int = Form(1),
    eyes: int = Form(1),
    face: int = Form(1),
    near: int = Form(1),
    blur: int = Form(0),
    occlusion: int = Form(0),
    collage: int = Form(0),
    info: int = Form(0),
):
    t0 = time.perf_counter()
    raw = await file.read()
    try:
        img_feats, diag = extract_image_features_bytes(raw)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    flags = [
        float(subject_focus), float(eyes), float(face), float(near),
        0.0, 0.0, 0.0, float(collage), 0.0, float(occlusion), float(info), float(blur)
    ]
    vec = np.asarray(flags + img_feats, dtype=np.float32).reshape(1, -1)
    score = float(np.clip(sess_b.run(None, {"float_input": vec})[0].ravel()[0], 1.0, 100.0))

    p25 = meta_b["feature_p25"]
    tips = []
    if diag["sharpness_log"] < p25["laplacian_sharpness"] or blur == 1:
        tips.append("Sharpness is below the 25th percentile — hold the camera steady or tap the pet's eyes to focus.")
    if diag["brightness"] < p25["hsv_v_mean"]:
        tips.append("Photo is underexposed — move near a sunny window or shoot outdoors in soft shade.")
    if diag["center_sharp_ratio"] < 0.95:
        tips.append("Background is sharper than the center subject — step closer so the pet fills the frame.")
    if diag["exposure_clip_pct"] > 8.0:
        tips.append(f"{diag['exposure_clip_pct']}% of pixels are clipped dark/bright — avoid harsh direct flash or backlight.")
    if occlusion == 1:
        tips.append("Cage bars or clutter occlude the pet — shoot at eye level outside the enclosure when safe.")
    if collage == 1 or info == 1:
        tips.append("Avoid collages or text overlays on the main photo — single clean portraits convert better.")
    if eyes == 0 or face == 0:
        tips.append("Make sure both eyes and face are clearly visible — use a squeaky toy just above the lens.")
    if not tips:
        tips.append("Great framing, exposure, and focus! Ready for PetFinder.my listing & shareable sponsorship card.")

    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pawpularity_score": round(score, 1),
        "dataset_mean": round(meta_b["mean_pawpularity"], 1),
        "diagnostics": diag,
        "coaching_tips": tips,
        "inference_ms": round(lat_ms, 2)
    }


class FraudCheckoutInput(BaseModel):
    pet_name: str = "Uncle Boy"
    amount_usd: float = Field(5.0, ge=0.5, le=500.0)
    payment_rail: str = "Touch 'n Go eWallet (Sandbox)"
    sponsor_match: bool = True
    reqs_per_min_ip: float = 1.2
    device_accounts_24h: float = 1.0
    dwell_time_sec: float = 42.0
    inter_click_std_sec: float = 3.8
    geo_currency_mismatch: int = 0
    headless_ua_score: float = 0.06
    failed_attempts_1h: int = 0
    referrer_trust_score: float = 0.85


@app.post("/api/sandbox-donate")
def sandbox_donate(inp: FraudCheckoutInput):
    t0 = time.perf_counter()
    hour_sin = math.sin(2.0 * math.pi * (time.gmtime().tm_hour) / 24.0)
    vec = np.asarray([[
        inp.reqs_per_min_ip,
        inp.device_accounts_24h,
        inp.dwell_time_sec,
        inp.inter_click_std_sec,
        float(inp.geo_currency_mismatch),
        inp.headless_ua_score,
        inp.amount_usd,
        float(inp.failed_attempts_1h),
        inp.referrer_trust_score,
        hour_sin
    ]], dtype=np.float32)

    fraud_prob = float(sess_c.run(None, {"float_input": vec})[1][0, 1])
    if fraud_prob >= meta_c["block_threshold"]:
        decision = "BLOCKED"
        reason = "High bot/abuse probability detected — sponsor match withheld & checkout blocked."
    elif fraud_prob >= meta_c["review_threshold"]:
        decision = "CHALLENGE"
        reason = "Moderate anomaly score — step-up verification required before releasing sponsor match."
    else:
        decision = "APPROVED"
        reason = "Verified human donor session — sandbox donation & 1:1 sponsor match cleared."

    match_usd = inp.amount_usd if (inp.sponsor_match and decision == "APPROVED") else 0.0
    gross = (inp.amount_usd + match_usd) if decision == "APPROVED" else 0.0
    # FPX / eWallet fee ~1.5% in Malaysia
    net_shelter = round(gross * 0.985, 2) if decision == "APPROVED" else 0.0

    tx = {
        "tx_id": f"FF-{uuid.uuid4().hex[:8].upper()}",
        "pet_name": inp.pet_name,
        "amount_usd": round(inp.amount_usd, 2),
        "sponsor_match_usd": round(match_usd, 2),
        "payment_rail": inp.payment_rail,
        "fraud_score": round(fraud_prob, 4),
        "fraud_decision": decision,
        "reason": reason,
        "shelter_net_usd": net_shelter,
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "timestamp": time.strftime("%H:%M:%S IST")
    }
    SANDBOX_LEDGER.insert(0, tx)
    del SANDBOX_LEDGER[15:]
    return tx


@app.get("/api/ledger")
def get_ledger():
    approved = [x for x in SANDBOX_LEDGER if x["fraud_decision"] == "APPROVED"]
    blocked = [x for x in SANDBOX_LEDGER if x["fraud_decision"] != "APPROVED"]
    return {
        "transactions": SANDBOX_LEDGER,
        "total_shelter_net_usd": round(sum(x["shelter_net_usd"] for x in approved), 2),
        "approved_count": len(approved),
        "blocked_count": len(blocked),
    }


def _json_safe(obj):
    """Replace NaN/Infinity (not valid JSON) with None so responses always serialize."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


metrics_summary = _json_safe(metrics_summary)


@app.get("/api/metrics")
def get_metrics():
    return metrics_summary


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/api/sample-photos")
def list_sample_photos():
    files = sorted(p.name for p in (STATIC_DIR / "samples").glob("*.jpg"))
    return {"samples": [f"/static/samples/{name}" for name in files]}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))
