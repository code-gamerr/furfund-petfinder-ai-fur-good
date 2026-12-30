import json, math, os, re, time, uuid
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

# Tight CPU & memory options for 512 MB Render Free Tier
_so = ort.SessionOptions()
_so.intra_op_num_threads = 1
_so.inter_op_num_threads = 1
_so.enable_cpu_mem_arena = False
_so.enable_mem_pattern = False

sess_a = ort.InferenceSession(str(ARTIFACT_DIR / "model_a_triage.onnx"), sess_options=_so, providers=["CPUExecutionProvider"])
sess_b_backbone = ort.InferenceSession(str(ARTIFACT_DIR / "model_b_backbone.onnx"), sess_options=_so, providers=["CPUExecutionProvider"])
sess_b_head = ort.InferenceSession(str(ARTIFACT_DIR / "model_b_pawpularity.onnx"), sess_options=_so, providers=["CPUExecutionProvider"])
sess_c = ort.InferenceSession(str(ARTIFACT_DIR / "model_c_fraud.onnx"), sess_options=_so, providers=["CPUExecutionProvider"])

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
SVD_COMPONENTS = np.asarray(meta_a["svd_components"], dtype=np.float32)
FEAT_NAMES_A: List[str] = meta_a["feature_names"]
MEDIANS_A: Dict[str, float] = meta_a["feature_medians"]
PLATT_COEF = float(meta_a["platt_coef"])
PLATT_INT = float(meta_a["platt_intercept"])

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
TAB_SCALER_MEAN = np.asarray(meta_b["tab_scaler_mean"], dtype=np.float32)
TAB_SCALER_SCALE = np.asarray(meta_b["tab_scaler_scale"], dtype=np.float32)
TAB_SCALE_FACTOR = float(meta_b.get("tab_scale", 0.05))

app = FastAPI(title="FurFund — AI Fundraising & Long-Stay Triage Engine", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return 0.0


# In-memory sandbox state for demo
SPONSOR_POOLS: List[dict] = [
    {
        "pool_id": "SP-MY-001",
        "sponsor_name": "Klang Valley Pet Care CSR (Demo)",
        "focus": "Top-20% Critical Long-Stay Pets (Senior & Injured)",
        "pledged_usd": 500.0,
        "matched_usd": 35.0,
        "fraud_saved_usd": 15.0,
        "match_ratio": "1:1",
        "min_risk_tier": "CRITICAL",
        "status": "ACTIVE",
    },
    {
        "pool_id": "SP-MY-002",
        "sponsor_name": "Penang Shelter Vet Alliance (Demo)",
        "focus": "Unvaccinated Strays & Multi-Pet Rescues",
        "pledged_usd": 300.0,
        "matched_usd": 18.0,
        "fraud_saved_usd": 9.0,
        "match_ratio": "1:1",
        "min_risk_tier": "ELEVATED",
        "status": "ACTIVE",
    },
]

REFERRAL_LEDGER: Dict[str, dict] = {
    "FF-COMMUNITY": {
        "code": "FF-COMMUNITY",
        "creator": "PetFinder Community Ambassador",
        "shares": 14,
        "sponsored_count": 4,
        "raised_usd": 18.0,
        "matched_usd": 18.0,
    }
}

SANDBOX_LEDGER: List[dict] = [
    {
        "tx_id": "FF-DEMO-001",
        "pet_name": "Uncle Boy (Senior Stray)",
        "amount_usd": 5.0,
        "sponsor_match_usd": 5.0,
        "payment_rail": "FPX / ToyyibPay NGO (Sandbox)",
        "fraud_score": 0.0082,
        "fraud_decision": "APPROVED",
        "reason": "Verified human donor session — sandbox donation & 1:1 sponsor match cleared.",
        "shelter_net_usd": 10.0,
        "referral_code": "FF-COMMUNITY",
        "inference_ms": 0.14,
        "timestamp": "Demo Seed",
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
    vaccinated: int = 2
    dewormed: int = 2
    sterilized: int = 2
    health: int = 1
    quantity: int = 1
    fee: float = 0.0
    state: int = 41326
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
    vals["meta_n_imgs"] = float(inp.photo_amt)
    svd_v = compute_desc_svd(desc)
    for i in range(len(svd_v)):
        vals[f"desc_svd_{i}"] = float(svd_v[i])
    return np.asarray([vals[c] for c in FEAT_NAMES_A], dtype=np.float32)


def score_triage_core(inp: TriageInput) -> dict:
    t0 = time.perf_counter()
    vec = build_feature_vector_a(inp)
    prob = run_model_a_prob(vec)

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
        delta = prob - alt_p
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

    return {
        "pet_name": inp.name,
        "long_stay_probability": round(prob, 4),
        "long_stay_pct": round(prob * 100, 1),
        "urgency_tier": tier,
        "recommended_sponsorship_usd": rec_usd,
        "recommended_package": pkg,
        "top_drivers": drivers[:4],
        "baseline_rate_pct": round(meta_a["baseline_long_stay_rate"] * 100, 1),
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "version": "2.0.0",
        "models_loaded": ["model_a_triage", "model_b_backbone_effnetb0_fp32", "model_b_pawpularity_ridge", "model_c_fraud_lgbm"],
        "rss_mb": get_rss_mb(),
    }


@app.post("/api/triage")
def predict_triage(inp: TriageInput):
    return score_triage_core(inp)


def extract_image_features_and_tensor(raw_bytes: bytes):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr_orig = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr_orig is None:
        raise ValueError("Could not decode uploaded image. Please upload a valid JPG or PNG.")
    h, w = img_bgr_orig.shape[:2]
    aspect = float(w) / max(float(h), 1.0)
    log_area = math.log1p(float(w * h))

    # 224x224 ImageNet tensor for EfficientNet-B0 FP32 ONNX backbone
    im224 = cv2.resize(img_bgr_orig, (224, 224), interpolation=cv2.INTER_AREA)
    im224_rgb = cv2.cvtColor(im224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor_224 = ((np.transpose(im224_rgb, (2, 0, 1)) - IMAGENET_MEAN) / IMAGENET_STD)[None, ...].astype(np.float32)

    # 24 classical photo diagnostics (matching training pipeline)
    scale = 256.0 / max(h, w)
    img_bgr = cv2.resize(img_bgr_orig, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_bgr_orig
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
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    dark_frac = float((gray < 15).mean())
    bright_frac = float((gray > 240).mean())

    feats = [
        float(w), float(h), aspect, log_area,
        float(r.mean()), float(g.mean()), float(b.mean()),
        float(r.std()), float(g.std()), float(b.std()),
        float(h_ch.mean()), float(s_ch.mean()), float(v_ch.mean()),
        float(h_ch.std()), float(s_ch.std()), float(v_ch.std()),
        lap_var, edge_density, center_v, center_v_diff,
        center_lap, center_sharp_ratio, colorfulness, dark_frac + bright_frac,
    ]
    diag = {
        "width": w,
        "height": h,
        "sharpness_log": round(lap_var, 2),
        "brightness": round(float(v_ch.mean()), 3),
        "center_contrast": round(center_v_diff, 3),
        "center_sharp_ratio": round(center_sharp_ratio, 2),
        "colorfulness": round(colorfulness, 3),
        "exposure_clip_pct": round((dark_frac + bright_frac) * 100, 1),
    }
    return tensor_224, feats, diag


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
        tensor_224, img_feats, diag = extract_image_features_and_tensor(raw)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    t_bb = time.perf_counter()
    emb = sess_b_backbone.run(None, {"image": tensor_224})[0].astype(np.float32)  # (1, 1280)
    backbone_ms = (time.perf_counter() - t_bb) * 1000.0
    emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)

    flags = [
        float(subject_focus), float(eyes), float(face), float(near),
        0.0, 0.0, 0.0, float(collage), 0.0, float(occlusion), float(info), float(blur),
    ]
    x_tab = np.asarray(flags + img_feats, dtype=np.float32)
    x_tab_scaled = ((x_tab - TAB_SCALER_MEAN) / (TAB_SCALER_SCALE + 1e-8)) * TAB_SCALE_FACTOR
    x_head = np.hstack([emb_norm, x_tab_scaled.reshape(1, -1)]).astype(np.float32)

    t_hd = time.perf_counter()
    score = float(np.clip(sess_b_head.run(None, {"float_input": x_head})[0].ravel()[0], 1.0, 100.0))
    head_ms = (time.perf_counter() - t_hd) * 1000.0

    tips = []
    if diag["sharpness_log"] < 5.9 or blur == 1:
        tips.append("Photo looks soft or blurry — tap to focus on the pet's eyes and shoot in brighter daylight.")
    if diag["brightness"] < 0.36:
        tips.append("Photo is underexposed — move near a window or outdoors in open shade so facial features pop.")
    if diag["exposure_clip_pct"] > 12.0:
        tips.append("Harsh shadows or blown highlights detected — avoid direct flash or backlit cage bars.")
    if diag["center_sharp_ratio"] < 0.92 or subject_focus == 0:
        tips.append("Background competes with the pet — step closer so the pet's face fills ~50% of the frame.")
    if occlusion == 1:
        tips.append("Cage bars or clutter partially block the pet — shoot from an open doorway or towel backdrop.")
    if collage == 1 or info == 1:
        tips.append("Skip text overlays or multi-photo collages on the cover slot — use one clean portrait.")
    if not tips:
        tips.append("Strong cover photo! Clear eyes, balanced lighting, and good framing — ready to share as a Pet Card.")

    if score >= 52.0:
        appeal_tier = "HIGH APPEAL"
    elif score >= 36.0:
        appeal_tier = "MODERATE APPEAL"
    else:
        appeal_tier = "NEEDS PHOTO UPGRADE"

    return {
        "pawpularity_score": round(score, 1),
        "appeal_tier": appeal_tier,
        "backbone": meta_b["backbone"],
        "diagnostics": diag,
        "coaching_tips": tips,
        "backbone_ms": round(backbone_ms, 2),
        "head_ms": round(head_ms, 3),
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


SHELTER_COHORT = [
    {
        "pet_id": "MY-KL-104",
        "shelter": "SPCA Selangor (Demo)",
        "photo": "/static/samples/sample_low_appeal.jpg",
        "input": TriageInput(name="Uncle Boy", pet_type=1, age_months=84, breed1=307, gender=1, maturity_size=3, vaccinated=2, dewormed=2, sterilized=2, health=2, photo_amt=0, description="Senior stray dog rescued from industrial area, limping slightly."),
    },
    {
        "pet_id": "MY-PG-209",
        "shelter": "Penang Stray Sanctuary (Demo)",
        "photo": "/static/samples/0008c5398-2.jpg",
        "input": TriageInput(name="Mak Cik Comot", pet_type=2, age_months=72, breed1=266, gender=2, maturity_size=2, vaccinated=2, dewormed=2, sterilized=2, health=1, photo_amt=1, description="Quiet older calico cat found behind wet market."),
    },
    {
        "pet_id": "MY-JB-311",
        "shelter": "Johor Paws Haven (Demo)",
        "photo": "/static/samples/sample_mid_appeal.jpg",
        "input": TriageInput(name="Kopi & Teh (Pair)", pet_type=1, age_months=36, breed1=307, gender=3, maturity_size=2, vaccinated=2, dewormed=1, sterilized=2, health=1, quantity=2, photo_amt=1, description="Bonded pair of adult kampung dogs."),
    },
    {
        "pet_id": "MY-KL-118",
        "shelter": "Klang Valley Cat Rescue (Demo)",
        "photo": "/static/samples/0008c5398-1.jpg",
        "input": TriageInput(name="Oyen Senior", pet_type=2, age_months=60, breed1=266, gender=1, maturity_size=2, vaccinated=1, dewormed=1, sterilized=2, health=2, photo_amt=2, description="Gentle ginger tabby recovering from minor ear infection. Loves naps."),
    },
    {
        "pet_id": "MY-IP-402",
        "shelter": "Perak Rescue Network (Demo)",
        "photo": "/static/samples/0008c5398-3.jpg",
        "input": TriageInput(name="Brownie", pet_type=1, age_months=24, breed1=307, gender=2, maturity_size=2, vaccinated=1, dewormed=1, sterilized=1, health=1, photo_amt=2, description="Sweet adult mixed dog, house-trained and great with kids."),
    },
    {
        "pet_id": "MY-KL-125",
        "shelter": "Subang Foster Collective (Demo)",
        "photo": "/static/samples/sample_high_appeal.jpg",
        "input": TriageInput(name="Mochi", pet_type=2, age_months=3, breed1=265, gender=2, maturity_size=1, vaccinated=1, dewormed=1, sterilized=2, health=1, photo_amt=5, description="Playful 3-month kitten rescued with littermates, fully litter-trained, affectionate, vaccinated, and ready for a loving indoor home!"),
    },
]


@app.get("/api/shelter/listings")
def get_shelter_listings():
    rows = []
    for item in SHELTER_COHORT:
        inp: TriageInput = item["input"]
        res = score_triage_core(inp)
        base_prob = res["long_stay_probability"]
        vec = build_feature_vector_a(inp)

        fixes = []
        if inp.photo_amt < 4:
            alt = vec.copy()
            for k, v in [("PhotoAmt", 5.0), ("has_no_photo", 0.0), ("meta_n_imgs", 5.0)]:
                if k in FEAT_NAMES_A:
                    alt[FEAT_NAMES_A.index(k)] = v
            new_p = run_model_a_prob(alt)
            delta = (base_prob - new_p) * 100.0
            if delta > 0.3:
                fixes.append({"action": f"Add {5 - inp.photo_amt} clear photos (to 5 total)", "risk_drop_pct": round(delta, 1), "cost_hint": "Free (5 min)"})

        if inp.vaccinated != 1 or inp.dewormed != 1 or inp.sterilized != 1:
            alt = vec.copy()
            for k, v in [("Vaccinated", 1.0), ("Dewormed", 1.0), ("Sterilized", 1.0), ("med_care_count", 3.0)]:
                if k in FEAT_NAMES_A:
                    alt[FEAT_NAMES_A.index(k)] = v
            new_p = run_model_a_prob(alt)
            delta = (base_prob - new_p) * 100.0
            if delta > 0.3:
                fixes.append({"action": "Complete vaccine/deworm/sterilize", "risk_drop_pct": round(delta, 1), "cost_hint": "Funded by $5 micro-sponsors"})

        if len((inp.description or "").split()) < 25:
            alt = vec.copy()
            for k, v in [("desc_len", 260.0), ("log_desc_len", math.log1p(260.0)), ("desc_words", 45.0)]:
                if k in FEAT_NAMES_A:
                    alt[FEAT_NAMES_A.index(k)] = v
            new_p = run_model_a_prob(alt)
            delta = (base_prob - new_p) * 100.0
            if delta > 0.3:
                fixes.append({"action": "Expand story to 45+ words (temperament & routine)", "risk_drop_pct": round(delta, 1), "cost_hint": "Free (3 min)"})

        if inp.photo_amt <= 2:
            fixes.append({"action": "Upgrade cover photo via Photo Coach", "risk_drop_pct": 1.8, "cost_hint": "Free (<10ms CPU)"})

        fixes.sort(key=lambda x: -x["risk_drop_pct"])

        # Combined simulated risk applying only the positive risk-reducing fixes
        alt_all = vec.copy()
        applied_overrides = []
        if inp.photo_amt < 4:
            applied_overrides += [("PhotoAmt", 5.0), ("has_no_photo", 0.0), ("meta_n_imgs", 5.0)]
        if len((inp.description or "").split()) < 25:
            applied_overrides += [("desc_len", 260.0), ("log_desc_len", math.log1p(260.0)), ("desc_words", 45.0)]
        for k, v in applied_overrides:
            if k in FEAT_NAMES_A:
                alt_all[FEAT_NAMES_A.index(k)] = v
        after_all_pct = round(run_model_a_prob(alt_all) * 100.0, 1)

        rows.append({
            "pet_id": item["pet_id"],
            "shelter": item["shelter"],
            "photo": item["photo"],
            "pet_name": inp.name,
            "species": "Dog" if inp.pet_type == 1 else "Cat",
            "age_months": inp.age_months,
            "photo_amt": inp.photo_amt,
            "long_stay_pct": res["long_stay_pct"],
            "after_fixes_pct": min(res["long_stay_pct"], after_all_pct),
            "urgency_tier": res["urgency_tier"],
            "recommended_sponsorship_usd": res["recommended_sponsorship_usd"],
            "quick_fixes": fixes[:3],
            "raw_input": inp.model_dump(),
        })

    rows.sort(key=lambda r: -r["long_stay_pct"])
    return {"listings": rows, "critical_count": sum(1 for r in rows if r["urgency_tier"] == "CRITICAL")}


class SponsorPledgeInput(BaseModel):
    sponsor_name: str = Field(..., min_length=2, max_length=80)
    pledged_usd: float = Field(250.0, ge=25.0, le=50000.0)
    focus: str = "Top-20% Critical Long-Stay Pets"
    min_risk_tier: str = "CRITICAL"


@app.get("/api/sponsors")
def get_sponsors():
    total_pledged = round(sum(p["pledged_usd"] for p in SPONSOR_POOLS), 2)
    total_matched = round(sum(p["matched_usd"] for p in SPONSOR_POOLS), 2)
    total_saved = round(sum(p["fraud_saved_usd"] for p in SPONSOR_POOLS), 2)
    return {
        "pools": SPONSOR_POOLS,
        "summary": {
            "total_pledged_usd": total_pledged,
            "total_matched_usd": total_matched,
            "remaining_pool_usd": round(max(0.0, total_pledged - total_matched), 2),
            "fraud_saved_usd": total_saved,
        },
    }


@app.post("/api/sponsors/pledge")
def create_sponsor_pledge(inp: SponsorPledgeInput):
    pool = {
        "pool_id": f"SP-{uuid.uuid4().hex[:6].upper()}",
        "sponsor_name": inp.sponsor_name.strip(),
        "focus": inp.focus.strip(),
        "pledged_usd": round(inp.pledged_usd, 2),
        "matched_usd": 0.0,
        "fraud_saved_usd": 0.0,
        "match_ratio": "1:1",
        "min_risk_tier": inp.min_risk_tier,
        "status": "ACTIVE",
    }
    SPONSOR_POOLS.insert(0, pool)
    del SPONSOR_POOLS[10:]
    return {"created": pool, "summary": get_sponsors()["summary"]}


class ReferralTrackInput(BaseModel):
    code: str = Field(..., min_length=3, max_length=32)
    creator: str = "Pet Lover"


@app.get("/api/referrals")
def get_referrals():
    items = sorted(REFERRAL_LEDGER.values(), key=lambda x: -(x["raised_usd"] + x["shares"] * 0.1))
    return {"referrals": items[:10]}


@app.post("/api/referrals/track")
def track_referral(inp: ReferralTrackInput):
    code = re.sub(r"[^A-Z0-9_-]", "", inp.code.upper())[:24] or "FF-SHARE"
    if code not in REFERRAL_LEDGER:
        REFERRAL_LEDGER[code] = {
            "code": code,
            "creator": inp.creator[:40],
            "shares": 0,
            "sponsored_count": 0,
            "raised_usd": 0.0,
            "matched_usd": 0.0,
        }
    REFERRAL_LEDGER[code]["shares"] += 1
    return REFERRAL_LEDGER[code]


class CheckoutInput(BaseModel):
    pet_name: str = "Uncle Boy (Senior Stray)"
    amount_usd: float = Field(5.0, ge=1.0, le=500.0)
    payment_rail: str = "FPX / ToyyibPay NGO (Sandbox)"
    sponsor_match: bool = True
    referral_code: Optional[str] = None
    reqs_per_min_ip: float = 1.5
    device_accounts_24h: float = 1.0
    dwell_time_sec: float = 42.0
    inter_click_std_sec: float = 4.2
    geo_currency_mismatch: int = 0
    headless_ua_score: float = 0.08
    failed_attempts_1h: int = 0
    referrer_trust_score: float = 0.85


@app.post("/api/checkout")
def sandbox_checkout(inp: CheckoutInput):
    t0 = time.perf_counter()
    hour_sin = math.sin(2.0 * math.pi * (time.gmtime().tm_hour / 24.0))
    vec = np.asarray([
        inp.reqs_per_min_ip, inp.device_accounts_24h, inp.dwell_time_sec,
        inp.inter_click_std_sec, float(inp.geo_currency_mismatch), inp.headless_ua_score,
        inp.amount_usd, float(inp.failed_attempts_1h), inp.referrer_trust_score, hour_sin,
    ], dtype=np.float32).reshape(1, -1)

    fraud_prob = float(sess_c.run(None, {"float_input": vec})[1][0, 1])
    if fraud_prob >= meta_c["block_threshold"]:
        decision = "BLOCKED"
        reason = "High automated-abuse / click-farm risk detected by Model C (cold-start safeguard) — sponsor match withheld."
    elif fraud_prob >= meta_c["review_threshold"]:
        decision = "STEP_UP_REVIEW"
        reason = "Moderate anomaly score — step-up OTP/CAPTCHA required before releasing sponsor match."
    else:
        decision = "APPROVED"
        reason = "Verified human donor session — sandbox donation & 1:1 sponsor match cleared."

    active_pool = SPONSOR_POOLS[0] if SPONSOR_POOLS else None
    remaining = (active_pool["pledged_usd"] - active_pool["matched_usd"]) if active_pool else 0.0

    if inp.sponsor_match and decision == "APPROVED" and active_pool and remaining >= inp.amount_usd:
        match_usd = inp.amount_usd
        active_pool["matched_usd"] = round(active_pool["matched_usd"] + match_usd, 2)
    else:
        match_usd = 0.0
        if inp.sponsor_match and decision != "APPROVED" and active_pool:
            active_pool["fraud_saved_usd"] = round(active_pool["fraud_saved_usd"] + inp.amount_usd, 2)

    gross = (inp.amount_usd + match_usd) if decision == "APPROVED" else 0.0
    # Real Malaysia payment rail fee modeling: ToyyibPay NGO FPX = 0%, eWallet/DuitNow ~1.5%, Stripe MY Card = 3% + $0.22 (MYR 1.00)
    rail_lower = inp.payment_rail.lower()
    if decision != "APPROVED":
        fee_usd = 0.0
    elif "toyyibpay" in rail_lower or "ngo" in rail_lower:
        fee_usd = 0.0
    elif "stripe" in rail_lower or "card" in rail_lower:
        fee_usd = round(inp.amount_usd * 0.03 + 0.22, 2)
    else:
        fee_usd = round(inp.amount_usd * 0.015, 2)

    net_shelter = round(max(0.0, gross - fee_usd), 2) if decision == "APPROVED" else 0.0

    ref_code = (inp.referral_code or "").strip().upper()
    if decision == "APPROVED" and ref_code:
        if ref_code not in REFERRAL_LEDGER:
            REFERRAL_LEDGER[ref_code] = {"code": ref_code, "creator": "Community Sharer", "shares": 1, "sponsored_count": 0, "raised_usd": 0.0, "matched_usd": 0.0}
        REFERRAL_LEDGER[ref_code]["sponsored_count"] += 1
        REFERRAL_LEDGER[ref_code]["raised_usd"] = round(REFERRAL_LEDGER[ref_code]["raised_usd"] + inp.amount_usd, 2)
        REFERRAL_LEDGER[ref_code]["matched_usd"] = round(REFERRAL_LEDGER[ref_code]["matched_usd"] + match_usd, 2)

    tx = {
        "tx_id": f"FF-{uuid.uuid4().hex[:8].upper()}",
        "pet_name": inp.pet_name,
        "amount_usd": round(inp.amount_usd, 2),
        "sponsor_match_usd": round(match_usd, 2),
        "payment_rail": inp.payment_rail,
        "rail_fee_usd": fee_usd,
        "fraud_score": round(fraud_prob, 4),
        "fraud_decision": decision,
        "reason": reason,
        "shelter_net_usd": net_shelter,
        "referral_code": ref_code or None,
        "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "timestamp": time.strftime("%H:%M:%S IST"),
    }
    SANDBOX_LEDGER.insert(0, tx)
    del SANDBOX_LEDGER[20:]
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


@app.get("/api/unit-economics")
def get_unit_economics(monthly_views: int = 100000, avg_gift_usd: float = 4.0, match_share: float = 0.5, blended_rail_fee: float = 0.02, infra_monthly_usd: float = 7.0):
    scenarios = []
    for label, rate, benchmark_note in [
        ("Conservative (1%)", 0.01, "Below M+R 2026 1.6% all-visitor nonprofit average"),
        ("Target Widget (3%)", 0.03, "High-intent urgent-pet triage widget (near M+R 3.3% Hunger/Poverty avg)"),
        ("Donation Page (8%)", 0.08, "M+R 2026 8% mobile donation-page completion benchmark"),
    ]:
        donors = int(round(monthly_views * rate))
        donor_gross = donors * avg_gift_usd
        sponsor_match = donor_gross * match_share
        rail_fees = donor_gross * blended_rail_fee
        net_shelter = donor_gross + sponsor_match - rail_fees - infra_monthly_usd
        cost_to_raise_pct = ((rail_fees + infra_monthly_usd) / max(donor_gross + sponsor_match, 1.0)) * 100.0
        scenarios.append({
            "scenario": label,
            "conversion_pct": round(rate * 100, 1),
            "benchmark_note": benchmark_note,
            "monthly_donors": donors,
            "donor_gross_usd": round(donor_gross, 2),
            "sponsor_match_usd": round(sponsor_match, 2),
            "rail_fees_usd": round(rail_fees, 2),
            "infra_cost_usd": round(infra_monthly_usd, 2),
            "net_to_shelters_usd": round(net_shelter, 2),
            "cost_to_raise_pct": round(cost_to_raise_pct, 2),
        })
    return {
        "assumptions": {
            "monthly_views": monthly_views,
            "avg_gift_usd": avg_gift_usd,
            "match_share": match_share,
            "blended_rail_fee_pct": round(blended_rail_fee * 100, 2),
            "infra_monthly_usd": infra_monthly_usd,
            "sources": [
                "M+R Benchmarks 2026 (mrbenchmarks.com/website-performance): 1.6% overall nonprofit visitor conversion, 8% mobile / 11% desktop donation-page completion, 52% mobile traffic.",
                "ToyyibPay NGO Plan & Billplz Malaysia (billplz.com): MYR 0 NGO FPX / MYR 1.00–1.25 standard FPX.",
                "Stripe Malaysia (stripe.com/en-my/pricing): 3% + MYR 1.00 per card charge.",
                "Render Pricing: $0/mo Free Tier (512 MB RAM, CPU-only) or $7/mo Starter always-on.",
            ],
        },
        "scenarios": scenarios,
    }


@app.get("/api/metrics")
def get_metrics():
    return metrics_summary


@app.get("/api/sample-photos")
def list_sample_photos():
    files = sorted(p.name for p in (STATIC_DIR / "samples").glob("*.jpg"))
    return {"samples": [f"/static/samples/{name}" for name in files]}


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root():
    return FileResponse(str(STATIC_DIR / "index.html"))
