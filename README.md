# FurFund — AI Fundraising & Long-Stay Triage for PetFinder.my

**Kaggle Hackathon Entry (`petfinder-ai-fur-good`)** · MIT Licensed · CPU-Only ONNX · $0/mo Render Free Tier

- **Live Demo:** https://furfund-qzfp.onrender.com
- **Public Kaggle Notebook:** https://www.kaggle.com/code/codegamerr/furfund-long-stay-triage-for-petfinder-ai-fur-good

## What FurFund Does
1. **Calibrated Long-Stay Triage (Model A):** Predicts >100-day stay risk (2x5-fold CV **0.8250 ROC-AUC**, **0.4538 QWK**, **2.34x lift** in Top-20% critical pets) with counterfactual risk drivers.
2. **EfficientNet-B0 CPU Photo Appeal Coach & Shareable Pet Card Studio (Model B):** Pretrained ImageNet-1k **EfficientNet-B0 FP32 ONNX** (16 MB, ~10 ms/image on 1-thread CPU) + Ridge head (6.7 KB) cuts CV RMSE from **20.48 to 18.46** (R² **0.196**; Ridge+LGBM fusion **18.39**, R² **0.202**), plus downloadable Pet Cards and tracked referral links.
3. **Shelter & Rescuer Priority Dashboard:** Ranks listings by live calibrated risk and surfaces exact counterfactual quick-fixes (add photos, expand story, upgrade cover photo) with before/after risk drops.
4. **Corporate 1:1 Sponsor Match & Cold-Start Anti-Fraud (Model C):** Lets brands fund 1:1 matching pools strictly for Top-20% critical pets, protected in <0.5 ms by a documented 6-regime LightGBM ONNX safeguard (211 KB, **0.9806 PR-AUC**, **0.9451 F1**).
5. **Unit Economics & Embeddable Widget:** Grounded in M+R Benchmarks 2026 (1% / 3% / 8% conversion sensitivity) and Malaysia payment rails (ToyyibPay NGO FPX, Touch 'n Go eWallet, DuitNow QR, Stripe Malaysia). Total live FastAPI RSS is **~150 MB** (fits Render's 512 MB Free Tier).

## Run Locally
```bash
pip install -r app/requirements.txt
uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000
```
