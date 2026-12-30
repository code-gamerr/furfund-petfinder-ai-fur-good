# FurFund — AI Fundraising & Long-Stay Triage for PetFinder.my

**Kaggle Hackathon Entry (`petfinder-ai-fur-good`)** · MIT Licensed · CPU-Only ONNX · $0/mo Render Free Tier

- **Live Demo:** https://furfund-qzfp.onrender.com
- **Public Kaggle Notebook:** https://www.kaggle.com/code/codegamerr/furfund-long-stay-triage-for-petfinder-ai-fur-good
- **Demo Video:** YouTube link to be added (placeholder)

![FurFund gallery cover](docs/screenshots/cover_1120x560.png)

The gallery cover image is available in [1120×560](docs/screenshots/cover_1120x560.png) and [560×280](docs/screenshots/cover_560x280.png).

## FurFund v2 Features
1. **Calibrated Long-Stay Triage (Model A):** Predicts >100-day stay risk (2x5-fold CV **0.8250 ROC-AUC**, **0.4538 QWK**, **2.34x lift** in Top-20% critical pets) with counterfactual risk drivers.
2. **EfficientNet-B0 CPU Photo Appeal Coach & Shareable Pet Card Studio (Model B):** Pretrained ImageNet-1k **EfficientNet-B0 FP32 ONNX** (16 MB, ~10 ms/image on 1-thread CPU) + Ridge head (6.7 KB) cuts CV RMSE from **20.48 to 18.46** (R² **0.196**; Ridge+LGBM fusion **18.39**, R² **0.202**), plus downloadable Pet Cards and tracked referral links.
3. **Shelter & Rescuer Priority Dashboard:** Ranks listings by live calibrated risk and suggests quick-fixes (add photos, expand story, upgrade cover photo) with before/after risk drops.
4. **Corporate 1:1 Sponsor Match & Cold-Start Anti-Fraud (Model C):** Lets brands fund 1:1 matching pools focused on high-risk long-stay pets, protected in <0.5 ms by a documented 6-regime LightGBM ONNX safeguard (211 KB, **0.9806 PR-AUC**, **0.9451 F1**).
5. **Unit Economics & Embeddable Widget:** Grounded in M+R Benchmarks 2026 (1% / 3% / 8% conversion sensitivity) and Malaysia payment rails (ToyyibPay NGO FPX, Touch 'n Go eWallet, DuitNow QR, Stripe Malaysia). Total live FastAPI RSS is **~150 MB** (fits Render's 512 MB Free Tier).

## Gallery
### Triage and Donations
![FurFund triage and donor flow](docs/screenshots/01_triage_donor_flow.png)

### Photo Coach and Referral Cards
![FurFund photo coach and share card](docs/screenshots/02_photo_coach_share_card.png)

### Shelter Priority Dashboard
![FurFund shelter priority dashboard](docs/screenshots/03_shelter_priority_dashboard.png)

### Corporate Sponsor Match
![FurFund corporate sponsor match](docs/screenshots/04_corporate_sponsor_match.png)

### Checkout, Fraud Filter and Unit Economics
![FurFund checkout, fraud filter and unit economics](docs/screenshots/05_checkout_antifraud_economics.png)

## Notebook
The [training notebook](notebook/petfinder_ai_fur_good.ipynb) trains all three models on CPU and exports ONNX artifacts. It processes all 14,993 adoption listings and all 9,912 Pawpularity images.

The latest completed public Kaggle CPU run took about 20 minutes and reported:
- **Long-stay triage ensemble:** 0.8252 ROC-AUC, 0.4524 QWK, 0.6428 PR-AUC. Unseen-rescuer GroupKFold AUC: 0.7526.
- **Photo appeal:** EfficientNet-B0 Ridge RMSE 18.46, R² 0.196; Ridge + LightGBM fusion RMSE 18.37, R² 0.204; classical-only LightGBM RMSE 20.52.
- **Fraud filter (synthetic data):** LightGBM ROC-AUC 0.9970, PR-AUC 0.9810, best F1 0.9431.

The metrics in the feature overview above are from the local training run used for the deployed app.

## API
| Feature | Endpoint |
|---|---|
| Triage | `POST /api/triage` |
| Photo upload | `POST /api/photo-coach` |
| Shelter dashboard | `GET /api/shelter/listings` |
| Sponsor match | `GET /api/sponsors`, `POST /api/sponsors/pledge` |
| Referrals | `GET /api/referrals`, `POST /api/referrals/track` |
| Sandbox checkout | `POST /api/checkout`, `GET /api/ledger` |
| Unit economics and metrics | `GET /api/unit-economics`, `GET /api/metrics` |

All demo checkouts are sandboxed. The fraud model is trained on synthetic logs.

## Run Locally
```bash
pip install -r app/requirements.txt
uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000
```
