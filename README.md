# FurFund: AI Fundraising and Long-Stay Triage for PetFinder.my

FurFund is an entry for the Kaggle hackathon [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good). It is an embeddable fundraising tool for PetFinder.my, shelters and rescuers. Three small CPU-only ONNX models (about 844 KB together) sit behind a FastAPI app with a static web UI and a one-line embeddable widget.

![FurFund long-stay triage screen](docs/screenshots/01_triage_live.png)

## Links

- Live demo: https://furfund-qzfp.onrender.com
- Public Kaggle notebook: https://www.kaggle.com/code/codegamerr/furfund-long-stay-triage-for-petfinder-ai-fur-good
- Source code: this repository (MIT license)

## What it does

1. **Long-stay triage (Model A).** Scores a pet listing for the probability that it stays unadopted for more than 100 days (`AdoptionSpeed == 4`), explains the main risk drivers, assigns an urgency tier and suggests a $2 to $5 micro-sponsorship aimed at high-risk pets.
2. **Photo coach and shareable pet card (Model B).** Scores an uploaded photo with 12 composition flags plus 24 fast OpenCV features, gives concrete sharpness, exposure and framing tips, and builds a shareable sponsorship card.
3. **Sandbox checkout with bot and fraud filter (Model C).** Simulates Touch 'n Go, FPX and card donations with a 1:1 sponsor match, and screens each donation for bot-like behaviour before the match is released. No real payments are processed.
4. **Embeddable widget.** `app/static/widget.js` renders a sponsorship card that any listing page can embed with one `<script>` tag.

All payments in the demo are sandbox simulations.

## Model results

Numbers below come from the notebook (`notebook/petfinder_ai_fur_good.ipynb`), which uses 2x5-fold repeated stratified cross-validation with fold-safe TF-IDF and SVD.

### Model A: adoption speed and long-stay risk (14,993 listings)

| Model | QWK (mean ± std) | Long-stay AUC (mean ± std) |
| --- | --- | --- |
| Linear, tabular only | 0.3357 ± 0.0107 | 0.7564 ± 0.0094 |
| LightGBM | 0.4487 ± 0.0168 | 0.8248 ± 0.0073 |
| XGBoost | 0.4451 ± 0.0139 | 0.8200 ± 0.0093 |
| CatBoost | 0.4448 ± 0.0136 | 0.8205 ± 0.0079 |
| Blend ensemble | 0.4538 ± 0.0148 | 0.8250 ± 0.0080 |

- GroupKFold by `RescuerID` (shelters not seen in training): AUC 0.7518 ± 0.0094, QWK 0.3751 ± 0.0102.
- Platt calibration lowers ECE from 0.0157 to 0.0097.
- The top 20% highest-risk pets have a 65.6% long-stay rate versus 28.0% overall (2.34x lift) and include 46.9% of all long-stay pets.

### Model B: photo pawpularity (9,912 photos)

| Model | RMSE (mean ± std) | R² |
| --- | --- | --- |
| Mean baseline | 20.5901 ± 0.1984 | 0.0000 |
| CatBoost | 20.4781 ± 0.1674 | 0.0108 |
| Blend ensemble | 20.5054 ± 0.1746 | 0.0081 |

These classical features explain only about 1% of pawpularity variance, so Model B is presented as a cheap photo-quality and framing coach, not as a predictor of popularity.

### Model C: donation fraud filter (10,000 synthetic events, 8% fraud)

| Model | ROC-AUC (mean ± std) |
| --- | --- |
| IsolationForest | 0.9821 ± 0.0039 |
| LogisticRegression | 0.9996 ± 0.0004 |
| LightGBM | 0.9994 ± 0.0005 |

Model C is trained on documented synthetic logs, so it would need retraining on real donation telemetry before production use.

### Export

| Artifact | Size |
| --- | --- |
| `artifacts/model_a_triage.onnx` | 360.4 KB |
| `artifacts/model_b_pawpularity.onnx` | 326.7 KB |
| `artifacts/model_c_fraud.onnx` | 157.2 KB |

## Repository layout

```
app/            FastAPI service (main.py), static UI (static/index.html), widget (static/widget.js)
artifacts/      ONNX models, model metadata, metrics summary and plots
notebook/       Kaggle notebook that trains, validates and exports the models
docs/screenshots/  App screenshots
render.yaml     Render Blueprint (free web service)
```

The competition data is not included. Download it from the competition data page after accepting the rules.

## Run locally

```bash
git clone https://github.com/code-gamerr/furfund-petfinder-ai-fur-good.git
cd furfund-petfinder-ai-fur-good
python -m venv .venv && source .venv/bin/activate
pip install -r app/requirements.txt
uvicorn main:app --app-dir app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000. The API docs are at http://localhost:8000/docs.

Example requests:

```bash
curl -X POST http://localhost:8000/api/triage -H "Content-Type: application/json" \
  -d '{"name":"Ah Boy","pet_type":1,"age_months":78,"photo_amt":0,"vaccinated":2,"health":2,"description":"Senior stray dog with minor leg injury"}'

curl -X POST http://localhost:8000/api/photo-coach -F "file=@app/static/samples/0008c5398-1.jpg" -F "subject_focus=1"

curl -X POST http://localhost:8000/api/sandbox-donate -H "Content-Type: application/json" \
  -d '{"pet_name":"Ah Boy","amount_usd":5,"reqs_per_min_ip":1.1,"dwell_time_sec":48}'
```

## Deploy on Render

`render.yaml` describes a free Python web service. In Render choose **New > Blueprint**, pick this repository, and deploy. Or create a web service manually with:

- Build command: `pip install -r app/requirements.txt`
- Start command: `uvicorn main:app --app-dir app --host 0.0.0.0 --port $PORT`
- Health check path: `/healthz`

On the free plan the service sleeps after inactivity, so the first request after idle time can take about a minute (cold start).

## Screenshots

| Photo coach and share card | Sandbox checkout and fraud filter | Embeddable widget |
| --- | --- | --- |
| ![Photo coach](docs/screenshots/02_photo_coach_and_card.png) | ![Checkout](docs/screenshots/03_checkout_fraud_filter.png) | ![Widget](docs/screenshots/04_embeddable_widget.png) |

## License

MIT. See [LICENSE](LICENSE). The competition datasets remain under Kaggle's competition terms.
