---
title: PitWall F1 Race Winner Prediction
emoji: 🏁
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: F1 win probabilities, tested on races the model never saw
---

# PitWall: F1 race winner prediction

PitWall gives every driver on the Formula 1 grid a probability of winning the next Grand Prix, before and after qualifying, and explains what drives each number.

**Live demo:** `https://huggingface.co/spaces/<your-username>/pitwall` · **API docs:** `/docs`

![PitWall screenshot](docs/screenshot.png)

## Results

Walk-forward backtest on **153 races (2020 to 2026)**. For each season the model was retrained using only earlier seasons, then asked to call every race. Model settings were chosen on 2014–2019, and 2020+ was not looked at until the end.

| Method | Favourite won | Winner in top 3 | Log loss ↓ | Brier ↓ |
|---|---|---|---|---|
| **PitWall ensemble (after qualifying)** | **61%** | **90%** | **1.25** | **0.57** |
| Gradient boosting only (after qualifying) | 61% | 92% | 1.25 | 0.58 |
| Logistic regression only (after qualifying) | 58% | 88% | 1.29 | 0.57 |
| PitWall (before qualifying) | 46% | 81% | 1.55 | 0.68 |
| Baseline: pole sitter wins | 57% | 65% | 5.89 | 0.86 |
| Baseline: historical win rate by grid slot | 57% | 85% | 1.49 | 0.63 |
| Baseline: championship leader wins | 45% | 52% | 7.18 | 1.06 |
| Baseline: best recent form wins | 41% | 46% | 8.14 | 1.18 |

What this says, honestly:

- Starting from pole is already a strong predictor (57%). PitWall adds a few points on picking the exact winner, but its real gain is in **ranking and probability quality**: the winner is in its top 3 in 90% of races (vs 65%), and its log loss is 16% lower than the best probabilistic baseline.
- The probabilities are **calibrated**: drivers given about 34% won about 36% of the time, and those given about 45% won about 46% (see the reliability chart in the app).
- Before qualifying the problem is much harder (46%), and the 2026 regulation reset hurt that model most, since past form says less about a new car.

## How it works

```
data/raw/*.csv ──► features.py ──► model.py ──► evaluate.py ──► artifacts/ ──► FastAPI + web UI
(Ergast/Jolpica)   31 leak-free     GB + LR       walk-forward     models,        /api/predict
                   signals per      blend,        backtest vs      report.json    /api/what-if
                   driver-race      softmax-like  4 baselines                     /metrics
                                    per race
```

1. **Data**: every race, qualifying session, sprint and standings table since 1950 (Ergast format, CC0). `scripts/refresh_data.py` pulls the latest.
2. **Features** (`f1pred/features.py`): one row per driver per race. Every rolling window is shifted by one race so only information available before the start is used. Signals include driver form (last 5/10, recency-weighted), car pace from the team's recent qualifying, championship position after the previous round, history at the track, DNF rate, and, after qualifying, grid position, gap to pole and teammate comparison. Several are expressed **relative to the rest of the field**, because winning is relative.
3. **Model** (`f1pred/model.py`): a regularised gradient-boosting classifier and a logistic regression, blended in log-odds space. The blend weight is chosen on validation seasons (0.4 on boosting after qualifying; before qualifying the logistic regression alone validated best). Scores are then **normalised within each race** so the field sums to 100%, which turns a per-driver classifier into a per-race ranking model. Recent seasons are up-weighted (0.85 per season back).
4. **Explanations**: for each driver, each feature is reset to the field median and the change in win probability is measured. The app shows the three biggest movers.
5. **Evaluation** (`f1pred/evaluate.py`): walk-forward backtest, four baselines, top-1 / top-3 accuracy, log loss, Brier score, reliability curve, permutation importance.
6. **Serving** (`app/main.py`): FastAPI with a what-if endpoint (set your own grid), request metrics at `/metrics`, and a single-page HTML/JS front end. Past races always show the **out-of-sample** prediction, never the final model's in-sample one.

## Guarding against leakage

Sports models often look great because the future leaks into training. `tests/test_features.py` rebuilds the features using only data available before a race and checks they match the full build exactly. This test caught a real bug during development: championship standings were joined from the round *after* each race, which had inflated accuracy to an unrealistic level.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/refresh_data.py      # optional: latest results
python -m f1pred.train              # ~1 minute: backtest + final models
pytest -q                           # leakage + API tests
uvicorn app.main:app --port 7860    # open http://localhost:7860
```

## API

| Endpoint | What it returns |
|---|---|
| `GET /api/races` | Races available (2020+ and upcoming) |
| `GET /api/predict/{raceId}?mode=auto\|pre\|post` | Win probability per driver, top factors, actual result if known |
| `POST /api/predict/{raceId}/what-if` | Prediction for a grid order you supply: `{"grid_order": [driverId, ...]}` |
| `GET /api/model-card` | Backtest metrics, calibration, feature importance |
| `GET /health`, `GET /metrics` | Health check; request count, errors, p50/p95 latency |

## Deploy

The repo is a ready Hugging Face Space (Docker). Create a Space with the Docker SDK, then push this repo to it. The image retrains on build so models always match library versions. `.github/workflows/weekly-retrain.yml` refreshes data every Monday, retrains, runs the tests and redeploys.

## Tech

Python, pandas, NumPy, scikit-learn, FastAPI, HTML/JavaScript, Docker, GitHub Actions, Hugging Face Spaces.

## Limits

- No weather, tyre strategy or reliability data, which decide many races.
- Before qualifying the entry list is assumed to match the previous race.
- Probabilities come from history; a big regulation change (like 2026) makes the past less useful until a few races have run.

Data: [Ergast/Jolpica](https://github.com/jolpica/jolpica-f1) via [TracingInsights/RaceData](https://github.com/TracingInsights/RaceData), CC0. This is an independent project, not associated with Formula 1 or the FIA. F1 and related marks are trademarks of Formula One Licensing B.V.
