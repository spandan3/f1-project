# 🏎️ F1 Race Predictor

Predicts the finishing order of Formula 1 races from pre-race data (qualifying,
recent form and weather) with a LightGBM learning-to-rank model. It also includes
a natural-language assistant for querying eight seasons of race data.

![Race dashboard](docs/screenshots/dashboard.png)

**Live demo:** [predict-f1.vercel.app](https://predict-f1.vercel.app). The hosted
backend runs on a free tier and may be asleep or offline, in which case the
demo can't load predictions. Everything runs locally in a few minutes (see
[Run it locally](#run-it-locally)).

## Features

- **Race predictions:** predicted finishing order, podium and per-driver scores
  for any race from 2018 to 2025, compared with the actual result.
- **Upcoming races:** for races not in the dataset yet, the API fetches qualifying
  from FastF1, builds the same features and predicts before lights out.
- **Evaluation:** NDCG@3, NDCG@10, podium hit rate and Spearman ρ per race, plus
  a predicted-vs-actual breakdown.
- **F1 data assistant:** ask "Who finished 2nd in Monaco 2024?" or "How many
  podiums did Verstappen get in 2024?". Common questions are answered by
  deterministic rule-based SQL. Anything else falls back to an LLM (Groq or a
  local Ollama model) that writes read-only, validated SQL.

<table>
  <tr>
    <td><img src="docs/screenshots/grid-vs-predicted.png" alt="Grid vs predicted vs actual chart"></td>
    <td><img src="docs/screenshots/chat.png" alt="F1 data assistant"></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/analysis.png" alt="Predicted vs actual analysis"></td>
    <td><img src="docs/screenshots/upcoming.png" alt="Upcoming races"></td>
  </tr>
</table>

## How it works

```
FastF1 (sessions, laps, weather)
        │  backend/ml/fetch_data.py
        ▼
raw parquet ──► backend/ml/build_features.py ──► data/fe/features.parquet
                                                    │
                     backend/ml/trainer.py (LightGBM lambdarank, Optuna) 
                                                    ▼
                                         models/ranker_lgb.txt
                                                    │
FastAPI (backend/api.py) ◄──────────────────────────┘
        │  /predict  /races  /status  /prepare-race  /chat
        ▼
React + Vite frontend
```

**The model** ranks drivers within each race (LightGBM `lambdarank`, one query
group per race), so it optimises the order directly rather than predicting
finishing positions one at a time. It only uses information known before the
race:

| Group | Features |
|-------|----------|
| Grid | grid position, gap to pole in qualifying, grid vs qualifying difference (penalties) |
| Form | driver's and team's average finish over their previous 3 races |
| Weather | air/track temperature, wind speed and direction, wet flag |
| Tyres | starting compound |

Post-race columns (overtakes, pit losses, position change) are computed for
analysis but deliberately kept out of training.

## Results

Trained on 2018–2024 and evaluated on the 2025 season. 2025 is never trained on, but it was also used for early stopping and for the Optuna hyperparameter search, so treat these as validation scores rather than a pristine test set:

| Metric | Model | Baseline: grid order |
|--------|------:|------:|
| NDCG@3 | 0.836 | 0.840 |
| NDCG@10 | 0.874 | 0.885 |
| Podium hit rate (top 3) | **0.778** | 0.750 |
| Spearman ρ | **0.657** | 0.651 |

Starting position is the strongest single predictor in F1, so "finish where you
start" is a hard baseline to beat. The model is roughly level with it on overall
ranking and better at picking the podium, mainly by using recent driver and team form.

> **Data-quality fix:** an earlier version reported NDCG@3 ≈ 0.86. Three problems
> inflated that number. The rolling form features sorted races alphabetically
> within a season instead of by calendar order, so some races "saw" later
> results. A driver's first race was filled with their average over the whole
> dataset, future races included. Seven races were also duplicated in the raw
> data. All three are fixed, and the numbers above come from the corrected pipeline.

## Run it locally

Requirements: Python 3.10+, Node 20.19+ (or 22.12+), and [Git LFS](https://git-lfs.com) (for the
chatbot database).

```bash
git clone https://github.com/spandan3/f1-project.git
cd f1-project
git lfs pull

# Backend: http://127.0.0.1:8000 (API docs at /docs)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_api.py
```

```bash
# Frontend: http://localhost:5173 (in a second terminal)
cd frontend
npm install
npm run dev
```

The trained model, feature table, race calendars and chatbot database are all
in the repo, so historical predictions and the assistant work **offline**. Only
upcoming-race predictions need internet access, to fetch qualifying from FastF1.

Optional settings (an LLM key for open-ended chat questions, CORS origins) are
listed in [`.env.example`](.env.example).

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/status` | GET | Model/data status, seasons covered, upcoming season |
| `/races/{year}` | GET | Race calendar for a season |
| `/predict?year=&round=` | GET | Predicted order (and metrics if the race is finished) |
| `/prepare-race?year=&race=` | POST | Fetch qualifying and build features for an upcoming race |
| `/update?year=&race=` | POST | Add a finished race to the dataset and optionally retrain |
| `/chat?question=` | POST | Answer a question about the database |

## Updating for a new season

The app follows the calendar: the Upcoming page shows the current season until
its last race, then switches to the next one as soon as FastF1 publishes the
calendar. To fold a finished season into the training data:

```bash
python -m backend.ml.fetch_data --years 2018-2026   # download sessions (slow on first run, cached after)
python -m backend.ml.build_features                 # rebuild data/fe/features.parquet
python -m backend.ml.trainer                        # retrain (add --tune to rerun Optuna)
python -m backend.chatbot.db_loader                 # rebuild the chatbot database
```

After a single race, `python -m backend.ml.update --year 2026 --race "Abu Dhabi Grand Prix"`
does the fetch, rebuild and retrain in one step.

## Development

```bash
pip install -r requirements-dev.txt
pytest                         # ranking metrics, API and chatbot tests
ruff check backend tests
cd frontend && npm run build   # type-check + production build
```

CI runs the same checks on every push.

```
backend/
  api.py              FastAPI app
  ml/                 data fetching, feature engineering, training, prediction
  chatbot/            rule-based + LLM NL→SQL assistant (see its README)
data/
  fe/features.parquet model features (one row per driver per race)
  schedules/          bundled race calendars (offline fallback)
  f1_chatbot.db       SQLite database for the assistant (Git LFS)
models/               trained LightGBM ranker + metadata
frontend/             React + Vite app
tests/                pytest suite
```

## Tech stack

**ML & data:** LightGBM (lambdarank), Optuna, scikit-learn, pandas, FastF1 ·
**Backend:** FastAPI, SQLite, Groq / Ollama (optional) · **Frontend:** React,
TypeScript, Vite, Tailwind CSS, TanStack Query, Recharts

## Credits

Data from [FastF1](https://github.com/theOehrly/Fast-F1). This is an unofficial
fan project and is not associated with Formula 1 or the FIA.
