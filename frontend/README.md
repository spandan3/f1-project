# F1 Race Predictor: Frontend

React + TypeScript single-page app for the F1 Race Prediction System. See the
[main README](../README.md) for the full project.

## Stack

React 18, TypeScript, Vite, Tailwind CSS, TanStack Query, React Router, Recharts.

## Setup

```bash
npm install
cp .env.example .env   # optional: points the app at a different API
npm run dev            # http://localhost:5173
```

The app talks to the FastAPI backend at `VITE_API_URL` (default
`http://localhost:8000`), so start the backend first (`python run_api.py` from
the repo root).

```bash
npm run build     # type-check and build to dist/
npm run preview   # serve the production build on http://localhost:4173
```

## Pages

| Route | What it does |
|-------|--------------|
| `/` | Pick a season and race and jump to its prediction. |
| `/dashboard` | Predicted podium, grid vs predicted vs actual chart, full grid table, ranking metrics and a predicted-vs-actual analysis tab. |
| `/upcoming` | Races left in the current season (rolls over to the next season after the finale). Fetches qualifying and builds features before predicting. |
| `/chat` | Natural-language questions about the 2018–2025 database. |

## Layout

```
src/
  pages/        Landing, Dashboard, Upcoming, Chat
  components/   Charts, PredictionTable, PodiumCard, ComparisonTable, RaceSelector, ...
  lib/api.ts    Typed API client
  lib/format.ts Date formatting and defaults
  types/        API response types
```
