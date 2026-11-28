# Voyage Analytics: Travel ML System

An end-to-end ML project on travel data (users, flights, hotels): three models served through a REST API, a web frontend, Docker packaging, CI, and automated weekly retraining.

| Model | What it does | Endpoint |
|---|---|---|
| Flight price prediction | Predicts a ticket price from route, class and agency | `POST /predict-price` |
| User gender classification | Predicts gender from a user's travel profile | `POST /predict-gender` |
| Hotel recommendation | Recommends hotels for a user (collaborative filtering, popularity fallback) | `POST /recommend-hotel` |

## Architecture

```mermaid
flowchart LR
    U[User / Browser] --> F[Frontend<br/>HTML + JS on nginx :8080]
    F -->|JSON over HTTP| A[FastAPI :8000]
    A --> M[(models/*.pkl)]

    subgraph CI/CD
      G[GitHub push / PR] --> CI[CI: install + API import check]
      S[Weekly schedule<br/>or manual run] --> R[retrain.py]
      D[(flights.csv<br/>GitHub Release)] --> R
      R --> ML[MLflow tracking]
      R -->|only if better| M2[New model artifact]
    end
```

## Tech stack

Python, scikit-learn, pandas, MLflow, FastAPI, HTML/CSS/JavaScript, nginx, Docker and docker-compose, GitHub Actions.

## Project structure

```
api/main.py            FastAPI app (3 endpoints, CORS enabled)
models/                trained models (.pkl) loaded by the API
src/                   training scripts (price, gender, recommender)
notebooks/01_eda.ipynb data cleaning and EDA
scripts/retrain.py     retraining script (compares new vs current model)
frontend/              index.html, style.css, script.js, Dockerfile (nginx)
Dockerfile             API image (Python 3.13)
docker-compose.yml     runs API + frontend together
.github/workflows/     ci.yml (checks), retrain.yml (weekly retraining)
```

## Quick start (Docker)

Requires Docker Desktop.

```bash
docker compose up --build
```

- Frontend: http://localhost:8080
- API docs (Swagger): http://localhost:8000/docs

Stop with `Ctrl + C`, then `docker compose down`.

## Run without Docker

Use **Python 3.13** and do not change the pinned versions in `requirements.txt`: the `.pkl` models were trained with them and will not load under a different scikit-learn version.

```bash
py -3.13 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Run from the project root, because the API loads `models/` by relative path. Then open `frontend/index.html` in a browser.

## API

### `POST /predict-price`
```json
{ "from_city": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "economic", "agency": "FlyingDrops" }
```
Response: `{ "predicted_price": 1434.38 }`

`flightType`: `economic`, `premium`, `firstClass`. `agency`: `FlyingDrops`, `CloudFy`, `Rainbow`. Cities: Aracaju (SE), Brasilia (DF), Campo Grande (MS), Florianopolis (SC), Natal (RN), Recife (PE), Rio de Janeiro (RJ), Salvador (BH), Sao Paulo (SP).

### `POST /predict-gender`
```json
{ "age": 30, "company": "4You", "n_flights": 10, "avg_flight_price": 900,
  "avg_distance": 500, "n_hotels": 5, "avg_stay_days": 3, "avg_hotel_total": 800 }
```
Response: `predicted_gender`, `probabilities`, and a `note` about the model's accuracy.

### `POST /recommend-hotel`
```json
{ "user_code": 0, "n": 3 }
```
Response: `recommended_hotels` and `method`. Valid `user_code` is 0 to 1339. Users with hotel history get `collaborative_filtering`; the rest get `popularity_fallback`.

## Frontend

A static page with three tabs (Flight price, Gender prediction, Hotels). It calls the API at `http://localhost:8000` (set `API_URL` at the top of `frontend/script.js`). It validates that From and To differ, limits `user_code` to 0-1339, shows API errors, and displays the API's `note` for the gender model.

## CI/CD

- **CI** (`ci.yml`) runs on every push and pull request: installs `requirements.txt` on Python 3.13 and checks that the API imports and all models load.
- **Retraining** (`retrain.yml`) runs every Sunday (and can be started manually from the Actions tab). It downloads `flights.csv` from a GitHub Release (secret `DATA_URL`), runs `scripts/retrain.py`, logs both candidate models to MLflow, and compares the best one with the current model on the same test split. The model is only replaced if it is at least 0.1% better. Results are uploaded as the `retrain-output` artifact.

Run retraining locally (needs `data/flights.csv`, which is not in Git):

```bash
python scripts/retrain.py
```

## Notes and limitations

- **The dataset is synthetic.** For the flight data, price is fully determined by (from, to, flightType, agency), so the Random Forest reaches R² = 1.0. This will not happen on real data.
- **Gender model accuracy is about 34%**, close to random guessing for this data. The API returns a `note` and the UI shows it. Treat it as a demo.
- The price currency is not specified in the dataset (the cities are Brazilian, so it is probably BRL). The UI shows plain numbers.
- Retraining output is an artifact; it does not overwrite the model in the repo automatically.

## Team

- ML and API: Garv Saini
- Frontend, Docker, CI/CD, retraining: Palki Maheshwari
