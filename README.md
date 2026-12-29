# FasalAlert AI
Run: `docker compose up --build`
Farmer app http://localhost:5173 | Admin http://localhost:8501 | API docs http://localhost:8000/docs

Without Docker: `pip install -r requirements.txt && python ml/pipeline.py`, then `uvicorn backend.main:app`,
`streamlit run dashboard/app.py`, and `cd frontend && npm install && npm run dev`. MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## What is real and what is demo
- Real: IMD district rainfall departure, national mandi price average (25-27 Dec 2026), Open-Meteo temperature and humidity (25 °C / 55% if unreachable).
- Demo (synthetic): arrivals, production, demand history, price history. Model scores therefore say nothing about real accuracy.
- Assumed: district populations and per-person consumption.

## Use real data
Add `data/history.csv`, monthly rows: district,crop,date,rain_dep,temp,humidity,arrivals,demand,production,price
(tonnes; Rs/quintal; district names as in ml/pipeline.py). Get at least 3-5 years from Agmarknet and the state agriculture department.

Power BI: connect to PostgreSQL (publish port 5432 in docker-compose) and load predictions, forecasts, history, alerts.
Not included: a .pbix file, SMS/WhatsApp alerts, login, district boundary polygons (map uses points).

## Official data
- Weather: NASA POWER, fetched automatically on first run into data/weather.csv (delete it to refresh).
- Production: download district crop statistics from https://data.desagri.gov.in/website/crops-apy-report-web and copy into data/production.csv using data/templates/production.csv (crop names: Onion, Tomato, Potato, Wheat, Rice; district names as in ml/pipeline.py).
- Arrivals and price: download from https://agmarknet.gov.in into data/arrivals.csv (monthly, 36+ months per district and crop; tonnes, Rs/quintal). With real arrivals, "demand" means normal supply (previous 12-month average).
- Production figures are displayed, not used as a model input. Any crop/district without an arrivals file stays demo.
