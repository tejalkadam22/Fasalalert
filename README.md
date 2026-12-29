# FasalAlert AI
Streamlit main file: `dashboard/app.py` (Python 3.11 or newer). Local: `pip install -r requirements.txt && streamlit run dashboard/app.py`
Retrain: `pip install xgboost lightgbm`, then `python ml/build.py` (needs data/geo).

Data: district-wise season-wise crop production statistics (data.gov.in), copied from github.com/KARTHIKA448/CROP_PRODUCTION_ANALYSIS; verify against the official file.
Boundaries: github.com/udit-001/india-maps-data (unofficial, 2011-era; simplified here).
Weather: NASA POWER, on demand.

Limits: data ends 2014 (2015 dropped as incomplete); Coconut excluded; annual model, so no 7/15/30-day shortage prediction;
no demand or arrivals data; some districts have no matching boundary; Telangana is partly covered under old boundaries;
no FastAPI, React, database or login in this version.
Retraining needs data/geo: copy geojson/states/*.geojson from github.com/udit-001/india-maps-data
