# Airheads — India Air Quality Project

Analysis and forecasting of India's air quality data (Kaggle: `shrutibhargava94/india-air-quality-data`), 1987–2015. One notebook, `Airheads_AirQualityProject.ipynb`.

## Data prep & cleaning
- Dropped duplicates; replaced impossible `0` pollution readings with NaN; audited missingness by year.
- Handled India's Nov 2009 standards change: so2/no2 usable 1987–2015, spm 1987–2009 only, rspm (PM10) 2003–2015 only, pm2_5 dropped (<3% coverage). SPM and RSPM never combined.
- Standardized station `type` into common categories.
- Fixed state names under today's borders: Uttaranchal → Uttarakhand; Hyderabad and 8 other cities reassigned to Telangana for all years.
- Added "era" labels so each analysis uses only the valid year range. All downstream work uses medians (heavy right skew) and excludes suspect readings.

## Exploratory analysis
**Temporal** — coverage and sampling frequency, annual long-term trends, Theil–Sen slopes and Kendall tau to quantify them, and seasonal patterns.

**Spatial** — state-level medians (low-coverage cities dropped), most/least polluted cities by RSPM, exceedance rates against the 24-hour limit, Indo-Gangetic vs other regions, industrial vs residential stations within the same city, a per-state pollutant "fingerprint" (particulates vs NO2 vs SO2), and a choropleth map. Caveats documented: uneven coverage, cities-not-states, 2010–2015 window.

## Forecasting models
Each member built a different model, all scored against the same simple baselines ("same month last year", "city's prior-year average").

| Model | Target | Setup |
|---|---|---|
| LSTM (Tanim) | next week's median RSPM per city | weekly city panel 2003–2015, 12-week windows of RSPM/NO2/SO2 + season, 154 cities (~80k city-weeks), per-city scaling, one model for all cities |
| Random Forest (Uday) | RSPM at a station on a date in 2015 | train 2003–2014; features: SO2, NO2, month/season, region, state, city, area type |
| Linear Regression (Karuna) | monthly city median, 3 pollutants | train 2003–2014, test 2015; log features: same month last year, city average over strictly earlier years, sin/cos seasonal terms, region; coefficients read as elasticities; error broken down by region and month |
| Decision Tree (Sarah) | monthly city median, 3 pollutants | train 2003–2013, depth tuned on 2014, forecast 2015; feature importances plus a readable 3-level PM10 tree |

No 2015 data is ever used to predict 2015 in any model.

## Running it
Run cells top to bottom — the cleaning section must run before any member's section. Needs `kagglehub`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, and a deep-learning framework for the LSTM.
