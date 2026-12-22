# Gull & Grind Sales Dashboard

A Streamlit dashboard for exploring four years (2022-2025) of daily sales at the five Gull & Grind cafés, and for forecasting sales in 2026. It is written for an operations analyst who does not code: everything is done with menus, date pickers and sliders.

To run it:

```
pip install -r requirements.txt
streamlit run app.py
```

## What the app does

- Shows how each store is doing and how this year compares with last year.
- Shows when the business is busy or quiet (weekday, month, holiday, festival, Brock calendar).
- Shows how much weather matters, by store and by product.
- Shows efficiency: sales per customer, customers per staff hour, and whether promotions pay off.
- Forecasts 2026 sales for every store and day, with a weather "what if" control.

## How to use each page

The buttons across the top switch pages. The sidebar has three controls that apply to the history pages: **Stores**, **Date range** and **Measure** (total sales, customers, or coffee, ice-cream or food sales).

- **Overview**: four headline numbers (total sales, customers, sales per customer, customers per staff hour), each compared with the same dates a year earlier; a store-by-store bar chart; a map of the stores.
- **Trends**: the chosen measure as daily, weekly or monthly values, as totals or averages per open day, one line per store.
- **Patterns**: the average open day by day of week, month, holiday, festival or Brock session. An expander shows how many days sit behind each bar.
- **Weather**: sales against temperature for each store (slider to limit the temperatures shown); rainy versus dry days; which stores and products react most to rain and to heat (slider sets what counts as a hot day).
- **Efficiency**: sales per customer and customers per staff hour by month; promotion days compared with ordinary days on the same weekday.
- **2026 Forecast**: 2025 actual and 2026 forecast on one chart (weekly or monthly, each store or all together) with a table underneath, a weather what-if (season, temperature change, more or fewer rainy days), model-fit table, and a download button for the daily numbers.
- **About the data**: closed days, missing values and what was done about them.

## Forecast method and model fit

**Method.** One regression per store (the stores follow different weekly and seasonal patterns, so one shared model would be wrong). Each regression explains the log of daily sales on open days using day of week, month, holiday, three festivals, promotion, Brock session, temperature (and its square), rain and snow, and a separate level for each year.

For 2026 the forecast starts from each store's **2025 level** rather than an average of all years, because levels have shifted (Downtown dipped in late 2024, the other stores kept growing). Niagara Falls only learns from September 2024 because its first months were a start-up period. Growth is half of last year's growth in *customers* (never below zero). Days that are closed in the 2026 calendar are forecast as exactly $0. The default weather is, for each date, the 2022-2025 average temperature, rainfall and share of wet days, smoothed over a 15-day window.

**The 3% price increase on 2026-04-01** is applied once. The 2025 level already includes all earlier price rises, and growth is measured in customers, not dollars, so prices are not counted inside the growth. The only place the new 3% enters is a +3% multiplier on every forecast from 1 April 2026 on.

**How well it fits.** R-squared (share of the ups and downs in a store's daily sales that the model explains):

| Store | R-squared |
| --- | --- |
| Downtown St. Catharines | 0.80 |
| Port Dalhousie Waterfront | 0.94 |
| Niagara-on-the-Lake | 0.94 |
| Brock University Campus | 0.95 |
| Niagara Falls Clifton Hill | 0.96 |

As a test, I pretended it was 31 December 2024, forecast 2025 with typical weather using only 2022-2024, and compared with what happened. The average weekly error was about **9.1%** (Downtown 9.3%, Port Dalhousie 11.2%, Niagara-on-the-Lake 8.2%, Brock 7.8%; Niagara Falls had too little history to test). Port Dalhousie is the hardest because it is the most weather-driven store, and typical weather cannot predict a rainy week.

`forecast_2026.csv` (1,825 rows) is made with the default typical-weather settings by running `python forecast.py`.

## Closed days and missing values

- **1,111 of 6,438 store-days are closed** (Port Dalhousie's winters, Brock's weekends, holidays, and a two-week Downtown closure in February 2023). They are recorded as zeros but are not slow days, so they are left out of every average. The 2026 calendar decides which days get a forecast of zero.
- **8 open days have no customers or sales** (staff hours are still recorded). They are left blank, not zero, and excluded from averages, totals and the model.
- **Temperature is missing on 7 dates** (all stores). Weather is one regional series, so I filled each gap from the days on either side.
- Blank holiday and festival cells just mean "none", not missing.

## Files

- `app.py`: the dashboard.
- `forecast.py`: the forecasting functions (also writes `forecast_2026.csv`).
- `explore.py`: early data checks I used before building the app.
- `data/`: the three CSV files.

## AI-use statement

I used Claude Code as a tutor through completing this assignment to ensure that I am maximizing what I am learning through completing this assignment.
