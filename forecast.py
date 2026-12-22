"""
Forecasting code for the Gull & Grind dashboard.

app.py imports the functions in here. Running this file on its own
(python forecast.py) rebuilds forecast_2026.csv with the default settings.

The method in one paragraph: for every store I fit one regression of
log(daily sales) on calendar and weather variables, using open days only.
The regression gives the pattern of a normal year (weekdays, months,
holidays, festivals, promotions, Brock calendar, temperature, rain). For 2026
I use the 2025 "level" of the store, add a small volume growth, and then
apply the 3% price increase once, from 2026-04-01.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# statsmodels warns that the design matrix is "rank-deficient" for a couple of
# stores. That is expected and harmless: Port Dalhousie is never open on an
# Icewine Festival day and Brock never opens on a holiday, so those dummy
# columns are all zeros and their coefficient is simply 0.
warnings.filterwarnings("ignore", message="The design matrix is rank-deficient")

SALES_FILE = "data/gull_grind_daily_sales.csv"
STORES_FILE = "data/gull_grind_stores.csv"
CALENDAR_FILE = "data/gull_grind_calendar_2026.csv"

PRICE_RISE = 0.03                          # +3% on all menu items ...
PRICE_RISE_DATE = pd.Timestamp("2026-04-01")  # ... starting on this day

# Niagara Falls opened in May 2024 and its first months were a ramp-up, so
# its model only learns from September 2024 onward. The other stores use
# everything.
TRAIN_START = {"S05": pd.Timestamp("2024-09-01")}

# Right-hand side of the regression. Every C(...) term becomes a set of
# 0/1 dummy variables (one dummy per day of week, per month, ...).
#   hol / ev_* / promo = 0/1 flags,  wet = 1 if it rained or snowed
#   temp2 is temperature squared so that a heat wave can matter more
#   (or less) than a warm day.  C(year) lets each year have its own level.
FORMULA_RHS = (
    "C(dow) + C(month) + hol + ev_regatta + ev_grape + ev_icewine + promo"
    " + C(brock_session) + temp + temp2 + precip_mm + wet + C(year)"
)


# ---------------------------------------------------------------- data

def add_features(df):
    """Add the 0/1 and date columns the regression needs (works on sales or calendar)."""
    df = df.copy()
    df["dow"] = df["date"].dt.day_of_week          # Monday = 0 ... Sunday = 6
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["day_of_year"] = df["date"].dt.dayofyear
    df["hol"] = df["holiday"].notna().astype(int)
    df["ev_regatta"] = (df["event"] == "Henley Regatta").astype(int)
    df["ev_grape"] = (df["event"] == "Grape & Wine Festival").astype(int)
    df["ev_icewine"] = (df["event"] == "Icewine Festival").astype(int)
    return df


def load_clean_sales():
    """Read the daily sales file and fix the temperature gaps.

    Closed days stay in the table (open = 0) so the dashboard can count them,
    but every average and every model uses open days only.
    Missing sales are left as NaN on purpose: a missing value is not a zero.
    """
    sales = pd.read_csv(SALES_FILE, parse_dates=["date"])

    # Weather is one regional series (same for every store on a given day),
    # so a missing temperature is filled from the days on either side of it.
    daily_temp = sales.groupby("date")["temp_high_c"].first().interpolate(limit_direction="both")
    sales["temp_high_c"] = sales["date"].map(daily_temp)

    sales["temp"] = sales["temp_high_c"]
    sales["temp2"] = sales["temp"] ** 2 / 10   # divided by 10 only to keep the coefficient readable
    sales["wet"] = (sales["precip_mm"] > 0).astype(int)   # rain or snow
    return add_features(sales)


def load_calendar():
    return pd.read_csv(CALENDAR_FILE, parse_dates=["date"])


# ------------------------------------------------------- typical weather

def typical_weather(sales):
    """Average weather for each day of the year across the history.

    Returns a table with one row per day of year (1..366) holding the typical
    high temperature, typical rainfall in mm and the share of days that were wet.
    """
    one_per_day = sales.groupby("date")[["temp", "precip_mm", "wet"]].mean().reset_index()
    one_per_day["day_of_year"] = one_per_day["date"].dt.dayofyear
    by_day = one_per_day.groupby("day_of_year")[["temp", "precip_mm", "wet"]].mean()
    by_day = by_day.reindex(range(1, 367)).interpolate(limit_direction="both")

    # With only four years, one odd day (a freak storm) would stick out, so I
    # smooth with a 15-day window. The first and last 7 days are copied to the
    # other end so that the window can wrap around New Year.
    padded = pd.concat([by_day.tail(7), by_day, by_day.head(7)])
    smooth = padded.rolling(15, center=True).mean().iloc[7:-7]
    smooth.index = by_day.index
    return smooth


# ------------------------------------------------------------ the models

def fit_store_model(sales, store_id, train_end=None):
    """Fit the regression for one store and return everything we need from it."""
    data = sales[(sales["store_id"] == store_id) & (sales["open"] == 1)]
    data = data.dropna(subset=["total_sales", "customers"])   # skip the few missing days
    if store_id in TRAIN_START:
        data = data[data["date"] >= TRAIN_START[store_id]]
    if train_end is not None:
        data = data[data["date"] <= pd.Timestamp(train_end)]

    # log() because seasons and weekdays change sales by a percentage,
    # not by a fixed number of dollars.
    model = smf.ols("np.log(total_sales) ~ " + FORMULA_RHS, data=data).fit()

    # Because the model predicts log(sales), exp(prediction) is slightly too low
    # on average. Multiplying by exp(variance / 2) is the standard fix.
    smear = np.exp(model.resid.var() / 2)

    return {
        "model": model,
        "smear": smear,
        "r_squared": model.rsquared,
        "days_used": int(model.nobs),
        "typical_error": np.exp(model.resid.std()) - 1,   # a typical day is off by about this much
        "last_year": int(data["year"].max()),
        "brock_levels": set(data["brock_session"].unique()),
        "growth": volume_growth(data),
    }


def volume_growth(data):
    """How fast the number of customers is growing, as a fraction per year.

    I use CUSTOMERS instead of sales on purpose. Sales growth contains past
    price increases; customer counts do not. That lets me add the 2026 price
    increase separately later without counting prices twice.
    """
    model = smf.ols("np.log(customers) ~ " + FORMULA_RHS, data=data).fit()
    years = sorted(data["year"].unique())
    if len(years) < 2:
        return 0.0
    # coefficient on each year dummy = that year's level compared with the first year
    levels = [0.0] + [model.params["C(year)[T.%d]" % y] for y in years[1:]]
    last_growth = levels[-1] - levels[-2]

    # Growth has been slowing at every store, so I assume half of last year's
    # pace. I also never forecast a decline: Downtown fell in late 2024 but
    # its recent months have steadied, so I treat that as a one-off.
    return max(0.0, last_growth / 2)


def fit_all_models(sales, train_end=None):
    models = {}
    for store_id in sorted(sales["store_id"].unique()):
        if train_end is not None and sales[sales["store_id"] == store_id]["date"].min() > pd.Timestamp(train_end) - pd.Timedelta(days=365):
            continue    # not enough history before the cut-off (Niagara Falls in the 2025 test)
        models[store_id] = fit_store_model(sales, store_id, train_end)
    return models


# ------------------------------------------------------------ forecasting

def forecast_days(models, days, weather, temp_shift=0.0, shift_months=(6, 7, 8),
                  rain_multiplier=1.0, price_rise=PRICE_RISE, price_date=PRICE_RISE_DATE):
    """Forecast total sales for every row of `days` (a calendar table).

    weather          typical weather table from typical_weather()
    temp_shift       degrees C added to the typical high, in shift_months only
    rain_multiplier  1.0 = typical rain, 1.5 = half again as many wet days
    price_rise       share added to sales from price_date onward (0 = ignore prices)
    Closed days get exactly zero.
    """
    days = add_features(days)
    days = days.join(weather, on="day_of_year")      # typical temp / rain for each date

    # What-if controls: warmer or cooler, and wetter or drier
    in_season = days["month"].isin(shift_months)
    days.loc[in_season, "temp"] = days.loc[in_season, "temp"] + temp_shift
    days["temp2"] = days["temp"] ** 2 / 10            # keep temp2 in step with temp
    days["wet"] = (days["wet"] * rain_multiplier).clip(upper=1)   # a share cannot top 100%
    days["precip_mm"] = days["precip_mm"] * rain_multiplier

    days["forecast_total_sales"] = 0.0
    for store_id, info in models.items():
        rows = days[(days["store_id"] == store_id) & (days["open"] == 1)].copy()
        if rows.empty:
            continue
        # the model learned the level of the latest year, so forecast "as if" it is that year
        rows["year"] = info["last_year"]
        # a Brock session the store never saw in training cannot be predicted; use the usual one
        unseen = ~rows["brock_session"].isin(info["brock_levels"])
        rows.loc[unseen, "brock_session"] = "classes"

        log_pred = info["model"].predict(rows)
        sales_pred = np.exp(log_pred) * info["smear"]

        # growth: one year of growth for 2026 forecasts (last_year + 1 = the forecast year)
        sales_pred = sales_pred * (1 + info["growth"])

        # Price increase, applied ONCE: the model's level already contains every
        # price rise up to the end of the training data, and the growth term is
        # measured in customers, so the only place the new 3% enters is here.
        sales_pred = sales_pred * np.where(rows["date"] >= price_date, 1 + price_rise, 1.0)

        days.loc[rows.index, "forecast_total_sales"] = sales_pred
    return days


def make_default_forecast(sales=None):
    """The forecast with typical weather and no what-if changes (this is the CSV)."""
    if sales is None:
        sales = load_clean_sales()
    models = fit_all_models(sales)
    weather = typical_weather(sales)
    return forecast_days(models, load_calendar(), weather), models


# ----------------------------------------------------------- the 2025 test

def weekly_error_table(actual_days, forecast_days_table):
    """Average weekly % error per store: |actual - forecast| / actual * 100."""
    both = actual_days[["date", "store_id", "total_sales"]].merge(
        forecast_days_table[["date", "store_id", "forecast_total_sales"]], on=["date", "store_id"])
    # Monday of each date's week (dayofweek is 0 for Monday)
    both["week"] = both["date"] - pd.to_timedelta(both["date"].dt.day_of_week, unit="D")
    weekly = both.groupby(["store_id", "week"])[["total_sales", "forecast_total_sales"]].sum().reset_index()
    weekly = weekly[weekly["total_sales"] > 0]    # only weeks with sales
    weekly["error"] = (weekly["total_sales"] - weekly["forecast_total_sales"]).abs() / weekly["total_sales"] * 100
    return weekly.groupby("store_id")["error"].mean()


def backtest_2025(sales):
    """Pretend it is 31 Dec 2024: forecast 2025 from 2022-2024 only, then compare.

    Uses the real 2025 opening days, holidays and promotions (the same things
    the 2026 calendar tells us) but typical weather, exactly like the real forecast.
    The 2025 price step is assumed to be 3% on 1 April as well.
    """
    train = sales[sales["date"] <= "2024-12-31"]
    models = fit_all_models(sales, train_end="2024-12-31")
    weather = typical_weather(train)
    year_2025 = sales[sales["year"] == 2025]
    calendar_2025 = year_2025[["date", "store_id", "store_name", "open", "holiday", "event", "brock_session", "promo"]]
    result = forecast_days(models, calendar_2025, weather, price_date=pd.Timestamp("2025-04-01"))
    result = result[result["store_id"].isin(models.keys())]
    actual = year_2025[year_2025["store_id"].isin(models.keys())]
    return weekly_error_table(actual, result)


if __name__ == "__main__":
    result, fitted = make_default_forecast()
    out = result[["date", "store_id", "forecast_total_sales"]].copy()
    out["forecast_total_sales"] = out["forecast_total_sales"].round(2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv("forecast_2026.csv", index=False, float_format="%.2f")
    print("Saved forecast_2026.csv with", len(out), "rows")
    for sid, info in fitted.items():
        print(sid, "R2 = %.3f" % info["r_squared"], "growth = %.1f%%" % (info["growth"] * 100))
