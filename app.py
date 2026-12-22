import pandas as pd
import plotly.express as px
import streamlit as st

from forecast import (load_clean_sales, load_calendar, fit_all_models, typical_weather,
                      forecast_days, backtest_2025, PRICE_RISE, PRICE_RISE_DATE)

st.set_page_config(page_title="Gull & Grind Sales Dashboard", layout="wide")

# ------------------------------------------------------------------ labels
# Menu label -> column name in the data. Jordan only ever sees the labels.
MEASURES = {
    "Total sales ($)": "total_sales",
    "Customers": "customers",
    "Coffee sales ($)": "coffee_sales",
    "Ice-cream sales ($)": "ice_cream_sales",
    "Food sales ($)": "food_sales",
}
UNITS = {
    "total_sales": "dollars (CAD)",
    "customers": "customers (transactions)",
    "coffee_sales": "dollars (CAD)",
    "ice_cream_sales": "dollars (CAD)",
    "food_sales": "dollars (CAD)",
}
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BROCK_NAMES = {"classes": "Classes", "reading_week": "Reading week", "exams": "Exams",
               "summer_session": "Summer session", "break": "Break"}

# One fixed colour per store so a store keeps its colour on every chart
STORE_COLOURS = {
    "Downtown St. Catharines": "#0072B2",
    "Port Dalhousie Waterfront": "#E69F00",
    "Niagara-on-the-Lake": "#009E73",
    "Brock University Campus": "#CC79A7",
    "Niagara Falls Clifton Hill": "#D55E00",
}


# -------------------------------------------------------------- loading data
@st.cache_data
def load_data():
    """Read and clean everything once; Streamlit remembers the result between clicks."""
    sales = load_clean_sales()
    stores = pd.read_csv("data/gull_grind_stores.csv")
    calendar = load_calendar()
    return sales, stores, calendar


@st.cache_resource
def get_models(_sales):
    """Fit one regression per store (the leading underscore tells Streamlit not to hash the data)."""
    return fit_all_models(_sales), typical_weather(_sales)


@st.cache_data
def get_backtest(_sales):
    return backtest_2025(_sales)


# ------------------------------------------------------------ small helpers
def year_ago_change(current, before):
    """Return a '+3.2% vs last year' label, or None when there is nothing to compare."""
    if pd.isna(before) or before == 0:
        return None
    return f"{(current / before - 1) * 100:+.1f}% vs same dates last year"


def summarize(df):
    """The four headline numbers for a set of open days."""
    # A missing value is not a zero, so rows with no customers/sales are left out here
    complete = df.dropna(subset=["customers", "total_sales"])
    customers = complete["customers"].sum()
    hours = complete["staff_hours"].sum()
    return {
        "sales": complete["total_sales"].sum(),
        "customers": customers,
        # sum / sum (not the average of daily ratios) so busy days count for more
        "per_customer": complete["total_sales"].sum() / customers if customers else float("nan"),
        "per_hour": customers / hours if hours else float("nan"),
    }


def style(fig, x_title, y_title, height=450):
    """Same look for every chart: axis titles with units and a legend that does not crowd."""
    fig.update_layout(xaxis_title=x_title, yaxis_title=y_title, height=height,
                      legend_title_text="", margin=dict(t=60, b=40))
    return fig


def facet_axis_titles(fig, x_title, y_title):
    """One x title and one y title for a whole grid of small charts.

    Plotly would otherwise print a title under every small chart and they
    run into each other, so I blank those and add a single pair around the grid.
    """
    fig.update_xaxes(title_text="")
    fig.update_yaxes(title_text="")
    fig.add_annotation(text=x_title, xref="paper", yref="paper", x=0.5, y=-0.09,
                       showarrow=False, font=dict(size=13))
    fig.add_annotation(text=y_title, xref="paper", yref="paper", x=-0.07, y=0.5,
                       showarrow=False, textangle=-90, font=dict(size=13))
    fig.update_layout(margin=dict(t=70, b=90, l=90))
    return fig


def money(x):
    return f"${x:,.0f}"


def show_value(x):
    """Dollar sign for money measures, plain number for customers."""
    return money(x) if "($)" in measure_label else f"{x:,.0f}"


def add_vs_normal(df, columns):
    """Add '<column> vs normal' = % above/below a normal day for that store.

    'Normal' means the average open day of the same store, the same month and
    the same weekday. Comparing with this (instead of with the overall average)
    stops summer from making every warm day look good just because it is summer.
    """
    df = df.copy()
    for col in columns:
        normal = df.groupby(["store_id", "month", "dow"])[col].transform("mean")
        df[col + " vs normal"] = (df[col] / normal - 1) * 100
    return df


# ------------------------------------------------------------------ the data
sales, stores, calendar = load_data()
sales["Store"] = sales["store_name"]          # the name shown on charts and legends

# Open days only: a closed day is not a slow day. (Rows that are open but have
# missing sales stay in; the averages below skip missing values on their own.)
open_all = sales[sales["open"] == 1].copy()
first_day_of_store = sales.groupby("store_id")["date"].min()

# --------------------------------------------------------------- sidebar
# Title and the page menu go across the top of the page. A button bar (instead of
# st.tabs) means only the page you clicked is calculated, which keeps it quick.
st.title("Gull & Grind Sales Dashboard")
PAGES = ["Overview", "Trends", "Patterns", "Weather", "Efficiency", "2026 Forecast", "About the data"]
page = st.segmented_control("Page", PAGES, default="Overview", label_visibility="collapsed")
if page is None:          # clicking the highlighted button again un-selects it; go back to Overview
    page = "Overview"
st.divider()

st.sidebar.title("Gull & Grind")
st.sidebar.header("Choose what to show")

store_names = sorted(sales["store_name"].unique())
chosen_stores = st.sidebar.multiselect("Stores", store_names, default=store_names)

first_day, last_day = sales["date"].min().date(), sales["date"].max().date()
# Start on the latest full year so "vs last year" compares like with like
date_range = st.sidebar.date_input(
    "Date range", value=(last_day.replace(month=1, day=1), last_day),
    min_value=first_day, max_value=last_day)
measure_label = st.sidebar.selectbox("Measure", list(MEASURES))
measure = MEASURES[measure_label]
unit = UNITS[measure]
st.sidebar.caption("The 2026 Forecast and About the data pages use their own settings "
                   "(the forecast does use your store choice).")

# date_input returns one date while the user is still picking the second one
if len(date_range) != 2 or not chosen_stores:
    st.info("Pick at least one store and both a start and an end date in the sidebar.")
    st.stop()
start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])

# Rows for the stores and dates Jordan picked
in_stores = open_all[open_all["store_name"].isin(chosen_stores)]
current = in_stores[in_stores["date"].between(start, end)]
last_year = in_stores[in_stores["date"].between(start - pd.DateOffset(years=1), end - pd.DateOffset(years=1))]

# Niagara Falls only opened in May 2024. Without this step, a store with no
# data a year ago would make the combined "vs last year" number look huge.
# So for the comparison I only keep days that have a same-date day a year earlier.
one_year_before = current["date"] - pd.DateOffset(years=1)
has_last_year = one_year_before >= current["store_id"].map(first_day_of_store)
comparable_now = current[has_last_year]

st.caption("Showing %s from %s to %s. Averages use open days only."
           % (", ".join(chosen_stores) if len(chosen_stores) < 5 else "all five stores",
              start.strftime("%b %d, %Y"), end.strftime("%b %d, %Y")))

if current.empty:
    st.warning("There are no open days for these stores in this date range. Try widening the dates.")
    st.stop()


# =============================================================== OVERVIEW
if page == "Overview":
    st.header("How are we doing?")
    now, before = summarize(comparable_now), summarize(last_year)
    # headline numbers use every open day; the arrows compare like with like
    all_now = summarize(current)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sales", money(all_now["sales"]), year_ago_change(now["sales"], before["sales"]))
    c2.metric("Customers", f"{all_now['customers']:,.0f}", year_ago_change(now["customers"], before["customers"]))
    c3.metric("Sales per customer", f"${all_now['per_customer']:,.2f}",
              year_ago_change(now["per_customer"], before["per_customer"]))
    c4.metric("Customers per staff hour", f"{all_now['per_hour']:,.2f}",
              year_ago_change(now["per_hour"], before["per_hour"]))
    st.caption("Each number covers open days only. The change compares with the same dates one year earlier, "
               "using only days when the store was already open a year ago (Niagara Falls opened in May 2024).")

    # ---- store by store, this period against a year earlier
    st.subheader("Store by store: this period against a year earlier")
    this_by_store = comparable_now.groupby("store_name")[measure].sum(min_count=1)
    before_by_store = last_year.groupby("store_name")[measure].sum(min_count=1)
    table = pd.DataFrame({"This period": this_by_store, "Same dates a year earlier": before_by_store})
    table = table.reindex(chosen_stores)       # keep the stores in the order they were picked
    table["Change (%)"] = (table["This period"] / table["Same dates a year earlier"] - 1) * 100

    long = table.reset_index().rename(columns={"index": "Store", "store_name": "Store"}).melt(
        id_vars="Store", value_vars=["This period", "Same dates a year earlier"],
        var_name="Period", value_name="Total")
    fig = px.bar(long, x="Store", y="Total", color="Period", barmode="group",
                 title="%s: this period vs the same dates a year earlier" % measure_label,
                 color_discrete_map={"This period": "#1f4e79", "Same dates a year earlier": "#b0b7c3"})
    st.plotly_chart(style(fig, "Store", "Total, " + unit), width="stretch")
    st.caption("Read it like this: the dark bar is the period you chose, the grey bar is the same dates a year "
               "earlier, so a taller dark bar means the store is ahead of last year.")

    # turn the numbers into text so a store with no earlier data can say so in plain words
    shown = pd.DataFrame(index=table.index)
    shown["This period"] = table["This period"].map(lambda x: "no data" if pd.isna(x) else show_value(x))
    shown["Same dates a year earlier"] = table["Same dates a year earlier"].map(lambda x: "no earlier data" if pd.isna(x) else show_value(x))
    shown["Change (%)"] = table["Change (%)"].map(lambda x: "-" if pd.isna(x) else "%+.1f" % x)
    shown.index.name = "Store"
    st.dataframe(shown, width="stretch")
    # ---- map
    st.subheader("Where our stores are")
    st.map(stores[stores["store_name"].isin(chosen_stores)], latitude="latitude", longitude="longitude")
    st.caption("Each dot is one of the selected stores.")
    info = stores[stores["store_name"].isin(chosen_stores)][["store_name", "area", "store_type", "seats", "opened"]]
    info.columns = ["Store", "Area", "Type", "Seats", "Opened"]
    st.dataframe(info, hide_index=True, width="stretch")


# =============================================================== TRENDS
elif page == "Trends":
    st.header("Sales and customers over time")
    left, right = st.columns(2)
    period = left.radio("Group days into", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    how = right.radio("Show", ["Total for the period", "Average per open day"], horizontal=True)

    data = current.copy()
    # Weekly: move each date back to the Monday of its week (dayofweek is 0 for Monday).
    # Monthly: to_period("M") gives the month, to_timestamp() turns it back into its first day.
    if period == "Weekly":
        data["period"] = data["date"] - pd.to_timedelta(data["date"].dt.day_of_week, unit="D")
    elif period == "Monthly":
        data["period"] = data["date"].dt.to_period("M").dt.to_timestamp()
    else:
        data["period"] = data["date"]

    grouped = data.groupby(["store_name", "period"])[measure]
    if how == "Total for the period":
        series = grouped.sum(min_count=1)       # min_count=1 so an all-missing period stays blank, not 0
    else:
        series = grouped.mean()
    series = series.reset_index().rename(columns={"store_name": "Store", "period": "Date"})

    fig = px.line(series, x="Date", y=measure, color="Store", color_discrete_map=STORE_COLOURS,
                  title="%s, %s (%s)" % (measure_label, period.lower(), how.lower()))
    y_name = ("Total " if how.startswith("Total") else "Average per open day, ") + unit
    st.plotly_chart(style(fig, "Date (%s periods start on the date shown)" % period.lower(), y_name), width="stretch")
    st.caption("Each line is one store; a line that climbs from one year to the next is growing, "
               "and gaps are stretches when the store was closed. The first and last points can be partial periods.")


# =============================================================== PATTERNS
elif page == "Patterns":
    st.header("When are we busy and when are we quiet?")
    compare_by = st.selectbox("Compare the average open day by",
                              ["Day of the week", "Month", "Holiday", "Festival", "Brock University calendar"])

    data = current.copy()
    if compare_by == "Day of the week":
        data["group"] = data["dow"].map(lambda d: DAY_NAMES[d])
        order = DAY_NAMES
    elif compare_by == "Month":
        data["group"] = data["month"].map(lambda m: MONTH_NAMES[m - 1])
        order = MONTH_NAMES
    elif compare_by == "Holiday":
        # blank holiday means an ordinary day, which is the baseline to compare with
        data["group"] = data["holiday"].fillna("Ordinary day")
        order = ["Ordinary day"] + sorted(data["holiday"].dropna().unique())
    elif compare_by == "Festival":
        data["group"] = data["event"].fillna("No festival")
        order = ["No festival"] + sorted(data["event"].dropna().unique())
    else:
        data["group"] = data["brock_session"].map(BROCK_NAMES)
        order = list(BROCK_NAMES.values())

    averages = data.groupby(["store_name", "group"])[measure].mean().reset_index()
    averages.columns = ["Store", compare_by, "Average"]
    fig = px.bar(averages, x=compare_by, y="Average", color="Store", barmode="group",
                 color_discrete_map=STORE_COLOURS, category_orders={compare_by: order},
                 title="Average open day: %s by %s" % (measure_label.lower(), compare_by.lower()))
    st.plotly_chart(style(fig, compare_by, "Average per open day, " + unit), width="stretch")
    st.caption("Each bar is the average of one store's open days in that group, so a taller bar means "
               "a busier kind of day; a missing bar means that store was never open on such days.")

    # how many days sit behind each bar (a bar built from 2 days is not very reliable)
    counts = data.groupby(["group", "store_name"]).size().unstack("store_name").reindex(order).fillna(0).astype(int)
    with st.expander("How many open days are behind each bar?"):
        st.dataframe(counts, width="stretch")
        st.caption("Bars built from only a few days (some holidays and festivals) can jump around.")


# =============================================================== WEATHER
elif page == "Weather":
    st.header("How much does the weather matter?")

    # ---- 1. temperature scatter, store by store
    st.subheader("Temperature")
    lowest, highest = int(open_all["temp"].min()), int(open_all["temp"].max()) + 1
    temp_low, temp_high = st.slider("Show days with a high temperature between (°C)",
                                    lowest, highest, (lowest, highest))
    dots = current[current["temp"].between(temp_low, temp_high)].dropna(subset=[measure])
    if dots.empty:
        st.warning("No open days in that temperature range.")
    else:
        fig = px.scatter(dots, x="temp", y=measure, color="Store", color_discrete_map=STORE_COLOURS,
                         facet_col="Store", facet_col_wrap=3, opacity=0.5, trendline="lowess",
                         facet_row_spacing=0.18, facet_col_spacing=0.06,
                         labels={"temp": "High temperature (°C)", measure: measure_label},
                         title="%s against the day's high temperature" % measure_label)
        fig.update_yaxes(matches=None, showticklabels=True)   # each store gets its own scale
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))   # "Store=Downtown" -> "Downtown"
        rows_needed = 1 + (dots["Store"].nunique() - 1) // 3
        fig.update_layout(height=300 * rows_needed + 150, showlegend=False)
        fig.update_xaxes(matches="x")   # all small charts share the same temperature scale
        facet_axis_titles(fig, "High temperature (°C)", measure_label + " per open day, " + unit)
        st.plotly_chart(fig, width="stretch")
        st.caption("Each dot is one open day and the solid line is the typical level at that temperature, "
                   "so a line that slopes up means the store sells more when it is warm.")

    # ---- 2. rainy against dry
    st.subheader("Rainy days against dry days")
    weather_days = add_vs_normal(open_all, ["customers", "total_sales", "coffee_sales", "ice_cream_sales", "food_sales"])
    weather_days = weather_days[weather_days["store_name"].isin(chosen_stores)
                                & weather_days["date"].between(start, end)]
    weather_days["Day type"] = weather_days["wet"].map({0: "Dry day", 1: "Rain or snow day"})
    rain = weather_days.groupby(["store_name", "Day type"])[measure + " vs normal"].mean().reset_index()
    rain.columns = ["Store", "Day type", "Difference"]
    fig = px.bar(rain, x="Store", y="Difference", color="Day type", barmode="group",
                 color_discrete_map={"Dry day": "#e6b800", "Rain or snow day": "#3b6fb6"},
                 title="%s on dry and on rainy days, compared with a normal day" % measure_label)
    st.plotly_chart(style(fig, "Store", "% above or below a normal day"), width="stretch")
    st.caption("A normal day is that store's average for the same month and weekday, so a bar below zero "
               "means the store sells less than usual on that kind of weather.")

    # ---- 3. which stores and products
    st.subheader("Which stores and products are most sensitive?")
    hot_limit = st.slider("A hot day is a high of at least (°C)", 20, 32, 25)
    products = {"customers": "Customers", "coffee_sales": "Coffee", "ice_cream_sales": "Ice cream", "food_sales": "Food"}
    weather_days["Hot day"] = (weather_days["temp"] >= hot_limit).astype(int)
    rows = []
    for col, name in products.items():
        col = col + " vs normal"
        for store, one_store in weather_days.groupby("store_name"):
            # effect = average on weather days minus average on the other days, in percentage points
            wet_effect = one_store[one_store["wet"] == 1][col].mean() - one_store[one_store["wet"] == 0][col].mean()
            hot_effect = one_store[one_store["Hot day"] == 1][col].mean() - one_store[one_store["Hot day"] == 0][col].mean()
            rows.append({"Store": store, "Product": name, "Weather": "Rain or snow day (vs dry day)", "Effect": wet_effect})
            rows.append({"Store": store, "Product": name, "Weather": "Hot day, %d°C or more (vs cooler day)" % hot_limit,
                         "Effect": hot_effect})
    effects = pd.DataFrame(rows)
    fig = px.bar(effects, x="Store", y="Effect", color="Product", barmode="group", facet_row="Weather", facet_row_spacing=0.2,
                 title="How much each store and product reacts to rain and to heat")
    fig.update_yaxes(matches=None)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(height=650, legend_title_text="")
    facet_axis_titles(fig, "Store", "Difference in percentage points")
    st.plotly_chart(fig, width="stretch")
    st.caption("Each bar is how much higher or lower that product runs on rainy (top) or hot (bottom) days than on "
               "other days of the same month and weekday, in percentage points; ice cream usually reacts most.")


# =============================================================== EFFICIENCY
elif page == "Efficiency":
    st.header("Are we running efficiently?")
    # ---- monthly sales per customer and customers per staff hour
    data = current.dropna(subset=["customers", "total_sales"]).copy()
    data["Month"] = data["date"].dt.to_period("M").dt.to_timestamp()
    monthly = data.groupby(["store_name", "Month"])[["total_sales", "customers", "staff_hours"]].sum().reset_index()
    monthly["Sales per customer"] = monthly["total_sales"] / monthly["customers"]
    monthly["Customers per staff hour"] = monthly["customers"] / monthly["staff_hours"]
    monthly = monthly.rename(columns={"store_name": "Store"})

    fig = px.line(monthly, x="Month", y="Sales per customer", color="Store", color_discrete_map=STORE_COLOURS,
                  title="Sales per customer, by month")
    st.plotly_chart(style(fig, "Month", "Sales per customer ($ per transaction)"), width="stretch")
    st.caption("This is the average amount each customer spends, so a rising line means higher prices or "
               "bigger orders (it also goes up every summer when ice cream sells).")

    fig = px.line(monthly, x="Month", y="Customers per staff hour", color="Store", color_discrete_map=STORE_COLOURS,
                  title="Customers served per staff hour, by month")
    st.plotly_chart(style(fig, "Month", "Customers per paid staff hour"), width="stretch")
    st.caption("A higher line means each paid hour serves more customers; a dip means the store is "
               "staffed for more business than it is getting.")

    # ---- promotion days against ordinary days on the same weekday
    st.subheader("Do promotion days pay off?")
    promo_data = data.copy()
    promo_data["Sales per customer"] = promo_data["total_sales"] / promo_data["customers"]
    metrics = ["customers", "total_sales", "Sales per customer"]
    means = promo_data.groupby(["store_name", "dow", "promo"])[metrics].mean().reset_index()

    # Put promo days and ordinary days side by side for the same store AND weekday.
    # (Comparing a Saturday promo with a Tuesday ordinary day would be unfair.)
    promo_means = means[means["promo"] == 1]
    ordinary_means = means[means["promo"] == 0]
    both = promo_means.merge(ordinary_means, on=["store_name", "dow"], suffixes=(" promo", " ordinary"))
    names = {"customers": "Customers per day", "total_sales": "Sales per day", "Sales per customer": "Sales per customer"}
    for m in metrics:
        both[names[m]] = (both[m + " promo"] / both[m + " ordinary"] - 1) * 100
    lift = both.groupby("store_name")[list(names.values())].mean().reset_index().rename(columns={"store_name": "Store"})

    if lift.empty:
        st.info("There are no promotion days in this date range for the selected stores.")
    else:
        long = lift.melt(id_vars="Store", var_name="What we measure", value_name="Difference")
        fig = px.bar(long, x="Store", y="Difference", color="What we measure", barmode="group",
                     title="Promotion day vs ordinary day on the same weekday",
                     color_discrete_sequence=["#1f4e79", "#2a9d8f", "#e76f51"])
        st.plotly_chart(style(fig, "Store", "% difference on promotion days"), width="stretch")
        st.caption("Promotions take 10% off coffee, so they pay off when the bars for customers and sales per "
                   "day are above zero, even though sales per customer dips.")
        overall = lift[list(names.values())].mean()
        st.info("Across the selected stores, promotion days had %+.1f%% customers and %+.1f%% sales per day "
                "compared with ordinary days on the same weekday." % (overall["Customers per day"], overall["Sales per day"]))
        promo_counts = promo_data.groupby("store_name")["promo"].agg(["sum", "count"])
        promo_counts.columns = ["Promotion days", "All open days"]
        promo_counts.index.name = "Store"
        with st.expander("How many promotion days is this based on?"):
            st.dataframe(promo_counts, width="stretch")
            st.caption("With only a few promotion days in a short date range, widen the dates for a steadier answer.")


# =============================================================== FORECAST
elif page == "2026 Forecast":
    st.header("What should we expect in 2026?")
    models, weather = get_models(sales)
    backtest = get_backtest(sales)

    # ---- what-if controls
    st.subheader("Weather what-if")
    st.write("By default the forecast uses typical weather: for each date, the average of 2022-2025. "
             "Change it below to see a hot, cool or rainy season.")
    SEASONS = {"Summer (Jun-Aug)": (6, 7, 8), "Spring (Mar-May)": (3, 4, 5), "Autumn (Sep-Nov)": (9, 10, 11),
               "Winter (Dec-Feb)": (12, 1, 2), "Whole year": tuple(range(1, 13))}
    c1, c2, c3 = st.columns(3)
    season_name = c1.selectbox("Season to change", list(SEASONS))
    temp_shift = c2.slider("Temperature compared with typical (°C)", -5.0, 5.0, 0.0, 0.5)
    rain_percent = c3.slider("Rain and snow days compared with typical (%)", 50, 200, 100, 10)

    # two forecasts: the default one (also what is saved in the CSV) and the what-if one
    typical = forecast_days(models, calendar, weather)
    scenario = forecast_days(models, calendar, weather, temp_shift=temp_shift, shift_months=SEASONS[season_name],
                             rain_multiplier=rain_percent / 100)
    typical = typical[typical["store_name"].isin(chosen_stores)]
    scenario = scenario[scenario["store_name"].isin(chosen_stores)]

    actual_2025 = open_all[(open_all["year"] == 2025) & open_all["store_name"].isin(chosen_stores)]
    total_2025 = actual_2025["total_sales"].sum()
    total_typical = typical["forecast_total_sales"].sum()
    total_scenario = scenario["forecast_total_sales"].sum()

    m1, m2, m3 = st.columns(3)
    m1.metric("2025 actual sales", money(total_2025))
    m2.metric("2026 forecast (your what-if settings)", money(total_scenario),
              "%+.1f%% vs 2025 actual" % ((total_scenario / total_2025 - 1) * 100))
    m3.metric("What-if effect vs typical weather", money(total_scenario - total_typical),
              "%+.1f%%" % ((total_scenario / total_typical - 1) * 100))
    st.caption("Totals cover the stores selected in the sidebar. Niagara Falls had a full year of sales only in 2025, "
               "and 2025 totals leave out the few days with missing sales.")

    # ---- chart + table
    st.subheader("2025 actual and 2026 forecast")
    c1, c2 = st.columns(2)
    view = c1.radio("Show", ["Weekly", "Monthly"], horizontal=True)
    split = c2.radio("Stores", ["Each store separately", "Selected stores added together"], horizontal=True)

    forecast_rows = scenario[["date", "store_name", "forecast_total_sales"]].rename(columns={"forecast_total_sales": "sales"})
    actual_rows = actual_2025[["date", "store_name", "total_sales"]].rename(columns={"total_sales": "sales"})

    if view == "Weekly":
        # Group each date under the Monday of its week. 2025 is pushed forward by 364 days
        # (exactly 52 weeks) so that a 2025 week lines up under the same week of 2026.
        forecast_rows["period"] = forecast_rows["date"] - pd.to_timedelta(forecast_rows["date"].dt.day_of_week, unit="D")
        actual_rows["period"] = (actual_rows["date"] - pd.to_timedelta(actual_rows["date"].dt.day_of_week, unit="D")
                                 + pd.Timedelta(days=364))
        x_title = "Week starting (Monday), 2026 dates; 2025 is lined up week by week"
    else:
        forecast_rows["period"] = forecast_rows["date"].dt.to_period("M").dt.to_timestamp()
        # 2025 months are moved forward one year so both share the same x axis
        actual_rows["period"] = actual_rows["date"].dt.to_period("M").dt.to_timestamp() + pd.DateOffset(years=1)
        x_title = "Month (2025 shown beside the same month of 2026)"

    if split == "Selected stores added together":
        forecast_rows["store_name"] = "All selected stores"
        actual_rows["store_name"] = "All selected stores"

    forecast_sum = forecast_rows.groupby(["store_name", "period"])["sales"].sum().rename("2026 forecast")
    actual_sum = actual_rows.groupby(["store_name", "period"])["sales"].sum(min_count=1).rename("2025 actual")
    compare = pd.concat([actual_sum, forecast_sum], axis=1).reset_index().fillna(0)
    compare = compare.rename(columns={"store_name": "Store", "period": "Period"})

    long = compare.melt(id_vars=["Store", "Period"], value_vars=["2025 actual", "2026 forecast"],
                        var_name="Year", value_name="Sales")
    fig = px.line(long, x="Period", y="Sales", color="Year", line_dash="Year",
                  facet_col="Store" if split.startswith("Each") else None, facet_col_wrap=2,
                  facet_row_spacing=0.12,
                  color_discrete_map={"2025 actual": "#6c757d", "2026 forecast": "#d55e00"},
                  title="%s sales: 2025 actual vs 2026 forecast" % view)
    if split.startswith("Each"):
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        n_rows = (len(chosen_stores) + 1) // 2
        fig.update_layout(height=320 * n_rows + 150, legend_title_text="")
        facet_axis_titles(fig, x_title, "Total sales, dollars (CAD)")
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(style(fig, x_title, "Total sales, dollars (CAD)"), width="stretch")
    st.caption("The grey line is what each store actually sold in 2025 and the orange line is what we expect in 2026; "
               "where orange sits above grey we expect growth, and a line at zero means the store is closed.")

    compare["Change (%)"] = ((compare["2026 forecast"] / compare["2025 actual"] - 1) * 100).where(compare["2025 actual"] > 0)
    shown = compare.copy()
    if view == "Weekly":
        shown["Period"] = shown["Period"].dt.strftime("Week of %b %d, 2026")
    else:
        shown["Period"] = shown["Period"].dt.strftime("%B 2026")
    shown[["2025 actual", "2026 forecast"]] = shown[["2025 actual", "2026 forecast"]].round(0)
    shown["Change (%)"] = shown["Change (%)"].round(1)
    st.dataframe(shown, hide_index=True, width="stretch")

    daily = scenario[["date", "store_id", "store_name", "forecast_total_sales"]].copy()
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    daily["forecast_total_sales"] = daily["forecast_total_sales"].round(2)
    st.download_button("Download the daily forecast (CSV, includes your what-if settings)",
                       daily.to_csv(index=False), file_name="forecast_2026_whatif.csv", mime="text/csv")

    # ---- how good is the model
    st.subheader("How well does the model fit?")
    fit_rows = []
    for store_id, info in models.items():
        name = sales.loc[sales["store_id"] == store_id, "store_name"].iloc[0]
        fit_rows.append({
            "Store": name,
            "R-squared": round(info["r_squared"], 2),
            "Typical daily miss (+/- %)": round(info["typical_error"] * 100, 0),
            "Open days used": info["days_used"],
            "Expected customer growth in 2026 (%)": round(info["growth"] * 100, 1),
            # text, so the column can hold both numbers and "not tested"
            "Weekly error when tested on 2025 (%)": "%.1f" % backtest[store_id] if store_id in backtest.index else "not tested",
        })
    fit = pd.DataFrame(fit_rows)
    st.dataframe(fit, hide_index=True, width="stretch")
    st.write("**What the R-squared means:** it is the share of the up-and-down movement in a store's daily sales that "
             "the model explains. For example, 0.94 means the calendar and weather explain about 94% of the ups "
             "and downs in that store's daily sales, and the rest is noise the model cannot see.")
    st.caption("Test on 2025: I pretended it was 31 Dec 2024, forecast 2025 using only 2022-2024 data with typical weather, "
               "and compared with what happened. The average gap per store-week was %.1f%% (Niagara Falls had too little "
               "history to test)." % backtest.mean())

    with st.expander("How the forecast is built, and the 3% price increase"):
        st.markdown(
            "- **One regression per store**, on open days only. It uses day of week, month, holiday, festival, "
            "promotion, Brock calendar, high temperature, rain, and a separate level for each year. I fit each store "
            "on its own because the five stores do not follow the same weekly or seasonal pattern "
            "(for example, Downtown is quieter on holidays while Port Dalhousie is busier).\n"
            "- **Closed days are zero.** If the 2026 calendar says a store is closed, its forecast is $0.\n"
            "- **Which years count.** The forecast starts from each store's 2025 level, not from an average of all years, "
            "because Downtown, Niagara-on-the-Lake and Brock have all moved a lot since 2022. Niagara Falls only learns "
            "from September 2024 on because its first months were a start-up period.\n"
            "- **Growth** is half of the latest yearly growth in customers (never below zero).\n"
            "- **The 3% price increase on 1 April 2026** is added once: the 2025 level already includes every earlier "
            "price rise, and growth is measured in customers (not dollars), so only the new rise is applied, as +3% on "
            "every sales forecast from 1 April on.")
        st.caption("Rebuild the file forecast_2026.csv at any time with: python forecast.py")


# =============================================================== ABOUT THE DATA
else:
    st.header("About the data")
    st.write("The data are simulated daily point-of-sale records for five stores, 2022 to 2025 "
             "(%s rows), plus a plan for 2026. They are not perfectly clean, so here is what I found and what I did."
             % f"{len(sales):,}")

    # ---- closed days
    st.subheader("Closed days")
    closed = sales[sales["open"] == 0].copy()
    closed["Why"] = "Other (one-off closure)"
    closed.loc[closed["dow"] >= 5, "Why"] = "Weekend"
    closed.loc[(closed["store_id"] == "S02") & closed["month"].isin([11, 12, 1, 2, 3]), "Why"] = "Winter season (Nov-Mar)"
    closed.loc[closed["holiday"].notna(), "Why"] = "Holiday"   # holiday wins when a day fits two reasons
    closed_table = closed.groupby(["store_name", "Why"]).size().unstack("Why").fillna(0).astype(int)
    closed_table["All closed days"] = closed_table.sum(axis=1)
    closed_table.index.name = "Store"
    st.write("The file records **%s** store-days as closed (out of %s). Closed days are stored as zero customers and "
             "zero sales, but they are not slow days, so I leave them out of every average and every chart of "
             "averages. The 2026 calendar tells the forecast which days are closed, and those get a forecast of zero."
             % (f"{len(closed):,}", f"{len(sales):,}"))
    st.dataframe(closed_table, width="stretch")
    st.caption("Each row is the number of closed days by reason, 2022-2025. Port Dalhousie is closed every "
               "winter, Brock is mostly closed on weekends, and Downtown had an unusual two-week closure in February 2023.")

    # ---- missing values
    st.subheader("Missing values")
    open_missing = open_all[open_all["total_sales"].isna()]
    # sales was already cleaned when loaded, so re-read the raw file to count the temperature gaps
    raw = pd.read_csv("data/gull_grind_daily_sales.csv")
    raw_temp_missing = raw[raw["temp_high_c"].isna()]
    missing = pd.DataFrame({
        "What was missing": ["Customers and every sales column (open day)", "High temperature (all stores that day)"],
        "Store-days": [len(open_missing), len(raw_temp_missing)],
        "Dates": [open_missing["date"].nunique(), raw_temp_missing["date"].nunique()],
        "What I did": ["Left blank: left out of averages, totals and the model. Not set to zero.",
                       "Filled from the days on either side (the weather is the same for every store)."],
    })
    st.dataframe(missing, hide_index=True, width="stretch")
    st.write("Holiday and festival are blank on most days because nothing happened, so I did not treat those blanks "
             "as missing. On the %d open days with missing sales, staff hours were still recorded, so those days are "
             "still counted as open." % len(open_missing))
    with st.expander("Which days had missing sales?"):
        listing = open_missing[["date", "store_name"]].copy()
        listing["date"] = listing["date"].dt.strftime("%Y-%m-%d")
        listing.columns = ["Date", "Store"]
        st.dataframe(listing, hide_index=True, width="stretch")

    # ---- the other things to know
    st.subheader("Other things to know")
    st.markdown(
        "- **Niagara Falls** opened on 2024-05-17, so it has less history than the other stores and "
        "year-over-year changes only cover days when it was already open a year earlier.\n"
        "- **Port Dalhousie** is a seasonal store (open April to October).\n"
        "- **Prices** have crept up over the years, so part of any sales growth is price, not more customers. "
        "Customers and sales per customer are shown separately for that reason.\n"
        "- **Weather** is one regional series, so every store sees the same weather on a given day.")
