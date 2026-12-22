import pandas as pd

pd.set_option('display.max_columns', None)

sales = pd.read_csv("data/gull_grind_daily_sales.csv", parse_dates=["date"])
sales['year'] = sales['date'].dt.year
sales['month'] = sales['date'].dt.month

# Number of days closed / store
closed = sales[sales['open'] == 0]
print(closed.groupby('store_name').size())

# Number of missing value
missing = sales.isna().sum()
print(missing)

# ---------- Missing values: look at the real gaps ----------
# holiday and event are blank when there is none, so those are not problems.
print("\nRows with missing sales (customers and all sales columns):")
print(sales[sales['total_sales'].isna()][['date', 'store_name', 'open', 'weather', 'staff_hours']])

print("\nDates with missing temperature, and how many stores each affects:")
print(sales[sales['temp_high_c'].isna()].groupby('date').size())

# ---------- Total sales by store and year ----------
yearly = sales.groupby(['store_name', 'year'])['total_sales'].sum().unstack()
print("\nTotal sales by store and year ($):")
print(yearly.round(0))

# ---------- Average open-day sales by store, year and month ----------
# Closed days are recorded as zero, so keep only open days before averaging.
open_days = sales[sales['open'] == 1]
avg_day = open_days.groupby(['store_name', 'year', 'month'])['total_sales'].mean().unstack('month')
pd.set_option('display.width', 200)  # stop pandas wrapping the wide table
print("\nAverage sales per open day ($), months across the top:")
print(avg_day.round(0))
