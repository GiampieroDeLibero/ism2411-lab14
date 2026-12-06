"""
Lab 14: Clean a Messy Sales CSV - ISM2411
Run from the repo folder:  python clean.py

Input:  data/messy_sales.csv
Output: data/clean_sales.csv  (used by Lab 15)

---------------------------------------------------------------------------
REFLECTION (Self-Assessment)
---------------------------------------------------------------------------
1. Most ambiguous decision: filling missing quantity_sold with the mean.
   An average quantity is a guess, not a real order, and it slightly
   changes revenue totals. I'd want to know WHY the quantity is missing
   (system error? cancelled order?) - if those orders were cancelled,
   dropping them would be more accurate than filling them.

2. Yes - every cleaning step below has a comment explaining WHY the
   decision was made (the business reason), not just WHAT the code does.

3. describe() showed a max quantity_sold of 9,999, which is clearly a
   placeholder value and not a real order, negative unit prices, which
   turned out to be product returns rather than errors, and a minimum
   quantity of 0, which I didn't expect at all.
---------------------------------------------------------------------------
"""

import pandas as pd

RAW_PATH = "data/messy_sales.csv"
CLEAN_PATH = "data/clean_sales.csv"


# ===========================================================================
# Exercise 1 - Inspect
# ===========================================================================
df = pd.read_csv(RAW_PATH)
print("=== Exercise 1: Inspect ===")
df.info()
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nMissing % per column:")
print((df.isnull().mean() * 100).round(2))

# Data quality issues found:
# 1. Missing values in several columns (see the missing % printed above):
#    about 7% of customer IDs, about 2% of regions and quantities, and a
#    few rows with no order ID or order date.
# 2. Unit Price is stored as text (object dtype) because it contains "$"
#    signs and thousands commas, so it can't be used in math.
# 3. Order Date is stored as text and mixes formats (2025-03-14,
#    03/14/2025, "March 14 2025") plus junk like "TBD" and "unknown",
#    so it can't be grouped by month until converted.
# 4. Column names have capital letters and spaces, which makes them
#    awkward to type in code (df["Unit Price"] vs df["unit_price"]).


# ===========================================================================
# Exercise 2 - Standardize column names
# ===========================================================================
print("\n=== Exercise 2: Standardize column names ===")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
print(list(df.columns))
# Expected: order_id, order_date, product_category, region,
#           unit_price, quantity_sold, customer_id


# ===========================================================================
# Exercise 3 - Handle missing values
# ===========================================================================
print("\n=== Exercise 3: Handle missing values ===")
print("Shape before:", df.shape)

# Drop rows missing order_id or order_date: an order without an ID can't be
# traced or de-duplicated, and an order without a date can't be placed in
# the monthly trend, so these rows can't be trusted or used.
df = df.dropna(subset=["order_id", "order_date"])

# Fill numeric columns that have only a few gaps (< 5%) with the column
# mean: losing the whole order for one missing number would throw away good
# region/category/price data, and with few gaps the mean barely shifts the
# totals. ID columns are skipped - an "average customer ID" is meaningless.
# The 9999 placeholder is excluded when computing the mean so it doesn't
# inflate the fill value (those rows are dropped in Exercise 6).
for col in df.select_dtypes("number").columns:
    if col.endswith("_id"):
        continue
    pct_missing = df[col].isnull().mean()
    if 0 < pct_missing < 0.05:
        fill_value = df.loc[df[col] != 9999, col].mean()
        df[col] = df[col].fillna(fill_value)
        print(f"Filled {col} ({pct_missing:.1%} missing) with mean {fill_value:.2f}")

# region is text, so it can't take a mean. Missing regions are labeled
# "Unknown" instead of dropping the rows: the sale still happened and its
# revenue should count in the totals and the monthly trend.
df["region"] = df["region"].fillna("Unknown")

# customer_id is left as-is: missing customers are likely guest checkouts,
# and the sales still count toward revenue.
print("Shape after:", df.shape)


# ===========================================================================
# Exercise 4 - Fix types
# ===========================================================================
print("\n=== Exercise 4: Fix types ===")

# Dates: format="mixed" parses each row on its own, so 03/14/2025 and
# "March 14 2025" still work even though the first row used 2025-03-14.
# Text like "TBD" or "unknown" can't be a date, so it becomes NaT.
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
print("Dates that became NaT:", df["order_date"].isna().sum())
df = df.dropna(subset=["order_date"])  # same reason as Exercise 3

# Price: remove "$" and commas, then convert. "-$45.00" -> "-45.00" -> -45.0
df["unit_price"] = (df["unit_price"].astype(str)
                    .str.replace("$", "", regex=False)
                    .str.replace(",", "", regex=False)
                    .str.strip())
df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
# Price couldn't be filled in Exercise 3 because it was still text; fill the
# few gaps with the mean now, for the same reason as the other numeric columns.
df["unit_price"] = df["unit_price"].fillna(df["unit_price"].mean())

# Quantity: make sure it's numeric, fill any gap left over with the mean
# (ignoring the 9999 placeholder), then round to whole units and store as int
df["quantity_sold"] = pd.to_numeric(df["quantity_sold"], errors="coerce")
qty_mean = df.loc[df["quantity_sold"] != 9999, "quantity_sold"].mean()
df["quantity_sold"] = df["quantity_sold"].fillna(qty_mean).round().astype(int)

df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
print(df.dtypes)


# ===========================================================================
# Exercise 5 - Check duplicates
# ===========================================================================
print("\n=== Exercise 5: Check duplicates ===")
dupes = df.duplicated().sum()
print("Duplicate rows:", dupes)
if dupes > 0:
    # Exact duplicate rows are the same order recorded twice; keeping them
    # would double-count that revenue.
    df = df.drop_duplicates()
    print("Shape after removing duplicates:", df.shape)


# ===========================================================================
# Exercise 6 - Describe
# ===========================================================================
print("\n=== Exercise 6: Describe ===")
print(df.describe())

# Suspicious statistics:
# 1. quantity_sold max = 9,999 (and it drags the mean up to ~11.5 while the
#    median is 3). No single order sells 9,999 units of paper or storage
#    bins; this is a placeholder a system or clerk enters when the real
#    quantity is unknown. It also creates a fake $59,994 "biggest order".
# 2. unit_price and revenue go negative (min price -$1,774.99). Business
#    explanation: these are returns or refunds recorded as negative sales.
# 3. quantity_sold min = 0. An order with zero units could be a cancelled
#    order or an order that was opened but never fulfilled. I kept these
#    rows (revenue is $0, so they don't change totals) but would ask the
#    sales team whether they should be counted as orders.

# Drop the 9,999 placeholder rows: they are not real orders, and leaving
# them in would make one fake order look like the biggest sale of the year.
before = len(df)
df = df[df["quantity_sold"] != 9999]
print(f"Dropped {before - len(df)} placeholder rows (quantity_sold = 9999)")

# Keep negative revenue rows: returns are real business events, and dropping
# them would overstate net revenue.
print("Return rows kept (negative revenue):", (df["revenue"] < 0).sum())


# ===========================================================================
# Exercise 7 - Save
# ===========================================================================
print("\n=== Exercise 7: Save ===")
df.to_csv(CLEAN_PATH, index=False)

check = pd.read_csv(CLEAN_PATH, parse_dates=["order_date"])
print("Reloaded shape:", check.shape)  # expect about 4,700 rows x 8 columns
print(check.dtypes)
