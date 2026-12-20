"""tools.py - data loading and feature engineering for our final project.

Topic 12: The online shop - will this customer come back?

load_data() reads and cleans the raw line-by-line order data.
customer_features() turns it into one row per customer (classes 9+10 style groupby),
with features built only from orders up to a cutoff date, and a label that looks
at what happened *after* that date - so we never use information from the future
to predict the future.
"""
from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent / "data" / "Online_Retail.csv"

# The split date from our topic: features use everything up to here,
# the label looks at what the customer did after this date.
CUTOFF_DATE = pd.Timestamp("2011-08-31")


def load_data():
    """Read the raw Online_Retail.csv, clean it, return one clean line-item table.

    Cleaning steps (see the README for why):
      1. drop cancelled orders - their invoice number starts with "C"
      2. drop rows with no CustomerID - we cannot follow a customer we cannot identify
      3. parse the date text into real dates
      4. drop rows with a quantity or a price that is zero or negative (returns,
         bad debt adjustments, test rows - not real purchases)
      5. add Amount = Quantity * UnitPrice, the money of that one order line
    """
    data = pd.read_csv(DATA_FILE, encoding="latin1")

    data["InvoiceNo"] = data["InvoiceNo"].astype(str)
    data = data[~data["InvoiceNo"].str.startswith("C")]           # 1. cancelled orders

    data = data.dropna(subset=["CustomerID"])                     # 2. missing customer ID
    data["CustomerID"] = data["CustomerID"].astype(int)

    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], format="%m/%d/%y %H:%M")  # 3.

    data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)]  # 4. impossible values

    data["Amount"] = data["Quantity"] * data["UnitPrice"]          # 5.

    return data.reset_index(drop=True)


def customer_features(data, cutoff=CUTOFF_DATE, with_label=True):
    """Build one row per customer from the orders up to `cutoff` (a groupby, as in class).

    Columns:
      Country             - the country most often used by this customer
      NumOrders           - how many different invoices (orders) before `cutoff`
      TotalMoney          - total money spent before `cutoff`
      NumProducts         - how many different products (StockCode) bought before `cutoff`
      AvgBasket           - TotalMoney / NumOrders
      DaysSinceLastOrder  - days between the customer's last order and `cutoff`

    If with_label is True, also adds:
      Returned            - True if the customer bought anything AFTER `cutoff`
    """
    before = data[data["InvoiceDate"] <= cutoff]

    customers = before.groupby("CustomerID").agg(
        NumOrders=("InvoiceNo", "nunique"),
        TotalMoney=("Amount", "sum"),
        NumProducts=("StockCode", "nunique"),
        LastOrder=("InvoiceDate", "max"),
        Country=("Country", lambda s: s.mode().iat[0]),
    )
    customers["AvgBasket"] = customers["TotalMoney"] / customers["NumOrders"]
    customers["DaysSinceLastOrder"] = (cutoff - customers["LastOrder"]).dt.days
    customers = customers.drop(columns=["LastOrder"])
    customers = customers.reset_index()

    if with_label:
        after = data[data["InvoiceDate"] > cutoff]
        returning_ids = set(after["CustomerID"].unique())
        customers["Returned"] = customers["CustomerID"].isin(returning_ids)

    return customers


def top_countries(customers, n=6):
    """The n countries with the most customers; everything else becomes 'Other'.

    Used so that a visitor on the "try it yourself" page gets a short, realistic
    dropdown list instead of all ~35 countries (most of which have only 1-2 customers).
    """
    counts = customers["Country"].value_counts()
    return list(counts.head(n).index)
