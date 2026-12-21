"""app.py - our final project website.

Topic 12: The online shop - will this customer come back?
Team: Agata, Cristina

Run it on your computer with:   streamlit run app.py
"""
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import tools

warnings.filterwarnings("ignore")  # scikit-learn's GridSearchCV is chatty about convergence; our models still fit fine

st.set_page_config(page_title="Will this customer come back?", page_icon="🛒")

FEATURES = ["NumOrders", "TotalMoney", "NumProducts", "AvgBasket", "DaysSinceLastOrder", "UK"]
TARGET = "Returned"


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return tools.load_data()


@st.cache_data
def get_customers(_data):
    customers = tools.customer_features(_data)
    customers["UK"] = (customers["Country"] == "United Kingdom").astype(int)
    return customers


@st.cache_resource                      # train the models ONCE (classes 9+10)
def train_models(customers, features, target):
    X = customers[features]
    y = customers[target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    scaler = StandardScaler().fit(X_train)                                   # fit on TRAIN only
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)   # "always guess the majority class"
    logreg = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)

    grid = GridSearchCV(
        MLPClassifier(max_iter=1000, random_state=0),
        {"hidden_layer_sizes": [(8,), (16,), (16, 8)], "alpha": [0.0001, 0.001, 0.01]},
        cv=5,
    )
    grid.fit(X_train_s, y_train)
    mlp = grid.best_estimator_

    return {
        "scaler": scaler, "baseline": baseline, "logreg": logreg, "mlp": mlp,
        "X_test": X_test, "X_test_s": X_test_s, "y_test": y_test,
        "mlp_params": grid.best_params_,
    }


data = get_data()
customers = get_customers(data)

st.title("The online shop: will this customer come back?")
st.caption("Final project · Introduction to Python and ML · Team: Agata, Cristina")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** from what a customer bought in their first months with the shop, can we predict
whether they will buy again later?

**What we expected (our hypothesis, written in the README on 16.12.2026):** we expected
customers with more orders and higher total spending to be more likely to return, but were
less confident that recency alone predicts loyalty - a big one-off purchase near the cutoff
(e.g. a holiday gift run) doesn't necessarily mean the customer will shop with us again.

**Why the time split matters.** We only use orders **up to 31 August 2011** to build each
customer's features; whether they "returned" is decided only by what happened **after** that
date. If we let information from after the cutoff leak into the features, the model would be
cheating - it would already half-know the answer. A real shop has to predict the future from
the past, so that is the only fair test.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown(f"""
**Source:** `Online_Retail.csv`, the line-by-line order data used in classes 2-6 - every
product on every invoice of a UK-based online gift shop, December 2010 to December 2011.

**Cleaning (see `tools.py`, function `load_data()`):**
- dropped **cancelled orders** - their invoice number starts with `"C"`
- dropped rows with **no CustomerID** - we cannot follow a customer we cannot identify
- dropped rows with a quantity or a price that is zero or negative (returns and adjustments,
  not real purchases)
- added `Amount = Quantity x UnitPrice`, the money of one order line

**One row per customer (see `tools.py`, function `customer_features()`):** for every customer
who ordered something on or before 31 August 2011, we build one row: number of orders, total
money spent, number of different products bought, the average basket (`TotalMoney / NumOrders`),
days since their last order, and their country.
""")
st.write(f"{len(data):,} clean order lines → {len(customers):,} customers with at least one order before the cutoff")
st.dataframe(customers.head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")

st.subheader("Returners vs. one-time visitors")
return_counts = customers[TARGET].value_counts()
st.write(
    f"**{return_counts[True]}** customers ({return_counts[True] / len(customers):.0%}) bought again after "
    f"31 August, **{return_counts[False]}** ({return_counts[False] / len(customers):.0%}) did not."
)
st.dataframe(customers[FEATURES[:-1]].describe().round(1))      # mean, std, median (50%)...

st.subheader("A chart you can change")
column = st.selectbox("Choose a feature", ["NumOrders", "TotalMoney", "NumProducts", "AvgBasket", "DaysSinceLastOrder"])
log_scale = st.checkbox("Log scale on the x-axis (money and orders are very skewed)", value=column in ("TotalMoney", "AvgBasket"))
fig, ax = plt.subplots()
bins = 30
if log_scale:                                   # on a log axis the bins must grow by ×, not +
    positive = customers.loc[customers[column] > 0, column]
    bins = np.logspace(np.log10(positive.min()), np.log10(positive.max()), 30)
for returned, label, color in [(True, "came back", "tab:blue"), (False, "did not come back", "tab:orange")]:
    values = customers.loc[customers[TARGET] == returned, column]
    if log_scale:
        values = values[values > 0]
    ax.hist(values, bins=bins, alpha=0.6, label=label, color=color)
if log_scale:
    ax.set_xscale("log")
ax.set_xlabel(column)
ax.set_ylabel("number of customers")
ax.set_title(f"{column}: returners vs. one-time visitors")
ax.legend()
st.pyplot(fig)


st.subheader("Does it matter how long ago the last order was?")
recency_groups = pd.cut(
    customers["DaysSinceLastOrder"],
    bins=[-1, 30, 60, 90, 180, 300],                      # group customers by days since their last order
    labels=["0-30", "31-60", "61-90", "91-180", "181+"],
)
recency_returns = customers.groupby(recency_groups, observed=True)[TARGET].mean() * 100   # % who came back
fig3, ax3 = plt.subplots()
ax3.bar(recency_returns.index, recency_returns.values, color="tab:green")
ax3.set_xlabel("days since the last order (before 31.08.2011)")
ax3.set_ylabel("% of customers who came back")
ax3.set_title("Return rate by days since the last order")
st.pyplot(fig3)
st.caption("We were unsure if recency matters - it clearly does: the longer a customer has been away, the less likely they come back.")

st.subheader("Statistical tests")
money_returned = customers.loc[customers[TARGET], "TotalMoney"]
money_not = customers.loc[~customers[TARGET], "TotalMoney"]
t_result = stats.ttest_ind(money_returned, money_not, equal_var=False)
st.markdown(f"""
**t-test - money spent, returners vs. one-time visitors.** H₀: the mean `TotalMoney` is the
same in both groups. p-value = **{t_result.pvalue:.4f}**.
The p-value is far below 0.05, so the difference is statistically significant: customers who
came back spent about £{money_returned.mean():.0f} on average before the cutoff, versus just
£{money_not.mean():.0f} for one-time visitors - a large, real gap that supports our hypothesis.
""")

table = pd.crosstab(customers["UK"], customers[TARGET])
chi2_result = stats.chi2_contingency(table)
st.dataframe(table.rename(index={0: "not UK", 1: "UK"}, columns={False: "did not return", True: "returned"}))
st.markdown(f"""
**Chi-square test - UK vs. other countries, returned yes/no.** H₀: whether a customer returns
does not depend on being from the UK or not. p-value = **{chi2_result.pvalue:.4f}**.
The p-value is well above 0.05, so we found no evidence that returning depends on being
UK-based - UK and non-UK customers return at similar rates. Country alone doesn't explain
who comes back.
""")

st.subheader("Return rate by country")
top = tools.top_countries(customers, n=6)
country_returns = (
    customers[customers["Country"].isin(top)]
    .groupby("Country")[TARGET]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)
fig2, ax2 = plt.subplots()
ax2.bar(country_returns.index, country_returns.values, color="tab:blue")
ax2.set_xlabel("Country")
ax2.set_ylabel("% of customers who returned")
ax2.set_title("Return rate by country (top 6 by customer count)")
ax2.tick_params(axis="x", rotation=30)   # long country names overlapped
st.pyplot(fig2)
st.caption("Complements the chi-square test above, which only compares UK vs. non-UK.")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
models = train_models(customers, FEATURES, TARGET)

rows = []
for name, model, X_eval in [
    ("Baseline (always \"will return\")", models["baseline"], models["X_test"]),
    ("Logistic regression", models["logreg"], models["X_test_s"]),
    ("MLP (best of GridSearchCV)", models["mlp"], models["X_test_s"]),
]:
    pred = model.predict(X_eval)
    rows.append({
        "model": name,
        "precision": precision_score(models["y_test"], pred),
        "recall": recall_score(models["y_test"], pred),
    })
scores = pd.DataFrame(rows).set_index("model").round(3)
st.dataframe(scores)
st.caption(f"Best MLP settings found by GridSearchCV: {models['mlp_params']}")

logreg_pred = models["logreg"].predict(models["X_test_s"])
st.write("Confusion matrix of the logistic regression (rows = reality, columns = prediction: 0 = will not return, 1 = will return):")
st.dataframe(confusion_matrix(models["y_test"], logreg_pred))

st.markdown("""
**Precision vs. recall - which mistake costs money?** The shop sends a 10%-off voucher to
every customer our model predicts will **not** come back ("will return" = positive class).
- **False negative** (128 test customers): we predict "will not return", but they would have
  come back anyway. The shop gives a voucher it did not need to give - this mistake **costs
  money directly**. High recall = few of these.
- **False positive** (152 test customers): we predict "will return", but they leave. They get
  no voucher, so we lose the chance to win them back. High precision = few of these.

We use the logistic regression for "try it yourself": it has the higher recall (0.738 vs
0.701 for the MLP), so fewer unnecessary vouchers; the MLP is a bit more precise (0.725 vs 0.704).
""")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    col1, col2 = st.columns(2)
    col1.metric("Keras network: precision", f"{keras_results['keras_precision']:.2f}")
    col1.metric("Keras network: recall", f"{keras_results['keras_recall']:.2f}")
    col2.metric(f"{keras_results['sklearn_model']}: precision", f"{keras_results['sklearn_precision']:.2f}")
    col2.metric(f"{keras_results['sklearn_model']}: recall", f"{keras_results['sklearn_recall']:.2f}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    st.markdown("""
Compared with our best scikit-learn model (logistic regression: precision=0.70,
recall=0.74), the Keras network scores higher on precision (0.73) but lower on recall
(0.68) - the same trade-off we found overall. The learning curve shows the validation
loss tracking right alongside the training loss with no late upward turn, so the network
isn't overfitting despite only ~2,500 training rows.
""")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
st.markdown("Describe a customer's first months with the shop:")

col1, col2 = st.columns(2)
num_orders = col1.slider("Number of orders so far", 1, 20, 2)
total_money = col1.slider("Total money spent so far (£)", 10, 3000, 300)
num_products = col2.slider("Number of different products bought", 1, 50, 8)
days_since = col2.slider("Days since the last order", 0, 270, 60)
country = st.selectbox("Country", tools.top_countries(customers) + ["Other"])

visitor = pd.DataFrame([{
    "NumOrders": num_orders,
    "TotalMoney": total_money,
    "NumProducts": num_products,
    "AvgBasket": total_money / num_orders,
    "DaysSinceLastOrder": days_since,
    "UK": 1 if country == "United Kingdom" else 0,
}])[FEATURES]

visitor_s = models["scaler"].transform(visitor)
probability = models["logreg"].predict_proba(visitor_s)[0, 1]

st.metric("Probability this customer buys again", f"{probability:.0%}")
if probability < 0.5:
    st.warning("Send this customer a 10% voucher - the model thinks they will not come back on their own.")
else:
    st.success("No voucher needed - the model thinks this customer will come back on their own.")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown("""
- **Limitations of our data:** we only have one year of data (Dec 2010-Dec 2011) from a single
  UK-based online gift shop, so our findings may not generalize to other retailers,
  countries, or time periods. We also have no information about *why* someone stopped
  ordering - price, a bad delivery experience, moving away, or switching to a competitor
  all look identical in our data.
- **Limitations of our model:** we use only 5-6 behavioral features (orders, money, products,
  basket size, recency, country) and a fairly short "after" window (September to early
  December 2011, about 3 months) to decide whether someone "returned." A customer who
  would have come back in month 4 or 5 is counted the same as someone who truly left for
  good.
- **What surprised us:** we expected one model to just be better overall, but instead each one
  was better at a different thing. The Keras network was more precise (0.73 vs 0.70) - when
  it says a customer will come back, it's right more often. But logistic regression catches
  more of the actual returners (recall 0.74 vs 0.68). So which one is "better" depends on
  what the shop cares about more: not wasting vouchers on people who'd return anyway, or not
  missing people who actually need one to come back.
- **What the AI got wrong (and how we noticed):** Claude suggested installing TensorFlow in
  Cristina's existing Python environment without flagging that TensorFlow did not yet fully
  support that Python version (3.13) on Apple Silicon. The notebook looked like it was simply
  running - no error message, nothing in VS Code showing it was stuck - but after about two
  hours it still hadn't finished. A friend helped diagnose the real cause (a Python-version
  conflict) and fixed it by creating a separate environment with Python 3.12, after which the
  notebook ran correctly in a couple of minutes.
- **With more time we would:** add recency-frequency-monetary (RFM) scores, try a longer
  "after" window to see if more customers eventually return, and look at which specific
  products or categories best predict a return.
""")
