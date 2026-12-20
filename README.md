# Topic 12 - The online shop: will this customer come back?

Final project, Introduction to Python and Machine Learning.

**Team:** Agata, Cristina

## 1. Our question

From what a customer bought in their first months with the shop, can we predict whether
they will buy again later - and could the shop use that prediction to decide who gets a
"come back" voucher?

## 2. Our hypothesis

*Our expectation going into the analysis (written 16.12.2026):*

We expect customers who have already placed several orders and spent more in total to be more likely to come back - repeat purchases suggest they're satisfied, habitual shoppers.
We're less confident that recency (days since their last order) predicts a return on its own: a customer could place a big order right before our cutoff just because of a one-off deal, a holiday gift run, or something unusual that caught their eye, with no real intention of shopping with us regularly. So we treat NumOrders and TotalMoney as our strongest expected predictors, and DaysSinceLastOrder as a weaker, more uncertain one.

## 3. Our data

- **Source:** `Online_Retail.csv` - the line-by-line order data of a UK-based online gift
  shop, December 2010 to December 2011, used in classes 2-6. One row = one product on one
  invoice.
- **Why this topic can use it "from class":** the topic sheet allows it ("Data (from class):
  Online_Retail.csv"), since the real one-afternoon data-collection work for this topic is the
  **feature engineering** - turning ~540,000 order lines into one row per customer - not
  collecting new data.
- **Size:** 541,909 raw rows → 397,884 clean order lines → 3,312 customers with at least one
  order on or before the cutoff date (well above the topic's minimum of "all customers with an
  ID").

### The time split (why it matters)

We use orders **up to and including 31 August 2011** to build every feature for a customer.
Whether a customer "returned" is decided only by looking at **what happened after that date**
(up to the end of the data, 9 December 2011). If any information from after the cutoff leaked
into the features, the model would effectively already know part of the answer - that is not a
fair test, and it is not how the shop would actually use the model (it has to predict the
future from the past, never the other way round).

### Cleaning (`tools.py`, `load_data()`)

| Problem | What we did |
|---|---|
| Cancelled orders (invoice number starts with `"C"`) | dropped - not a completed sale |
| Missing `CustomerID` | dropped - about 25% of rows; we cannot follow a customer we cannot identify |
| Quantity or price ≤ 0 | dropped - returns, adjustments and other non-purchase rows |

### One row per customer (`tools.py`, `customer_features()`)

For every customer with at least one order on or before 31 August 2011:

| Column | Meaning |
|---|---|
| `NumOrders` | number of different invoices before the cutoff |
| `TotalMoney` | total money spent before the cutoff |
| `NumProducts` | number of different products (StockCode) bought before the cutoff |
| `AvgBasket` | `TotalMoney / NumOrders` |
| `DaysSinceLastOrder` | days between the customer's last order and the cutoff |
| `Country` / `UK` | the country used most often; `UK` = 1 if that country is the United Kingdom |
| `Returned` (label, training only) | did the customer buy anything **after** the cutoff? |

## 4. What we found

See the website for the charts, the t-test (money spent: returners vs. one-time visitors) and the chi-square test (UK vs. other countries x returned yes/no) - both are explained with their p-value and a plain-language sentence on the page itself.

- **Recency matters a lot:** 77% of customers whose last order was 0-30 days before the cutoff came back, but only 36% of those who had been away 181+ days - so our hypothesis was wrong about recency being a weak predictor (see the green chart on the website).

## 5. Our models

- **Baseline:** `DummyClassifier` (always predicts the majority class - "will return").
- **Logistic regression** and an **MLP classifier**, both with `StandardScaler`, compared by **precision** and **recall**. The shop sends a 10%-off voucher to everyone predicted "will not return" ("will return" = positive class):
  - **false negative** (128 test customers) - we predict "will not return", but the customer would have come back anyway → an unnecessary voucher, which costs money directly. High recall = few of these.
  - **false positive** (152 test customers) - we predict "will return", but the customer leaves → no voucher, a lost chance to win them back. High precision = few of these.
  - Logistic regression has the higher recall (0.738 vs 0.701), the MLP the higher precision (0.725 vs 0.704). We use logistic regression on the "try it yourself" part.
- `GridSearchCV` tunes the MLP's `hidden_layer_sizes` and `alpha`.
- **Keras network** (`keras_part.ipynb`): a small dense network (`Dense(16) → Dropout(0.2) →
  Dense(8) → Dense(1, sigmoid)`), trained on the **exact same train/test split** as the website
  (`test_size=0.25, random_state=0, stratify=Returned`), so its precision and recall are
  directly comparable with the scikit-learn models.

## 6. Is our result real?

- **Limitations of our data:** we only have one year of data (Dec 2010-Dec 2011) from a single
  UK-based online gift shop, so our findings may not generalize to other retailers,
  countries, or time periods. We also have no information about *why* someone stopped ordering - price, a bad delivery experience, moving away, or switching to a competitor all look identical in our data. 
- **Limitations of our model:** we use only 5-6 behavioral features (orders, money, products, basket size, recency, country) and a fairly short "after" window (September to early December 2011, about 3 months) to decide whether someone "returned." A customer who would have come back in month 4 or 5 is counted the same as someone who truly left for good.
- **What surprised us:** we expected one model to just be better overall, but instead each one was better at a different thing. The Keras network was more precise (0.73 vs 0.70) - when it says a customer will come back, it's right more often. But logistic regression catches more of the actual returners (recall 0.74 vs 0.68). So which one is "better" depends on what the shop cares about more: not wasting vouchers on people who'd return anyway, or not missing people who actually need one to come back.
- **What the AI got wrong (and how we noticed):** Claude suggested installing TensorFlow in Cristina's existing Python environment without flagging that TensorFlow did not yet fully support that Python version (3.13) on Apple Silicon. The notebook looked like it was simply running - no error message, nothing in VS Code showing it was stuck - but after about two hours it still hadn't finished. A friend helped diagnose the real cause (a Python-version conflict) and fixed it by creating a separate environment with Python 3.12, after which the notebook ran correctly in a couple of minutes.
- **With more time we would:** add recency-frequency-monetary (RFM) scores, try a longer "after" window to see if more customers eventually return, and look at which specific products or categories best predict a return.

(Also answered on the website itself, section 6 - keep both copies in sync.)

## Who did what

| Member | Part |
|---|---|
| Cristina | Fed the project requirements and data into Claude to generate the initial code (Keras network, data pipeline, Streamlit app), then ran, tested, debugged and verified everything end-to-end (including in Google Colab), analysed and interpreted the results, and prepared the presentation; corrected the README (precision/recall, results, recency finding) |
| Agata | Reviewed and tested the code and results, added the recency chart, fixed the precision/recall explanation and added the confusion matrix on the website, uploaded the project to GitHub and deployed it on Streamlit, and prepared the presentation |

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Before every upload to GitHub: run `keras_part.ipynb` from top to bottom (Kernel → Restart &
Run All) so that `results/keras_learning_curve.png`, `results/keras_results.json` and
`results/keras_model.keras` are up to date, then test `streamlit run app.py` locally, then
upload.
