# Power BI dashboard: build guide

Builds the one-page risk dashboard from `reports/portfolio_scored.csv`. About 30–45 minutes.

## 1. Load the data

1. Open Power BI Desktop → **Get Data → Text/CSV** → select `reports/portfolio_scored.csv` → **Load**.
2. In **Data view**, check the types:
   - `PD`, `AVG_UTILIZATION`, `PAY_TO_BILL` → Decimal number
   - `exposure`, `expected_loss`, `LIMIT_BAL` → Decimal number (format as currency or thousands)
   - `DEFAULT`, `customer_id`, `TOTAL_DELAY`, `PAY_1` → Whole number
   - `risk_tier`, `credit_band`, `age_group` → Text
3. Sort tiers in order: select `risk_tier` → **Sort by column**. First add a calculated column:

```dax
Tier Order = SWITCH(portfolio_scored[risk_tier], "Low", 1, "Medium", 2, "High", 3, "Critical", 4)
```

Then sort `risk_tier` by `Tier Order`. Do the same for `credit_band` if needed.

## 2. Measures

**Home → New measure** for each:

```dax
Total Customers = COUNTROWS(portfolio_scored)

Portfolio Default Rate = AVERAGE(portfolio_scored[DEFAULT])

Average PD = AVERAGE(portfolio_scored[PD])

Total Expected Loss = SUM(portfolio_scored[expected_loss])

Total Exposure = SUM(portfolio_scored[exposure])

High Risk Accounts =
CALCULATE(
    COUNTROWS(portfolio_scored),
    portfolio_scored[risk_tier] IN {"High", "Critical"}
)

High Risk Share of Defaults =
DIVIDE(
    CALCULATE(SUM(portfolio_scored[DEFAULT]), portfolio_scored[risk_tier] IN {"High", "Critical"}),
    SUM(portfolio_scored[DEFAULT])
)

EL as % of Exposure = DIVIDE([Total Expected Loss], [Total Exposure])
```

Format the rate and share measures as percentages.

## 3. Page layout

| Position | Visual | Fields |
|---|---|---|
| Top row | 4 **Card** visuals | Total Customers · Portfolio Default Rate · Total Expected Loss · High Risk Accounts |
| Middle left | **Clustered column chart** | Axis: `risk_tier` · Values: `Average PD` and `Portfolio Default Rate` |
| Middle right | **Donut chart** | Legend: `risk_tier` · Values: `Total Expected Loss` |
| Lower left | **Column chart** | Axis: `credit_band` · Values: `Portfolio Default Rate` |
| Lower right | **Table** (watchlist) | `customer_id`, `risk_tier`, `PD`, `TOTAL_DELAY`, `AVG_UTILIZATION`, `exposure`, `expected_loss`, sorted by `PD` descending |
| Left edge | **Slicers** | `risk_tier`, `credit_band`, `age_group` |

Filter the watchlist table to `risk_tier` = High or Critical (the top 20% of accounts).

## 4. Finishing

- Title: "Credit Card Portfolio — Default Risk & Expected Loss"
- Add a text box: "Expected loss = PD × exposure, LGD assumed 100% (upper bound)."
- Use one colour per tier, consistently across visuals (e.g. green → amber → orange → red).
- Save as `reports/credit_risk_dashboard.pbix` and take a screenshot for the README.

## What to say about it in an interview

"The dashboard is for a non-technical risk team. The cards give the portfolio view, the tier chart shows the model ranks customers correctly, the donut shows where the expected loss sits, and the watchlist is the actionable part: the high and critical tiers, sorted by PD, which the team can filter by credit band or age group."
