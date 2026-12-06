"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Ha Nguyen Anh Nguyen
Date: December 6, 2026

Business Questions:
1. How does the loan default rate vary across borrower credit score groups, and which groups present the greatest lending risk?
2. Which industries generate the highest and lowest net profit relative to their total loan amounts?
3. Do higher interest rates charged to borrowers with lower credit scores sufficiently compensate for their greater default losses?
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ── 1. LOAD ───────────────────────────────────────────────────

DATA_FILE = "data/capstone_finance.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print("Duplicate rows:")
print(df.duplicated().sum())

print("Industry categories:")
print(df["Industry"].value_counts())

print("Standardized industry categories:")
print(df["Industry"].str.strip().str.title().value_counts())

print("Application dates:")
print(df["Application Date"].value_counts())

print("Employee count statistics:")
print(df["Employees"].describe())

print("Loan status:")
print(df["Loan Status"].value_counts())

# Data Quality Observations

# 1. The raw dataset contains 5,000 rows and 11 columns.
# 2. Column names contain capital letters and spaces.
# 3. Application Date contains 30 blank values, 20 invalid entries (e.g., "TBD", "unknown", "00/00/0000"), and some dates typed in a different format (e.g., 03/14/2025).
# 4. Loan Amount and Profit are stored as currency strings instead of numeric values.
# 5. Negative profits represent losses from defaulted loans. 
# 6. Industry contains inconsistent capitalization, extra spaces, and two misspelled categories.
# 7. Region contains 128 missing values.
# 8. Credit Score contains 91 missing values.
# 9. There are 40 exact duplicate rows.
# 10. Employees contains an unrealistic maximum of 9999, compared with a median of 11 employees.

# ── 2. CLEAN ──────────────────────────────────────────────────

raw_rows = len(df)

# Standardize column names for consistent and easier access.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print("Standardized column names:")
print(df.columns.tolist())

# Remove exact duplicates to avoid double-counting loans, lending amounts, and bank profits.
df = df.drop_duplicates().copy()

print("Rows after removing duplicates:", len(df))

# Convert mixed date formats into a consistent datetime format. Invalid entries (30 blanks + 20 junk values = 50 total) become NaT rather than inventing application dates. Dates are not used in the three business questions, so these rows are kept.
df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)

print("Missing or invalid application dates:")
print(df["application_date"].isnull().sum())

# Remove currency symbols and commas so that loan amounts and profits can be used in financial calculations.
df["loan_amount"] = df["loan_amount"].str.replace(
    "$", "", regex=False
).str.replace(",", "", regex=False).astype(float)

df["profit"] = df["profit"].str.replace(
    "$", "", regex=False
).str.replace(",", "", regex=False).astype(float)

print("Cleaned financial columns:")
print(df[["loan_amount", "profit"]].head())

# Retain negative profits because they represent actual financial losses from defaulted loans. Removing them would overstate the bank's profitability.
print("Number of loans with negative profit:")
print((df["profit"] < 0).sum())

print("Total financial losses:")
print(df.loc[df["profit"] < 0, "profit"].sum())

# Standardize industry capitalization and remove extra spaces to prevent the same industry from being counted separately.
df["industry"] = df["industry"].str.strip().str.title()

# Correct the two misspellings identified during inspection.
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print("Cleaned industry categories:")
print(df["industry"].value_counts())

print("Number of industries:")
print(df["industry"].nunique())

# Label missing regions as Unknown to retain valid loan records without assigning them to an incorrect location.
df["region"] = df["region"].fillna("Unknown")

print("Cleaned region categories:")
print(df["region"].value_counts())

# Retain missing credit scores instead of imputing values. Estimated scores could incorrectly classify borrower risk. These loans will be excluded from credit-score-based analysis but retained for overall industry profitability analysis.
print("Missing credit scores:")
print(df["credit_score"].isnull().sum())

# Treat 9999 employees as an invalid placeholder because it is inconsistent with the small-business portfolio. Preserve the associated loan and financial information.
df["employees"] = df["employees"].replace(9999, float("nan"))

print("Cleaned employee statistics:")
print(df["employees"].describe())

# Verify the results of all cleaning decisions.

print("======= CLEANING SUMMARY =======")

print("Original rows:", raw_rows)
print("Cleaned rows:", len(df))
print("Rows removed:", raw_rows - len(df))

print("Remaining duplicate rows:")
print(df.duplicated().sum())

print("Duplicate loan IDs:")
print(df["loan_id"].duplicated().sum())

print("Remaining missing values:")
print(df.isnull().sum())

print("Cleaned data types:")
df.info()

print("Cleaned descriptive statistics:")
print(df.describe())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Group borrowers by credit score for risk comparison.
df["credit_group"] = pd.cut(
    df["credit_score"],
    bins=[299, 579, 669, 739, 850],
    labels=["300-579", "580-669", "670-739", "740-850"]
)

# Identify defaulted loans using a binary indicator.
df["is_default"] = (
    df["loan_status"] == "Default"
).astype(int)

# Calculate profit as a percentage of the loan amount.
df["profit_ratio"] = df["profit"] / df["loan_amount"] * 100

# Separate positive earnings from default losses.
df["positive_profit"] = df["profit"].clip(lower=0)

df["default_loss"] = (-df["profit"]).where(
    (df["is_default"] == 1) & (df["profit"] < 0),
    0
)

print("Credit score groups:")
print(df["credit_group"].value_counts(sort=False))

print("Default indicator:")
print(df["is_default"].value_counts())

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("======= PORTFOLIO SUMMARY =======")

print(df.describe())

total_loans = len(df)
total_lending = df["loan_amount"].sum()
total_profit = df["profit"].sum()
total_positive_profit = df["positive_profit"].sum()
total_default_losses = df["default_loss"].sum()

default_rate = df["is_default"].mean() * 100
portfolio_profit_ratio = total_profit / total_lending * 100

print(f"Total loans: {total_loans:,}")
print(f"Total lending: ${total_lending:,.2f}")
print(f"Positive earnings: ${total_positive_profit:,.2f}")
print(f"Default losses: ${total_default_losses:,.2f}")
print(f"Net profit: ${total_profit:,.2f}")
print(f"Overall default rate: {default_rate:.2f}%")
print(f"Portfolio profit ratio: {portfolio_profit_ratio:.2f}%")

print("Net profit by region:")
print(
    df.groupby("region")["profit"]
    .sum()
    .sort_values(ascending=False)
)

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────

# How does the loan default rate vary across borrower credit score groups, and which groups present the greatest lending risk?

# Exclude missing credit scores to avoid incorrectly classifying borrowers into risk categories.
credit_data = df.dropna(subset=["credit_group"]).copy()

# Calculate loan counts, default counts, and default rates for each credit score group.
credit_summary = credit_data.groupby(
    "credit_group", observed=True
).agg(
    total_loans=("loan_id", "count"),
    defaulted_loans=("is_default", "sum"),
    default_rate=("is_default", "mean")
)

# Convert default proportions into percentages.
credit_summary["default_rate"] *= 100

print("======= QUESTION 1 =======")
print(credit_summary.round(2))

# Identify the highest-risk and lowest-risk groups.
highest_risk = credit_summary["default_rate"].idxmax()
lowest_risk = credit_summary["default_rate"].idxmin()

highest_rate = credit_summary["default_rate"].max()
lowest_rate = credit_summary["default_rate"].min()

# Calculate the difference and relative level of risk.
risk_gap = highest_rate - lowest_rate
risk_multiple = highest_rate / lowest_rate

print(f"Highest-risk group: {highest_risk}")
print(f"Highest default rate: {highest_rate:.2f}%")

print(f"Lowest-risk group: {lowest_risk}")
print(f"Lowest default rate: {lowest_rate:.2f}%")

print(f"Default rate gap: {risk_gap:.2f} percentage points")
print(f"Relative default risk: {risk_multiple:.2f} times")

# Create the charts folder if it does not exist.
Path("charts").mkdir(exist_ok=True)

plt.figure(figsize=(10, 6))

# Include the sample size for each credit score group.
labels = [
    f"{group}\n(n = {count:,})"
    for group, count in zip(
        credit_summary.index,
        credit_summary["total_loans"]
    )
]

bars = plt.bar(
    labels,
    credit_summary["default_rate"],
    color=["#C94B4B", "#DF9C3F", "#6B9E80", "#27866C"],
    width=0.6
)

# Display the default rate above each bar.
plt.bar_label(bars, fmt="%.2f%%", padding=4)

# Add the overall portfolio default rate as a benchmark.
plt.axhline(
    y=default_rate,
    color="#475569",
    linestyle="--",
    linewidth=1.5,
    label=f"Portfolio default rate: {default_rate:.2f}%"
)

plt.title(
    "Observed Loan Default Rate by Borrower Credit Score",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Borrower Credit Score Group")
plt.ylabel("Default Rate (%)")

plt.ylim(0, credit_summary["default_rate"].max() * 1.3)

plt.legend(loc="upper right")
plt.grid(axis="y", alpha = 0.2)
plt.gca().set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    "charts/default_rate.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

# Finding: The observed default rate decreases as credit scores increase. Borrowers scoring 300-579 have the highest default rate at 26.92%, approximately 8.01 times the 3.36% rate of borrowers scoring 740-850.
# Business implication: The bank should review its underwriting and risk assessment procedures for borrowers scoring below 670, as both groups exceed the overall portfolio default rate of 10.40%.
# Limitation: The lowest credit score group contains only 104 loans, and 91 loans with missing credit scores are excluded from this analysis. Default rates reflect observed performance rather than lifetime default risk.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────

# Which industries generate the highest and lowest net profit relative to their total loan amounts?

# Calculate total lending and net profit for each industry.
industry_summary = df.groupby("industry").agg(
    total_loans=("loan_id", "count"),
    total_lending=("loan_amount", "sum"),
    net_profit=("profit", "sum")
)

# Normalize net profit by total lending to compare industries with different amounts of capital.
industry_summary["profit_ratio"] = (
    industry_summary["net_profit"] / industry_summary["total_lending"] * 100
)

# Sort industries by profitability.
industry_summary = industry_summary.sort_values(
    "profit_ratio"
)

print("======= QUESTION 2 =======")
print(industry_summary.round(2).to_string())

# Identify the best and worst performing industries.
best_industry = industry_summary["profit_ratio"].idxmax()
worst_industry = industry_summary["profit_ratio"].idxmin()

best_ratio = industry_summary["profit_ratio"].max()
worst_ratio = industry_summary["profit_ratio"].min()

# Measure the difference in profitability.
profitability_gap = best_ratio - worst_ratio

print(f"Best-performing industry: {best_industry}")
print(f"Highest profit-to-loan ratio: {best_ratio:.2f}%")

print(f"Worst-performing industry: {worst_industry}")
print(f"Lowest profit-to-loan ratio: {worst_ratio:.2f}%")

# Calculate combined net profit from all other industries.
other_industries_profit = (
    industry_summary["net_profit"].sum() - industry_summary.loc[worst_industry, "net_profit"]
)

print(f"Net profit excluding {worst_industry}: "
      f"${other_industries_profit:,.2f}")

# Use green for positive profitability and red for losses.
colors = [
    "#C94B4B" if value < 0 else "#27866C"
    for value in industry_summary["profit_ratio"]
]

plt.figure(figsize=(10, 6))

bars = plt.barh(
    industry_summary.index,
    industry_summary["profit_ratio"],
    color=colors,
    height=0.6
)

# Display profitability percentages beside each bar.
plt.bar_label(bars, fmt="%.2f%%", padding=4)

# Add a break-even reference line.
plt.axvline(
    0,
    color="#475569",
    linestyle="--",
    linewidth=1.5,
    label="Break-even (0%)"
)

plt.title(
    "Net Profit Relative to Lending by Industry",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Net Profit / Total Loan Amount (%)")
plt.ylabel("Industry")

# Provide enough space for the percentage labels.
plt.xlim(
    industry_summary["profit_ratio"].min() - 1.5,
    industry_summary["profit_ratio"].max() + 1.5
)

plt.legend(loc="lower right")
plt.grid(axis="x", alpha=0.2)
plt.gca().set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    "charts/industry_profitability.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

# Finding: Technology generates the highest profit-to-loan ratio of 3.21%, while Restaurants generates the lowest ratio of -6.58%, a gap of 9.78 percentage points.
# Additional insight: Restaurants generates $4.61 million in net losses, outweighing the combined $3.47 million net profit generated by the other seven industries.
# Business implication: The bank should review its restaurant lending exposure, cash flow assessment, and industry-specific underwriting procedures.
# Limitation: Profit reflects earnings and losses to date rather than lifetime loan returns. Differences in loan terms, borrower creditworthiness, and loan age may also influence industry profitability.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────

# Do higher interest rates charged to borrowers with lower credit scores sufficiently compensate for their greater default losses?

# Group loans by credit score to compare interest rates, positive earnings, default losses, and net profitability.
risk_return = credit_data.groupby(
    "credit_group", observed=True
).agg(
    average_interest_rate=("interest_rate", "mean"),
    total_lending=("loan_amount", "sum"),
    positive_earnings=("positive_profit", "sum"),
    default_losses=("default_loss", "sum"),
    net_profit=("profit", "sum")
)

# Normalize earnings and losses by total lending to compare credit groups with different portfolio sizes.
risk_return["earnings_ratio"] = (
    risk_return["positive_earnings"] / risk_return["total_lending"] * 100
)

risk_return["loss_ratio"] = (
    risk_return["default_losses"] / risk_return["total_lending"] * 100
)

risk_return["net_profit_ratio"] = (
    risk_return["net_profit"] / risk_return["total_lending"] * 100
)

print("======= QUESTION 3 =======")
print(risk_return.round(2).to_string())

# Identify the most and least profitable credit groups.
best_credit_group = risk_return["net_profit_ratio"].idxmax()
worst_credit_group = risk_return["net_profit_ratio"].idxmin()

print(f"Most profitable credit group: {best_credit_group}")
print(f"Least profitable credit group: {worst_credit_group}")

# Identify groups where default losses exceed earnings.
print("Credit groups where losses exceed earnings:")

print(
    risk_return.loc[
        risk_return["loss_ratio"] > risk_return["earnings_ratio"],
        ["average_interest_rate", "net_profit_ratio"]
    ].round(2)
)

# Create a grouped bar chart to compare positive earnings and default losses across credit groups.
positions = range(len(risk_return))
width = 0.35

plt.figure(figsize=(10, 6))

earnings_bars = plt.bar(
    [x - width / 2 for x in positions],
    risk_return["earnings_ratio"],
    width=width,
    color="#27866C",
    label="Positive Earnings"
)

loss_bars = plt.bar(
    [x + width / 2 for x in positions],
    risk_return["loss_ratio"],
    width=width,
    color="#C94B4B",
    label="Default Losses"
)

# Include the average annual interest rate for each group to connect loan pricing with financial performance.
labels = [
    f"{group}\n({rate:.2f}% interest)"
    for group, rate in zip(
        risk_return.index,
        risk_return["average_interest_rate"]
    )
]

plt.xticks(list(positions), labels)

# Display financial ratios above each bar.
plt.bar_label(earnings_bars, fmt="%.2f%%", padding=4)
plt.bar_label(loss_bars, fmt="%.2f%%", padding=4)

plt.title(
    "Do Loan Earnings Cover Default Losses?",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Credit Score Group (Average Annual Interest Rate)")
plt.ylabel("Percentage of Total Loan Amount (%)")

# Provide additional space for labels and the legend.
plt.ylim(
    0,
    risk_return[["earnings_ratio", "loss_ratio"]].max().max() * 1.35
)

plt.legend(loc="upper right")
plt.grid(axis="y", alpha=0.2)
plt.gca().set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    "charts/risk_return.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

# Finding: Borrowers scoring 580-669 generate a net profit ratio of -2.89% despite an average annual interest rate of 12.10%. Borrowers scoring 740-850 generate a positive profit ratio of 2.18% at a lower interest rate of 7.33%.
# Additional insight: The 580-669 credit group generates approximately $4.95 million in net losses, indicating that higher interest rates have not sufficiently compensated for observed default losses.
# Business implication: The bank should reassess its risk-based pricing strategy and strengthen borrower cash flow and repayment capacity assessments rather than relying solely on higher interest rates.
# Limitation: Profit represents financial performance to date, not lifetime loan returns. Interest rates are annual contractual rates, while earnings and losses are cumulative. The analysis does not establish a causal relationship between pricing and profitability.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────

# Export the cleaned dataset and derived financial indicators for reproducibility and future analysis.
df.to_csv("data/clean_data.csv", index=False)

print("======= CAPSTONE COMPLETE =======")
print("Final dataset shape:", df.shape)
print("Clean data saved to data/clean_data.csv")
print("All three charts saved to the charts folder.")