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
import seaborn as sns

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
# 3. Application Date contains 30 missing values, inconsistent date formats, and invalid data entries.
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

# Comvert mixed date formats into a consistent datetime format. Invalid dates become NaT rather than inventing application dates.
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

# Treat 9,999 employees as an invalid placeholder because it is inconsistent with the small-business portfolio. Preserve the associated loan and financial information.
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