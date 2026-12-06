# ISM2411 Capstone – Small-Business Loan Portfolio Analysis

[![Capstone Video](https://img.youtube.com/vi/Vy7wIfXw0X4/0.jpg)](https://www.youtube.com/watch?v=Vy7wIfXw0X4)

## Project Overview

This project analyzes a fictional Florida community bank's small-business loan portfolio using Python, focusing on credit risk, industry profitability, and risk-based pricing.

## Business Questions

1. How does the loan default rate vary across borrower credit score groups, and which groups present the greatest lending risk?
2. Which industries generate the highest and lowest net profit relative to their total loan amounts?
3. Do higher interest rates charged to borrowers with lower credit scores sufficiently compensate for their greater default losses?

## Dataset

The original dataset contains 5,000 loan records and 11 columns. After data cleaning and duplicate removal, 4,960 unique loan records remain.

## Key Findings

- The portfolio generated a net loss of approximately $1.13 million, with an observed default rate of 10.40%.
- Technology achieved the highest profit-to-loan ratio (3.21%), while the restaurant industry recorded the lowest (-6.58%).
- Higher interest rates were insufficient to compensate for observed default losses among borrowers scoring below 670.

## Financial Report

[View the final financial analysis report](finance_report.pdf)

## How to Run

1. Download or clone this repository.
2. Install the required packages: `python3 -m pip install "pandas>=2.0" matplotlib seaborn`
3. Open the project folder in your terminal.
4. Run `python3 capstone_finance.py`.
5. The script generates three PNG charts and exports the cleaned dataset to `data/clean_data.csv`.
