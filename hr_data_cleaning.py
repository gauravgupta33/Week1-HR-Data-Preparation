# Week 1: HR Data Collection & Preparation
# Keep hr_employee_raw.csv in the same directory before running this script.

import pandas as pd
import numpy as np

df = pd.read_csv("hr_employee_raw.csv")
print("Original shape:", df.shape)
print("Missing values before cleaning:\n", df.isna().sum())
print("Duplicate rows before cleaning:", df.duplicated().sum())

# Trim whitespace and remove exact duplicates.
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("string").str.strip()
df = df.drop_duplicates().copy()

# Standardize categorical values.
dept_map = {"it":"IT","hr":"HR","sales":"Sales","finance":"Finance","mktg":"Marketing","marketing":"Marketing","operations":"Operations"}
gender_map = {"male":"Male","m":"Male","female":"Female","f":"Female","non-binary":"Non-binary"}
attrition_map = {"yes":"Yes","y":"Yes","no":"No","n":"No"}
work_map = {"on-site":"On-site","on site":"On-site","office":"On-site","hybrid":"Hybrid","remote":"Remote"}
education_map = {"bachelor's":"Bachelor's","master's":"Master's","diploma":"Diploma","phd":"PhD"}

df["Department"] = df["Department"].astype("string").str.lower().map(dept_map)
df["Gender"] = df["Gender"].astype("string").str.lower().map(gender_map)
df["Attrition"] = df["Attrition"].astype("string").str.lower().map(attrition_map)
df["Work_Mode"] = df["Work_Mode"].astype("string").str.lower().map(work_map)
df["Education"] = df["Education"].astype("string").str.lower().map(education_map)

# Convert numeric columns and dates.
for col in ["Age","Salary_INR","Experience_Years","Performance_Rating"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df["Joining_Date"] = pd.to_datetime(df["Joining_Date"], errors="coerce", dayfirst=True, format="mixed")

# Turn invalid values into missing values using agreed validation ranges.
df.loc[~df["Age"].between(18,65), "Age"] = np.nan
df.loc[df["Salary_INR"] <= 0, "Salary_INR"] = np.nan
df.loc[~df["Experience_Years"].between(0,47), "Experience_Years"] = np.nan
df.loc[~df["Performance_Rating"].between(1,5), "Performance_Rating"] = np.nan

# Keep records with a valid employee ID and joining date.
df["Employee_ID"] = df["Employee_ID"].astype("string").str.strip()
df = df.dropna(subset=["Employee_ID","Joining_Date"]).copy()

# Impute numeric missing values with department median, then overall median.
for col in ["Age","Salary_INR","Experience_Years","Performance_Rating"]:
    dept_median = df.groupby("Department")[col].transform("median")
    df[col] = df[col].fillna(dept_median).fillna(df[col].median())

# Impute categorical missing values with mode.
for col in ["Gender","Department","Education","Attrition","Work_Mode"]:
    mode = df[col].mode(dropna=True)
    df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")

# Apply final data types and formats.
df["Employee_ID"] = df["Employee_ID"].astype(str)
df["Age"] = df["Age"].round().astype(int)
df["Salary_INR"] = df["Salary_INR"].round().astype(int)
df["Experience_Years"] = df["Experience_Years"].round(1)
df["Performance_Rating"] = df["Performance_Rating"].round().astype(int)
df["Joining_Date"] = pd.to_datetime(df["Joining_Date"]).dt.strftime("%Y-%m-%d")
df = df.sort_values("Employee_ID").reset_index(drop=True)

# Validate the output.
assert df.isna().sum().sum() == 0
assert df.duplicated().sum() == 0
assert df["Employee_ID"].is_unique
assert df["Age"].between(18,65).all()
assert df["Salary_INR"].gt(0).all()
assert df["Performance_Rating"].between(1,5).all()

df.to_csv("hr_employee_cleaned.csv", index=False)
print("Cleaning complete. Final shape:", df.shape)
print("Missing cells after cleaning:", df.isna().sum().sum())
print("Duplicate rows after cleaning:", df.duplicated().sum())
