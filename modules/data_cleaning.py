# import pandas as pd

# def clean_data(df):
#     report = {}

#     # Missing values
#     report['missing_before'] = df.isnull().sum().sum()
#     df = df.dropna()
#     report['missing_after'] = df.isnull().sum().sum()

#     # Duplicates
#     report['duplicates_before'] = df.duplicated().sum()
#     df = df.drop_duplicates()
#     report['duplicates_after'] = df.duplicated().sum()

#     return df, report


# updated code for better readability and structure
# def clean_data(df):

#     missing_before = df.isnull().sum().sum()
#     duplicates_before = df.duplicated().sum()

#     # Cleaning
#     df = df.drop_duplicates()
#     df = df.fillna(method='ffill')

#     missing_after = df.isnull().sum().sum()
#     duplicates_after = df.duplicated().sum()

#     # ✅ FIXED REPORT
#     report = {
#         "missing_before": int(missing_before),
#         "missing_after": int(missing_after),
#         "duplicates_before": int(duplicates_before),
#         "duplicates_after": int(duplicates_after)
#     }

#     return df, report

# new code
# def clean_data(df):

#     missing_before = df.isnull().sum().sum()
#     duplicates_before = df.duplicated().sum()

#     # Cleaning
#     df = df.drop_duplicates()
#     df = df.ffill()   # ✅ updated

#     # Fix data types (IMPORTANT)
#     df = df.convert_dtypes()

#     missing_after = df.isnull().sum().sum()
#     duplicates_after = df.duplicated().sum()

#     report = {
#         "missing_before": int(missing_before),
#         "missing_after": int(missing_after),
#         "duplicates_before": int(duplicates_before),
#         "duplicates_after": int(duplicates_after)
#     }

#     return df, report

# demo code
# def clean_data(df):

#     missing_before = df.isnull().sum().sum()
#     duplicates_before = df.duplicated().sum()

#     # Cleaning
#     df = df.drop_duplicates()
#     df = df.ffill()

#     # Fix object columns
#     for col in df.select_dtypes(include=['object']).columns:
#         df[col] = df[col].astype(str)

#     df = df.convert_dtypes()

#     missing_after = df.isnull().sum().sum()
#     duplicates_after = df.duplicated().sum()

#     report = {
#         "missing_before": int(missing_before),
#         "missing_after": int(missing_after),
#         "duplicates_before": int(duplicates_before),
#         "duplicates_after": int(duplicates_after)
#     }

#     return df, report

# final code for data cleaning with better handling of object columns and data types
# import pandas as pd

# def clean_data(df):

#     # -------------------------------
#     # 📊 Initial Report
#     # -------------------------------
#     missing_before = df.isnull().sum().sum()
#     duplicates_before = df.duplicated().sum()

#     # -------------------------------
#     # 🧹 Column Name Cleaning
#     # -------------------------------
#     df.columns = df.columns.str.strip().str.lower()

#     # Fix common typo
#     df = df.rename(columns={
#         "purches_amount": "purchase_amount"
#     })

#     # -------------------------------
#     # 🧹 Handle Missing Values
#     # -------------------------------
#     df = df.ffill()

#     missing_after = df.isnull().sum().sum()

#     # -------------------------------
#     # 🧹 Remove Duplicates
#     # -------------------------------
#     df = df.drop_duplicates()

#     duplicates_after = df.duplicated().sum()

#     # -------------------------------
#     # 🧹 Fix Data Types
#     # -------------------------------
#     for col in df.columns:
#         if df[col].dtype == "object":
#             df[col] = df[col].astype(str)

#     # -------------------------------
#     # 📊 Final Report
#     # -------------------------------
#     report = {
#         "missing_before": int(missing_before),
#         "missing_after": int(missing_after),
#         "duplicates_before": int(duplicates_before),
#         "duplicates_after": int(duplicates_after)
#     }

#     return df, report

# this is profesnal level code for data cleaning with comprehensive handling of common issues and detailed reporting

# import pandas as pd

# def clean_data(df):

#     report = {}

#     # Missing values before
#     missing_before = df.isnull().sum().sum()

#     # Fill missing values
#     df = df.ffill()

#     # Missing after
#     missing_after = df.isnull().sum().sum()

#     # Duplicates before
#     duplicates_before = df.duplicated().sum()

#     # Remove duplicates
#     df = df.drop_duplicates()

#     # Duplicates after
#     duplicates_after = df.duplicated().sum()

#     # Fix data types safely
#     for col in df.columns:
#         try:
#             df[col] = pd.to_numeric(df[col])
#         except:
#             df[col] = df[col].astype(str)

#     # Report
#     report = {
#         "missing_before": int(missing_before),
#         "missing_after": int(missing_after),
#         "duplicates_before": int(duplicates_before),
#         "duplicates_after": int(duplicates_after)
#     }

#     return df, report

# new code for data cleaning with better error handling and more robust type conversion
# import pandas as pd
# import numpy as np

# def clean_data(df):

#     df = df.copy()
#     report = {}

#     # -------------------------------
#     # 📊 BEFORE METRICS
#     # -------------------------------
#     missing_before = df.isnull().sum().sum()
#     duplicates_before = df.duplicated().sum()

#     # -------------------------------
#     # 🧹 REMOVE DUPLICATES
#     # -------------------------------
#     df = df.drop_duplicates()

#     # -------------------------------
#     # 🧠 SMART COLUMN-WISE CLEANING
#     # -------------------------------
#     for col in df.columns:

#         # Normalize column name
#         col_lower = col.lower()

#         # -------------------------------
#         # 📅 DATE COLUMNS
#         # -------------------------------
#         if "date" in col_lower or "time" in col_lower:
#             df[col] = pd.to_datetime(df[col], errors='coerce')
#             continue

#         # -------------------------------
#         # 🔢 NUMERIC COLUMNS
#         # -------------------------------
#         if pd.api.types.is_numeric_dtype(df[col]):

#             # Replace infinite values
#             df[col] = df[col].replace([np.inf, -np.inf], np.nan)

#             # Fill missing with median (robust)
#             median_value = df[col].median()
#             df[col] = df[col].fillna(median_value)

#             continue

#         # -------------------------------
#         # 📝 CATEGORICAL / TEXT COLUMNS
#         # -------------------------------
#         else:
#             df[col] = df[col].astype(str)

#             # Clean spaces
#             df[col] = df[col].str.strip()

#             # Replace empty strings with NaN
#             df[col] = df[col].replace(["", "nan", "None"], np.nan)

#             # Fill missing with mode
#             if df[col].mode().empty:
#                 df[col] = df[col].fillna("Unknown")
#             else:
#                 df[col] = df[col].fillna(df[col].mode()[0])

#     # -------------------------------
#     # 📊 AFTER METRICS
#     # -------------------------------
#     missing_after = df.isnull().sum().sum()
#     duplicates_after = df.duplicated().sum()

#     # -------------------------------
#     # 📈 DATA QUALITY SCORE
#     # -------------------------------
#     total_cells = df.shape[0] * df.shape[1]
#     missing_ratio = missing_after / total_cells

#     quality_score = round((1 - missing_ratio) * 100, 2)

#     # -------------------------------
#     # 📋 REPORT
#     # -------------------------------
#     report = {
#         "missing_before": int(missing_before),
#         "missing_after": int(missing_after),
#         "duplicates_before": int(duplicates_before),
#         "duplicates_after": int(duplicates_after),
#         "data_quality_score": f"{quality_score}%"
#     }

#     return df, report

# more improved code for data cleaning with enhanced handling of edge cases and better reporting


# better code for data cleaning with enhanced handling of edge cases and better reporting

import pandas as pd

def clean_data(df, remove_duplicates=True):
    # Make a copy (important to avoid modifying original data)
    df = df.copy()

    # -------------------------------
    # 📊 Initial Report
    # -------------------------------
    missing_before = df.isnull().sum().sum()
    duplicates_before = df.duplicated().sum()

    # -------------------------------
    # 🧹 Clean Column Names
    # -------------------------------
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    # -------------------------------
    # 🔁 Remove Duplicates (optional)
    # -------------------------------
    if remove_duplicates:
        df = df.drop_duplicates()

    # -------------------------------
    # 🧠 Smart Missing Value Handling
    # -------------------------------
    # -------------------------------
    for col in df.columns:

        # 🧾 Object / Categorical Columns
        if df[col].dtype == "object":

            # 🚫 DO NOT guess identity columns
            if col in ["gender", "name"]:
                df[col] = df[col].fillna("Unknown")

            else:
                try:
                    df[col] = df[col].fillna(df[col].mode()[0])
                except:
                    df[col] = df[col].fillna("Unknown")

        # 🔢 Numeric Columns
        else:
            df[col] = df[col].fillna(df[col].median())

    # -------------------------------
    # 🚻 Fix Invalid Gender Values
    # -------------------------------
    if "gender" in df.columns:
        valid_genders = ["Male", "Female"]

        df["gender"] = df["gender"].apply(
            lambda x: x if x in valid_genders else "Unknown"
        )

    # -------------------------------
    # 📅 Convert Date Columns
    # -------------------------------
    for col in df.columns:
        if "date" in col:
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
            except:
                pass

    # -------------------------------
    # 🔤 Fix Text Formatting
    # -------------------------------
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # -------------------------------
    # 📊 Final Report
    # -------------------------------
    missing_after = df.isnull().sum().sum()
    duplicates_after = df.duplicated().sum()

    report = {
        "missing_before": int(missing_before),
        "missing_after": int(missing_after),
        "duplicates_before": int(duplicates_before),
        "duplicates_after": int(duplicates_after)
    }

    return df, report