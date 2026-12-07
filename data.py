
from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np

# 1. Fetch dataset
student_performance = fetch_ucirepo(id=320)

X = student_performance.data.features.copy()
y = student_performance.data.targets[["G3"]].copy()

# 2. Combine data for analysis
data = pd.concat([X, y], axis=1)

# 3. Dataset information
print("Dataset shape:", data.shape)

print("\nColumn names:")
print(data.columns.tolist())

print("\nData types:")
print(data.dtypes)

print("\nDataset information:")
data.info()

# 4. Missing values
print("\nMissing values per column:")
print(data.isnull().sum())

print("\nTotal missing values:", data.isnull().sum().sum())

# 5. Duplicate rows
print("\nDuplicate rows:", data.duplicated().sum())

# 6. Identify numerical and categorical columns
numerical_cols = data.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = data.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical columns:")
print(numerical_cols)

print("\nCategorical columns:")
print(categorical_cols)

# 7. Descriptive statistics
print("\nNumerical statistics:")
print(data[numerical_cols].describe())

print("\nCategorical statistics:")
print(data[categorical_cols].describe())

# 8. Correlation between numerical columns
correlation_matrix = data[numerical_cols].corr()

print("\nCorrelation matrix:")
print(correlation_matrix.round(2))

# 9. Correlation of each numerical column with G3
if "G3" in correlation_matrix.columns:
    print("\nCorrelation with G3:")
    print(
        correlation_matrix["G3"]
        .drop("G3")
        .sort_values(ascending=False)
        .round(3)
    )

# 10. Save correlation matrix
correlation_matrix.to_csv("correlation_matrix.csv")
