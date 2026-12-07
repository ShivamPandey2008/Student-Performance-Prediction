from data import X, y
import joblib
import torch
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# We created numerical attribute or feature list.
num_attribute = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel', 
                'freetime', 'goout', 'Dalc', 'Walc', 'health', 'absences']

# We created categorical attribute or feature list.
cat_attribute = ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 
                'Fjob', 'reason', 'guardian', 'schoolsup', 'famsup', 'paid', 
                'activities', 'nursery', 'higher', 'internet', 'romantic']

# We use Standard Scaler to scale the data and OneHotEncoder to convert the categorical feature to (0/1).
num_pipeline = make_pipeline(StandardScaler())
cat_pipeline = make_pipeline(OneHotEncoder(handle_unknown="ignore"))


# It applies different preprcessing to coloumns of dataset and then combine's them to one output matrix.
preprocessing = ColumnTransformer([
    ("num", num_pipeline, num_attribute),
    ("cat", cat_pipeline ,cat_attribute)
])

# This line checks whether any column names in your num_attribute and cat_attribute lists are missing from your dataset X
# print(set(num_attribute + cat_attribute) - set(X.columns))

# It is used to split data 
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, 
                                                    test_size=0.15, 
                                                    random_state=42)
# It is used to split data
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    train_size=0.85,
    random_state=42
)


# Fit preprocessing ONLY on training data
X_train_prepared = preprocessing.fit_transform(X_train)

# Apply the same preprocessing to validation and test data
X_val_prepared = preprocessing.transform(X_val)
X_test_prepared = preprocessing.transform(X_test)


# Convert data to tensor after checking whether the processed data given is dense or sparse matric if dense leave else convert to
# dense by using toarray because pytorch do not work well with sparse matrix
# we create data for wide and deep branch both
X_wide_train = torch.tensor(X_train_prepared.toarray() if hasattr(X_train_prepared, "toarray") else X_train_prepared, dtype=torch.float32)
X_deep_train = X_wide_train.clone()

# Similar but validation data
X_wide_val = torch.tensor(X_val_prepared.toarray() if hasattr(X_val_prepared, "toarray") else X_val_prepared, dtype=torch.float32)
X_deep_val = X_wide_val.clone()

# Similar but tests data
X_wide_test = torch.tensor(X_test_prepared.toarray() if hasattr(X_test_prepared, "toarray") else X_test_prepared, dtype=torch.float32)
X_deep_test = X_wide_test.clone()

# These are target we convert the data to from 1D to 2D by using (-1,1).
y_train_tensor = torch.tensor(y_train.to_numpy().reshape(-1, 1), dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.to_numpy().reshape(-1, 1), dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.to_numpy().reshape(-1, 1), dtype=torch.float32)


# This code saves your fitted preprocessing pipeline into a file 
# so you can reuse it later without fitting the preprocessing steps again.
joblib.dump(preprocessing, "preprocessing_pipeline.pkl")
print("Preprocessing pipeline saved.")

