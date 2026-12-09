
import torch
from data_preprocessing import X_wide_train
from model import WideAndDeep
import joblib
import torch
import joblib
import pandas as pd

# Import the trained model and required data preprocessing variables
from model import WideAndDeep
from data_preprocessing import num_attribute, cat_attribute

# Get the number of input features used during model training
n_features = X_wide_train.shape[1]


model = WideAndDeep(n_features)
model.load_state_dict(torch.load("wide_and_deep.pth", weights_only=True))
model.eval()

# Load the saved preprocessing pipeline
preprocessing = joblib.load("preprocessing_pipeline.pkl")

preprocessing = joblib.load("preprocessing_pipeline.pkl")

# Function to predict the final grade (G3) of a new student
def predict_student(model, new_student_data):
    model.eval()

    prepared_data = preprocessing.transform(new_student_data)

    if hasattr(prepared_data, "toarray"):
        prepared_data = prepared_data.toarray()

    X_wide = torch.tensor(prepared_data, dtype=torch.float32)
    X_deep = X_wide.clone()

    with torch.no_grad():
        prediction = model(X_wide, X_deep)

    return prediction.item()


# Function to collect information about a new student from the user
def get_student_data():
    student_data = {}

    for feature in num_attribute:
        student_data[feature] = float(input(f"Enter {feature}: "))

    for feature in cat_attribute:
        student_data[feature] = input(f"Enter {feature}: ")

    return pd.DataFrame([student_data])


# Main program execution starts here
if __name__ == "__main__":
    
    new_student = get_student_data()

    predicted_score = predict_student(model, new_student)

    print(f"Predicted G3 score: {predicted_score:.2f}")
