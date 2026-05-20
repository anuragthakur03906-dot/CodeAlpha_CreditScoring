# Import Libraries
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# Load Dataset
data = pd.read_csv("dataset/credit_data.csv")

print("\nFirst 5 Rows of Dataset:\n")
print(data.head())

# Remove unnecessary column if exists
if "Unnamed: 0" in data.columns:
    data.drop("Unnamed: 0", axis=1, inplace=True)

# Fill Missing Values
data.fillna("unknown", inplace=True)

# Handle categorical columns
label_encoders = {}

categorical_columns = data.select_dtypes(include=["object", "string"]).columns

for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    label_encoders[column] = le

# Features and Target
X = data.drop("Risk", axis=1)
y = data["Risk"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = LogisticRegression(max_iter=5000)

# Train Model
model.fit(X_train, y_train)

# Prediction on Test Data
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

# ROC-AUC Score
roc_auc = roc_auc_score(y_test, y_pred)

print(f"\nROC-AUC Score: {roc_auc:.2f}")

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save Model
joblib.dump(model, "model/credit_model.pkl")

print("\nModel Saved Successfully!")

# -------------------------------------
# CREDIT RISK PREDICTION SYSTEM
# -------------------------------------

# Load Saved Model
loaded_model = joblib.load("model/credit_model.pkl")

print("\n===== Credit Risk Prediction System =====")

# User Inputs
age = int(input("Enter Age: "))

sex = input("Enter Sex (male/female): ").lower()

job = int(input("Enter Job Type (0-3): "))

housing = input("Enter Housing (own/rent/free): ").lower()

saving_accounts = input(
    "Enter Saving Accounts (little/moderate/rich/quite rich/unknown): "
).lower()

checking_account = input(
    "Enter Checking Account (little/moderate/rich/unknown): "
).lower()

credit_amount = int(input("Enter Credit Amount: "))

duration = int(input("Enter Loan Duration (months): "))

purpose = input(
    "Enter Purpose (car/radio-tv/education/furniture/equipment/business): "
).lower()

# Error Handling for Invalid Inputs
try:
    sex_encoded = label_encoders["Sex"].transform([sex])[0]

    housing_encoded = label_encoders["Housing"].transform([housing])[0]

    saving_encoded = label_encoders["Saving accounts"].transform(
        [saving_accounts]
    )[0]

    checking_encoded = label_encoders["Checking account"].transform(
        [checking_account]
    )[0]

    purpose_encoded = label_encoders["Purpose"].transform([purpose])[0]

except ValueError:
    print("\nInvalid input entered!")
    print("Please enter valid category names only.")
    exit()

# Create User DataFrame
user_data = pd.DataFrame([[
    age,
    sex_encoded,
    job,
    housing_encoded,
    saving_encoded,
    checking_encoded,
    credit_amount,
    duration,
    purpose_encoded
]], columns=[
    "Age",
    "Sex",
    "Job",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Credit amount",
    "Duration",
    "Purpose"
])

# Predict Credit Risk
prediction = loaded_model.predict(user_data)

# Final Result
if prediction[0] == 1:
    print("\nLow Credit Risk")

else:
    print("\nHigh Credit Risk")