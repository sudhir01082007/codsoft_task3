import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

data = pd.read_csv("Churn_Modelling.csv")
data = data.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
le = LabelEncoder()
data["Gender"] = le.fit_transform(data["Gender"])
data = pd.get_dummies(data, columns=["Geography"], drop_first=True)
X = data.drop("Exited", axis=1)
y = data["Exited"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)

print("Logistic Regression Accuracy :", accuracy_score(y_test, lr_pred))
print("Random Forest Accuracy       :", accuracy_score(y_test, rf_pred))
print("Gradient Boosting Accuracy   :", accuracy_score(y_test, gb_pred))
sample_data = {
    "CreditScore": 600,
    "Gender": 1,             
    "Age": 40,
    "Tenure": 3,
    "Balance": 60000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 50000,
    "Geography_Germany": 0,
    "Geography_Spain": 1
}
print("\nCustomer Details:")
for key, value in sample_data.items():
    print(key, ":", value)
sample = pd.DataFrame([sample_data])
sample = scaler.transform(sample)
result = gb.predict(sample)
print("\nPrediction Result:")
if result[0] == 1:
    print("Customer will churn")
else:
    print("Customer will stay")