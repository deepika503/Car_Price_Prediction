import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

# load data
print("Loading Dataset")
df = pd.read_csv("Cars_data.csv")
print(df.head())

#Check missing values
print("\nMissing Values")
print(df.isnull().sum())
df = df.dropna()

#Encode Categorical data
categorical_columns=[
    "Brand",
    "Fuel",
    "Transmission",
    "Owner"
]
label_encoders = {}

for col in categorical_columns:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])

    label_encoders[col] = encoder
print("\nCategorical Encoding Completed")

#Features and Target
x=df.drop("Price", axis=1)
y=df["Price"]

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.20,
    random_state=42,
)
print("\nTraining samples:", len(x_train))
print("Testing samples:", len(x_test))

# train model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(x_train, y_train)
print("\nTraining completed")


#Prediction
y_pred = model.predict(x_test)

#Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

#Save Model and Encoder
with open("car_price_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("\nModel Saved : car_price_model.pkl")

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)
print("\nLabel Encoders Saved : label_encoders.pkl")

#Feature Importance
importance = pd.DataFrame({
    "Feature" : x.columns,
    "Importance" : model.feature_importances_
})
importance = importance.sort_values(by="Importance" , ascending=False)
print("\nFeature Importance")
print(importance)

print("\n Training Completed Successfully")