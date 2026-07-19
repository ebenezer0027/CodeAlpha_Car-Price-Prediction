import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===========================================
# Project Paths
# ===========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

dataset_path = os.path.join(BASE_DIR, "dataset", "car data.csv")
graph_folder = os.path.join(BASE_DIR, "graphs")

os.makedirs(graph_folder, exist_ok=True)

# ===========================================
# Load Dataset
# ===========================================

data = pd.read_csv(dataset_path)

if "Car_Name" in data.columns:
    data.drop("Car_Name", axis=1, inplace=True)

# ===========================================
# Correlation Heatmap
# ===========================================

temp = pd.get_dummies(data, drop_first=True)

plt.figure(figsize=(10,8))
sns.heatmap(temp.corr(), cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.savefig(os.path.join(graph_folder, "Correlation_Heatmap.png"),
            dpi=300,
            bbox_inches="tight")

plt.show()
plt.close()

# ===========================================
# Selling Price Distribution
# ===========================================

plt.figure(figsize=(8,6))

plt.hist(
    data["Selling_Price"],
    bins=20,
    edgecolor="black"
)

plt.title("Selling Price Distribution")
plt.xlabel("Selling Price")
plt.ylabel("Number of Cars")

plt.savefig(os.path.join(graph_folder,
                         "Selling_Price_Distribution.png"),
            dpi=300,
            bbox_inches="tight")

plt.show()
plt.close()

# ===========================================
# Encode Dataset
# ===========================================

data = pd.get_dummies(data, drop_first=True)

X = data.drop("Selling_Price", axis=1)
y = data["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ===========================================
# Train Model
# ===========================================

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n========== MODEL PERFORMANCE ==========")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2  :", r2_score(y_test, y_pred))

# ===========================================
# Actual vs Predicted
# ===========================================

plt.figure(figsize=(8,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Car Prices")

plt.grid(True)

plt.savefig(os.path.join(graph_folder,
                         "Actual_vs_Predicted.png"),
            dpi=300,
            bbox_inches="tight")

plt.show()
plt.close()

# ===========================================
# Feature Importance
# ===========================================

importance = pd.Series(model.coef_, index=X.columns)

plt.figure(figsize=(10,6))

importance.sort_values().plot(kind="barh")

plt.title("Feature Importance")
plt.xlabel("Coefficient")

plt.grid(True)

plt.savefig(os.path.join(graph_folder,
                         "Feature_Importance.png"),
            dpi=300,
            bbox_inches="tight")

plt.show()
plt.close()

# ===========================================
# Residual Plot
# ===========================================

residual = y_test - y_pred

plt.figure(figsize=(8,6))

plt.scatter(y_pred, residual)

plt.axhline(y=0, color="red", linestyle="--")

plt.xlabel("Predicted Selling Price")
plt.ylabel("Residual Error")
plt.title("Residual Plot")

plt.grid(True)

plt.savefig(os.path.join(graph_folder,
                         "Residual_Plot.png"),
            dpi=300,
            bbox_inches="tight")

plt.show()
plt.close()

print("\n======================================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("======================================")
print("Graphs saved in:", graph_folder)