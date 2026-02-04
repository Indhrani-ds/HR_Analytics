import pandas as pd

# Load dataset
df = pd.read_csv("HR_Analytics.csv")

# View data
print(df.head())
print(df.shape)
print(df.columns)
print(df["Attrition"].value_counts())
attrition_job = df.groupby("JobRole")["Attrition"].value_counts()
print(attrition_job)
print(df.isnull().sum())
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
sns.countplot(x="JobSatisfaction", hue="Attrition", data=df)
plt.title("Job Satisfaction vs Attrition")
plt.show()
from sklearn.model_selection import train_test_split

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
importance = pd.Series(model.coef_[0], index=X.columns)
print(importance.sort_values(ascending=False).head(10))
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
