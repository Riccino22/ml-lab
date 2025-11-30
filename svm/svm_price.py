import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

df = pd.read_csv("svm/properties.csv")
print(df.head())

df = df.sample(frac=1).reset_index(drop=True)
X = df.drop("label", axis=1)
y = df["label"]

cols_cat = ["zone", "type"]
cols_num = [c for c in X.columns if c not in cols_cat]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), cols_num),
        ("cat", OneHotEncoder(handle_unknown='ignore'), cols_cat)
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("svm", SVC(kernel="rbf", C=1, gamma="scale"))
])


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))