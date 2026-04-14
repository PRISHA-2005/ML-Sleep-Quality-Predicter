import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
print("Files in folder:", os.listdir())
data = pd.read_csv("sleep.csv")
print("\nBefore Processing")
print(data.head())
data['Sleep Disorder'] = data['Sleep Disorder'].fillna('None')
data = data.drop(['Person ID','Occupation','Blood Pressure'], axis=1)
le = LabelEncoder()
data['Gender'] = le.fit_transform(data['Gender'])
data['BMI Category'] = le.fit_transform(data['BMI Category'])
data['Sleep Disorder'] = le.fit_transform(data['Sleep Disorder'])
print("\nAfter Encoding")
print(data.head())
X = data.drop("Quality of Sleep", axis=1)
y = data["Quality of Sleep"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier()
model.fit(X_train, y_train)
joblib.dump(model, "sleep_model.pkl")
print("\n Model Saved Successfully as sleep_model.pkl")
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("\nModel Accuracy:", accuracy)
plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()
importance = model.feature_importances_
features = X.columns
plt.figure(figsize=(10,6))
sns.barplot(x=importance, y=features)
plt.title("Feature Importance")
plt.show()
print("\nEnter Your Details")
gender = int(input("Gender (0 Female, 1 Male): "))
age = int(input("Age: "))
sleep_duration = float(input("Sleep Duration: "))
physical = int(input("Physical Activity Level: "))
stress = int(input("Stress Level: "))
bmi = int(input("BMI Category (0 Normal, 1 Overweight, 2 Obese): "))
heart = int(input("Heart Rate: "))
steps = int(input("Daily Steps: "))
disorder = int(input("Sleep Disorder (0 None,1 Insomnia,2 Sleep Apnea): "))

user_data = pd.DataFrame({
    'Gender':[gender],
    'Age':[age],
    'Sleep Duration':[sleep_duration],
    'Physical Activity Level':[physical],
    'Stress Level':[stress],
    'BMI Category':[bmi],
    'Heart Rate':[heart],
    'Daily Steps':[steps],
    'Sleep Disorder':[disorder]
})
prediction = model.predict(user_data)
print("\nPredicted Sleep Quality:", prediction[0])
sleep_score = prediction[0] * 10
print("Sleep Score:", sleep_score)

if sleep_score >= 80:
    print("Excellent Sleep 😴")
    print("Keep maintaining your routine")

elif sleep_score >= 60:
    print("Good Sleep 🙂")
    print("Try sleeping 30 minutes earlier")

elif sleep_score >= 40:
    print("Poor Sleep 😐")
    print("Reduce stress and increase physical activity")

else:
    print("Very Poor Sleep 😞")
    print("Consult doctor and improve sleep habits")