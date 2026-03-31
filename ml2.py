# STEP 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# STEP 2: Load Dataset
data = pd.read_csv("tickets.csv")

# STEP 3: Split data
X = data['text']
y = data['category']

# STEP 4: Convert text to numbers
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# STEP 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2)

# STEP 6: Train Model
model = MultinomialNB()
model.fit(X_train, y_train)

# STEP 7: Predict
y_pred = model.predict(X_test)

# STEP 8: Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# STEP 9: Test with new input
new_ticket = ["My phone is not working"]
new_vector = vectorizer.transform(new_ticket)
prediction = model.predict(new_vector)

print("Predicted Category:", prediction[0])
def get_priority(category):
    if category == "Complaint":
        return "High"
    elif category == "Request":
        return "Medium"
    else:
        return "Low"

print("Priority:", get_priority(prediction[0]))