import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# --------------------------------------------
# Create Support Ticket Dataset
# --------------------------------------------

data = {
    "ticket": [
        "My payment was deducted but order not confirmed",
        "App crashes when I open it",
        "Need refund for cancelled order",
        "Cannot login to my account",
        "Delivery is delayed by 5 days",
        "Password reset email not received",
        "App is running very slow",
        "Received damaged product",
        "Unable to update profile details",
        "Order tracking not working",
        "Payment failed but amount debited",
        "System error while placing order",
        "Wrong item delivered",
        "App freezes frequently",
        "Requesting invoice for my purchase"
    ],
    "category": [
        "Billing",
        "Technical",
        "Billing",
        "Technical",
        "Delivery",
        "Technical",
        "Technical",
        "Delivery",
        "Technical",
        "Delivery",
        "Billing",
        "Technical",
        "Delivery",
        "Technical",
        "Billing"
    ]
}

df = pd.DataFrame(data)

print("Dataset Preview:")
print(df.head())

# --------------------------------------------
# Convert Text to Numerical Features
# --------------------------------------------

vectorizer = TfidfVectorizer(stop_words='english')

X = vectorizer.fit_transform(df['ticket'])
y = df['category']

# --------------------------------------------
# Train Test Split
# --------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# --------------------------------------------
# Train Model
# --------------------------------------------

model = LogisticRegression()
model.fit(X_train, y_train)

# --------------------------------------------
# Evaluate Model
# --------------------------------------------

predictions = model.predict(X_test)

print("\nModel Evaluation Results")
print("------------------------")
print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# --------------------------------------------
# Priority Assignment
# --------------------------------------------

def assign_priority(text):

    high_keywords = ["refund", "payment", "deducted", "failed", "crashes"]
    medium_keywords = ["delayed", "damaged", "wrong", "slow"]

    text = text.lower()

    if any(word in text for word in high_keywords):
        return "High"
    elif any(word in text for word in medium_keywords):
        return "Medium"
    else:
        return "Low"


df["priority"] = df["ticket"].apply(assign_priority)

print("\nTickets with Priority:")
print(df[["ticket", "category", "priority"]].head())

# --------------------------------------------
# Test New Ticket
# --------------------------------------------

new_ticket = ["Payment deducted twice and app crashed"]

new_vector = vectorizer.transform(new_ticket)

predicted_category = model.predict(new_vector)

print("\nNew Ticket Prediction")
print("---------------------")
print("Ticket:", new_ticket[0])
print("Predicted Category:", predicted_category[0])
print("Priority:", assign_priority(new_ticket[0]))

# --------------------------------------------
# Business Insights
# --------------------------------------------

print("\nBusiness Insights:")
print("- Technical issues are most common.")
print("- Billing problems require urgent attention.")
print("- Automated classification reduces manual workload.")
print("- Priority tagging improves response time.")
