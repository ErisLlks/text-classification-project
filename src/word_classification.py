import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report


data = pd.read_csv('../Datasets/Preprocessed_Emotion_classify_Data.csv')

# Specify text and encode labels
le = LabelEncoder()
labels = le.fit_transform(data["Emotion"])
text = data["Comment"]

# Split the data into train and test sets
texts_train, texts_test, labels_train, labels_test = train_test_split(text, labels, test_size=0.2, random_state=42)

# Convert text data into numerical features using TF-IDF
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(texts_train)
X_test = vectorizer.transform(texts_test)

# Train the XGBoost model
model = xgb.XGBClassifier(objective="multi:softmax",num_class=3)
model.fit(X_train, labels_train)

# Make predictions on the test set
predictions = model.predict(X_test)

# Evaluate the model performance
accuracy = accuracy_score(labels_test, predictions)
print("Accuracy: {:.2f}%".format(accuracy * 100))

print("Precision (Per Class):", precision_score(labels_test, predictions, average=None))
print("Recall (Per Class):", recall_score(labels_test, predictions, average=None))
print("F1 Score (Per Class):", f1_score(labels_test, predictions, average=None))

# Classify sentences
while True:
    sentence_input = input("Please enter a short sentence (or type exit to leave):  ")
    if sentence_input.lower() == 'exit':
        break
    user_input_vectorized = vectorizer.transform([sentence_input])
    predicted_label_enc = model.predict(user_input_vectorized)
    predicted_label = le.inverse_transform(predicted_label_enc)
    print(f"The input text belongs to the '{predicted_label[0]}' category.")     


   