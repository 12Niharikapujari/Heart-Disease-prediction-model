import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from PIL import Image
import streamlit as st

heart_df = pd.read_csv('heart_disease_data.csv')
print("Heart Disease Data (First 5 Rows):")
print(heart_df.head())

shape = heart_df.shape
print("Dataset shape:", shape)


null = heart_df.isna().sum()
print("Missing values in each column:\n", null)

heart_df.info()
print("Statistical Summary:\n", heart_df.describe())

print("Heart Disease Data (First 5 Rows):")
print(heart_df.head())

print(heart_df['target'].value_counts())


X = heart_df.drop('target', axis=1)
Y = heart_df['target']
print(X)
print(Y)


X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42 )

print(X_train.shape)
print(X_test.shape)


# training model using logistic regression

model = LogisticRegression()
model.fit(X_train, Y_train)

# accuracy on training data

train_Y_pred = model.predict(X_train)
print("Accuracy on training data:", accuracy_score(train_Y_pred, Y_train))


# print(train_Y_pred)

# accuracy on test data

train_Y_pred = model.predict(X_test)
print("Accuracy on test data:", accuracy_score(train_Y_pred, Y_test))


input_data = (40,1,3,140,199,0,1,178,1,1.4,2,0,3)
np_df = np.asarray(input_data)
reshaped_df = np_df.reshape(1, -1)
prediction = model.predict(reshaped_df)
print("Prediction for input data:", prediction)

if prediction[0] == 0:
    print("The person does not have a heart disease")

else:
    print("The person has heart disease")


# website

st.title("Heart Disease Prediction model")
input_text = st.text_input("provide comma separated values")
sprted_input = input_text.split(',')
img = Image.open('heart.jpg')
st.image(img, width=200)

try:
    np_df = np.asarray(sprted_input, dtype=float)
    reshaped_df = np_df.reshape(1, -1)
    prediction = model.predict(reshaped_df)
    if prediction[0] == 0:
        st.write("The person does not have a heart disease")

    else:
        st.write("The person has heart disease")


except ValueError:
    st.write("Invalid values Try again")



