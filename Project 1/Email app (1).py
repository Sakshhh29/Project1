import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.utils import resample

# Title of the app with a background color
st.markdown("<h1 style='background-color: #ADD8E6; color: blue; padding: 10px;'>Email Marketing</h1>", unsafe_allow_html=True)

# Sidebar for user inputs
st.sidebar.header('Input Features')

# Function to take user inputs
def user_input_features():
    customer_age = st.sidebar.number_input('Customer Age', min_value=18, max_value=100, value=30, step=1)
    emails_opened = st.sidebar.number_input('Emails Opened', min_value=0, max_value=20, value=5, step=1)
    emails_clicked = st.sidebar.number_input('Emails Clicked', min_value=0, max_value=20, value=3, step=1)
    purchase_history = st.sidebar.number_input('Purchase History', min_value=0, max_value=10000, value=500, step=100)
    time_spent_on_website = st.sidebar.number_input('Time Spent On Website (seconds)', min_value=0, max_value=3600, value=300, step=10)
    days_since_last_open = st.sidebar.number_input('Days Since Last Open', min_value=0, max_value=365, value=30, step=1)
    customer_engagement_score = st.sidebar.number_input('Customer Engagement Score', min_value=0, max_value=100, value=50, step=1)
    opened_previous_emails = st.sidebar.number_input('Opened Previous Emails', min_value=0, max_value=1, value=1, step=1)
    clicked_previous_emails = st.sidebar.number_input('Clicked Previous Emails', min_value=0, max_value=1, value=1, step=1)
    device_type = st.sidebar.selectbox('Device Type', ['Desktop', 'Mobile', 'Tablet'])

    # Convert categorical variables to numerical
    device_type_encoded = 0 if device_type == 'Desktop' else 1 if device_type == 'Mobile' else 2

    data = {
        'Customer_Age': customer_age,
        'Emails_Opened': emails_opened,
        'Emails_Clicked': emails_clicked,
        'Purchase_History': purchase_history,
        'Time_Spent_On_Website': time_spent_on_website,
        'Days_Since_Last_Open': days_since_last_open,
        'Customer_Engagement_Score': customer_engagement_score,
        'Opened_Previous_Emails': opened_previous_emails,
        'Clicked_Previous_Emails': clicked_previous_emails,
        'Device_Type': device_type_encoded
    }

    features = pd.DataFrame(data, index=[0])
    return features

# Load dataset
email_data = pd.read_excel('Email_Marketing.xlsx')

# Resample the data to balance classes
minority_class = email_data[email_data['Opened_Previous_Emails'] == 0]
majority_class = email_data[email_data['Opened_Previous_Emails'] == 1]

minority_resampled = resample(minority_class, n_samples=len(majority_class), replace=True, random_state=42)
df_resample = pd.concat([majority_class, minority_resampled])

# Prepare features and target variable
X_resampled = df_resample.drop(columns=['Opened_Previous_Emails']).values
y_resampled = df_resample['Opened_Previous_Emails'].values

# Scale features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(pd.DataFrame(X_resampled, columns=df_resample.drop(columns=['Opened_Previous_Emails']).columns))

# Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y_resampled)

# Get user input
input_df = user_input_features()

# Ensure the input DataFrame has the same columns as the training features
input_df = input_df.reindex(columns=df_resample.drop(columns=['Opened_Previous_Emails']).columns, fill_value=0)

# Scale the input data
input_scaled = scaler.transform(input_df)

# Make prediction
prediction = model.predict(input_scaled)
prediction_proba = model.predict_proba(input_scaled)

# Display user input parameters with a background color
st.markdown("<h3 style='background-color: #98FB98; color: green; padding: 10px;'>User Input Parameters</h3>", unsafe_allow_html=True)
st.write(input_df)

# Display prediction results with a background color
st.markdown("<h3 style='background-color: #FFD700; color: black; padding: 10px;'>Prediction</h3>", unsafe_allow_html=True)
if prediction[0] == 1:
    st.write('Email will be Opened')
else:
    st.write('Email will NOT be Opened')

# Display prediction probability
st.markdown("<h3 style='background-color: #FFD700; color: black; padding: 10px;'>Prediction Probability</h3>", unsafe_allow_html=True)
st.write(prediction_proba)
