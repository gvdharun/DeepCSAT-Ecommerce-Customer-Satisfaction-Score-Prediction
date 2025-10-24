import streamlit as st
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Streamlit UI
st.title("DeepCSAT – Ecommerce Customer Satisfaction Score Prediction")

# Define feature options for one-hot encoding
cat_features = {
    'channel_name': ['Outcall', 'Inbound', 'Email'],
    'category': [
        'Product Queries', 'Order Related', 'Returns', 'Cancellation',
        'Shopzilla Related', 'Payments related', 'Refund Related',
        'Feedback', 'Offers & Cashback', 'Onboarding related', 'Others',
        'App/website'],
    'sub_category': [
        'Reverse Pickup Enquiry', 'Return request', 'Order status enquiry', 'Delayed', 'Installation/demo',
        'Fraudulent User', 'Service Centres Related', 'General Enquiry'],
    'tenure_bucket': ['On Job Training', '>90', '0-30', '31-60', '61-90'],
    'agent_shift': ['Morning', 'Evening', 'Split', 'Afternoon', 'Night'],
    'Issue_Reported_DayOfWeek': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
    'is_Weekend': [0, 1]
}

# Streamlit UI for inputs
channel_name = st.selectbox('Channel Name', options=cat_features['channel_name'])
category = st.selectbox('Category', options=cat_features['category'])
sub_category = st.selectbox('Sub Category', options=cat_features['sub_category'])
tenure_bucket = st.selectbox('Tenure Bucket', options=cat_features['tenure_bucket'])
agent_shift = st.selectbox('Agent Shift', options=cat_features['agent_shift'])
interaction_duration_Min = st.number_input('Interaction Duration (minutes)', min_value=0, max_value=1000, value=10)
issue_reported_Hour = st.number_input('Issue Reported Hour', min_value=0, max_value=23, value=12)
Issue_Reported_DayOfWeek = st.selectbox('Issue Reported Day of Week', options=cat_features['Issue_Reported_DayOfWeek'])
sentiment_compound = st.number_input('Sentiment Compound', min_value=-1.0, max_value=1.0, value=0.0)
is_Weekend = st.selectbox('Is Weekend', options=cat_features['is_Weekend'])

# Prepare input for preprocessing
input_dict = {
    'channel_name': [channel_name],
    'category': [category],
    'sub_category': [sub_category],
    'tenure_bucket': [tenure_bucket],
    'agent_shift': [agent_shift],
    'interaction_duration_Min': [interaction_duration_Min],
    'issue_reported_Hour': [issue_reported_Hour],
    'Issue_Reported_DayOfWeek': [Issue_Reported_DayOfWeek],
    'sentiment_compound': [sentiment_compound],
    'is_Weekend': [is_Weekend]
}
new_data = pd.DataFrame(input_dict)

# One-hot encode categorical features (without loading encoder)
ohe = OneHotEncoder(categories=[cat_features[c] for c in [
    'channel_name', 'category', 'sub_category', 'tenure_bucket',
    'agent_shift', 'Issue_Reported_DayOfWeek', 'is_Weekend']],
    handle_unknown='ignore', sparse=False)
cat_input = new_data[['channel_name', 'category', 'sub_category', 'tenure_bucket',
                      'agent_shift', 'Issue_Reported_DayOfWeek', 'is_Weekend']]
cat_ohe = ohe.fit_transform(cat_input)

# Standard scale numerical features (without loading scaler)
scaler = StandardScaler()
num_input = new_data[['interaction_duration_Min', 'issue_reported_Hour', 'sentiment_compound']]
num_scaled = scaler.fit_transform(num_input)

# Concatenate processed features
X_processed = np.concatenate([cat_ohe, num_scaled], axis=1)

# Load the trained model
model = joblib.load('model/best_xgb_model.pkl')

# Prediction
if st.button('Predict CSAT Category'):
    prediction = model.predict(X_processed)
    st.success(f'Predicted CSAT Category: {prediction[0]}')
