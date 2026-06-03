"""
Streamlit UI for the Churn classifier hosted on SageMaker.

Reads endpoint name and region from environment variables.
boto3 picks up AWS credentials from:
  - the EC2 instance profile, OR
  - ~/.aws/credentials
"""

import json
import os

import boto3
import streamlit as st
from botocore.exceptions import ClientError, NoCredentialsError


ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "churn-endpoint")
REGION = os.environ.get("AWS_REGION", "us-east-1")


@st.cache_resource
def get_runtime_client():
    return boto3.client("sagemaker-runtime", region_name=REGION)


def invoke_endpoint(features: list[float]) -> dict:
    runtime = get_runtime_client()
    payload = {"instances": [features]}
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    return json.loads(response["Body"].read().decode("utf-8"))


st.title("Customer Churn Classifier")
st.write("Enter the customer information below to predict churn via SageMaker.")

# 1. Setup User Inputs
age = st.number_input("Age", min_value=0, max_value=100, value=30)
gender = st.radio("Gender", ["Female", "Male"])

tenure = st.number_input("Tenure", min_value=0, max_value=100, value=12)
usage_frequency = st.number_input("Usage Frequency", min_value=0, max_value=100, value=20)
support_calls = st.number_input("Support Calls", min_value=0, max_value=50, value=1)
payment_delay = st.number_input("Payment Delay", min_value=0, max_value=60, value=5)

subscription_type = st.radio("Subscription Type", ["Basic", "Premium", "Standard"])
contract_length = st.radio("Contract Length", ["Annual", "Monthly", "Quarterly"])

total_spend = st.number_input("Total Spend", min_value=0.0, max_value=1000000000.0, value=500.0)
last_interaction = st.number_input("Last Interaction", min_value=0, max_value=100, value=10)


if st.button("Predict", type="primary"):
    # 2. Manual one-hot encoding
    gender_male = 1 if gender == "Male" else 0

    subscription_type_premium = 1 if subscription_type == "Premium" else 0
    subscription_type_standard = 1 if subscription_type == "Standard" else 0

    contract_length_monthly = 1 if contract_length == "Monthly" else 0
    contract_length_quarterly = 1 if contract_length == "Quarterly" else 0

    # 3. Feature order must match inference.py FEATURE_NAMES
    features = [
        age,
        tenure,
        usage_frequency,
        support_calls,
        payment_delay,
        total_spend,
        last_interaction,
        gender_male,
        subscription_type_premium,
        subscription_type_standard,
        contract_length_monthly,
        contract_length_quarterly
    ]

    try:
        result = invoke_endpoint(features)
    except NoCredentialsError:
        st.error(
            "No AWS credentials found. If running on EC2, attach LabInstanceProfile. "
            "If running locally, configure ~/.aws/credentials."
        )
    except ClientError as e:
        st.error(f"AWS error: {e.response['Error'].get('Message', str(e))}")
    else:
        label = result["labels"][0]
        probs = result["probabilities"][0]

        st.success(f"Churn Prediction: **{label}**")
        st.write("Class probabilities:")
        st.bar_chart({"probability": probs})