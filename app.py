import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("model.pkl")

st.set_page_config(page_title="Heart Failure Prediction")

st.title("Heart Failure Prediction Using Machine Learning")

st.write(
    "Upload a CSV file containing patient details to predict the presence of heart disease."
)

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(data)

    try:
        # Encode categorical columns
        data_encoded = pd.get_dummies(data)

        # Match training features
        model_features = model.feature_names_in_

        # Add any missing columns
        for col in model_features:
            if col not in data_encoded.columns:
                data_encoded[col] = 0

        # Remove extra columns and keep the correct order
        data_encoded = data_encoded[model_features]

        # Make predictions
        predictions = model.predict(data_encoded)

        result = data.copy()
        result["Prediction"] = predictions
        result["Prediction"] = result["Prediction"].map({
            0: "No Heart Disease",
            1: "Heart Disease"
        })

        st.subheader("Prediction Results")
        st.dataframe(result)

        csv = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results",
            csv,
            "prediction_results.csv",
            "text/csv"
        )

    except Exception as e:
        st.error("Prediction failed.")
        st.write(e)