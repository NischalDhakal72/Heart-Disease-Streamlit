import streamlit as st
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Heart Disease Prediction", layout="wide")

st.title("Heart Disease Classification Dashboard")
st.write("An interactive machine learning app to explore heart disease data and predict patient risk.")

df = pd.read_csv("heart_cleaned.csv")

menu = st.sidebar.radio(
    "Navigation",
    ["Project Details", "Dataset", "EDA", "Model Comparison", "Prediction"]
)

if menu == "Project Details":
    st.subheader("Project Information")
    st.write("This is a machine learning classification project.")
    st.write("The goal is to predict whether a person has heart disease or not.")
    st.write("Dataset used: Heart Disease Dataset")
    st.write("Target column: target")
    st.write("Models used:")
    st.write("- Logistic Regression")
    st.write("- KNN")
    st.write("- SVC")


    st.subheader("Target Meaning")
    st.write("0 = No Heart Disease")
    st.write("1 = Heart Disease Present")

elif menu == "Dataset":
    st.subheader("Dataset Preview")

    rows = st.slider("Select number of rows to view", 5, 20, 5)
    st.dataframe(df.head(rows))

    col1, col2 = st.columns(2)

    with col1:
        st.write("Shape of Dataset:")
        st.write(df.shape)

        st.write("Missing Values:")
        st.dataframe(df.isnull().sum())

    with col2:
        st.write("Statistical Summary:")
        st.dataframe(df.describe())

elif menu == "EDA":
    st.subheader("Exploratory Data Analysis")

    plot = st.selectbox(
        "Select Plot",
        ["Target Count", "Age Distribution", "Boxplot", "Heatmap"]
    )

    if plot == "Target Count":
        fig, ax = plt.subplots()
        sns.countplot(x="target", data=df, ax=ax)
        ax.set_title("Target Distribution")
        st.pyplot(fig)

    elif plot == "Age Distribution":
        fig, ax = plt.subplots()
        sns.histplot(df["age"], kde=True, ax=ax)
        ax.set_title("Age Distribution")
        st.pyplot(fig)

    elif plot == "Boxplot":
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.boxplot(data=df, ax=ax)
        plt.xticks(rotation=90)
        ax.set_title("Boxplot of Features")
        st.pyplot(fig)

    elif plot == "Heatmap":
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)

elif menu == "Model Comparison":
    st.subheader("Model Accuracy Comparison")

    accuracy_df = pd.DataFrame({
        "Model": ["Logistic Regression", "KNN", "SVC"],
        "Accuracy": [0.84, 0.92, 0.82]
    })

    st.dataframe(accuracy_df)
    st.bar_chart(accuracy_df.set_index("Model"))

    best_model = accuracy_df.loc[accuracy_df["Accuracy"].idxmax()]
    st.success(f"Best Model: {best_model['Model']} with accuracy {best_model['Accuracy']}")

elif menu == "Prediction":
    st.subheader("Heart Disease Prediction")
    st.write("Enter patient details below. The app will test all three models and show the result from the most confident model.")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=20, max_value=100, value=50)
        sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
        cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
        chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
        fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1])

    with col2:
        restecg = st.selectbox("Resting ECG", [0, 1, 2])
        thalach = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina", [0, 1])
        oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=6.5, value=1.0)
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thal", [0, 1, 2, 3])

    if st.button("Predict"):
        input_df = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        logistic_model = joblib.load("logistic_model.pkl")
        knn_model = joblib.load("knn_model.pkl")
        svc_model = joblib.load("svc_model.pkl")

        logistic_proba = logistic_model.predict_proba(input_df)[0]
        knn_proba = knn_model.predict_proba(input_df)[0]
        svc_proba = svc_model.predict_proba(input_df)[0]

        model_results = {
            "Logistic Regression": {
                "prediction": logistic_model.predict(input_df)[0],
                "confidence": max(logistic_proba)
            },
            "KNN": {
                "prediction": knn_model.predict(input_df)[0],
                "confidence": max(knn_proba)
            },
            "SVC": {
                "prediction": svc_model.predict(input_df)[0],
                "confidence": max(svc_proba)
            }
        }

        best_model = max(model_results, key=lambda x: model_results[x]["confidence"])
        final_prediction = model_results[best_model]["prediction"]
        final_confidence = model_results[best_model]["confidence"]

        st.write("### Entered Patient Details")
        st.dataframe(input_df)

        confidence_df = pd.DataFrame({
            "Model": list(model_results.keys()),
            "Confidence": [
                model_results["Logistic Regression"]["confidence"],
                model_results["KNN"]["confidence"],
                model_results["SVC"]["confidence"]
            ]
        })

        st.write("### Model Confidence Scores")
        st.dataframe(confidence_df)

        st.success(f"Selected Final Model: {best_model}")
        st.write(f"Confidence Score: {final_confidence:.2%}")

        if final_prediction == 1:
            st.error("Final Prediction: Heart Disease Detected")
        else:
            st.success("Final Prediction: No Heart Disease")

        st.caption("The final prediction is selected from the model with the highest score.")
