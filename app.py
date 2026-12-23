
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="ML Prediction App",
    page_icon="🌳",
    layout="wide"
)

st.title("🌳 Breast Cancer Classification App")
st.write("An interactive Machine Learning prediction application.")

@st.cache_resource
def load_model():
    data = joblib.load("model.joblib")
    return data


try:
    data = load_model()

    model = data["model"]
    features = data["features"]
    minimum = data["minimum"]
    maximum = data["maximum"]
    defaults = data["default"]

except FileNotFoundError:
    st.error("Model file is missing. Please add model.joblib.")
    st.stop()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


st.subheader("Enter Feature Measurements")

st.info("Adjust the sliders below and click Predict to see the model output.")

user_values = {}

for feature in features:

    min_value = float(minimum[feature])
    max_value = float(maximum[feature])
    default_value = float(defaults[feature])

    step_value = max((max_value - min_value) / 1000, 0.00001)

    user_values[feature] = st.slider(
        feature,
        min_value=min_value,
        max_value=max_value,
        value=default_value,
        step=step_value,
        format="%.5f"
    )


if st.button("Predict", type="primary"):

    try:

        input_data = pd.DataFrame(
            [user_values],
            columns=features
        )

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Model Prediction: Benign")
        else:
            st.warning("Model Prediction: Malignant")

        predicted_probability = probabilities[
            list(model.classes_).index(prediction)
        ]

        st.metric(
            "Predicted class probability",
            f"{predicted_probability * 100:.2f}%"
        )

        st.write("### Class probabilities")

        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Malignant",
                f"{class_probabilities[0] * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Benign",
                f"{class_probabilities[1] * 100:.2f}%"
            )

    except Exception as e:
        st.error(f"Prediction could not be completed: {e}")


st.caption(
    "Educational project using a Decision Tree model trained on "
    "the Breast Cancer Wisconsin dataset. This application is not "
    "intended for medical diagnosis or treatment decisions."
)
