
import streamlit as st
import joblib

# Load the trained model and vectorizer
model = joblib.load("spam_model.pkl")
Count = joblib.load("count_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="centered"
)

# Heading
st.title("📩 SMS Spam Detection")
st.write("Check whether an SMS message is Spam or Ham using Machine Learning.")

st.divider()

# Message input
message = st.text_area(
    "Enter your SMS message:",
    placeholder="Type your message here..."
)

# Prediction
if st.button("Predict Message", type="primary"):

    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        transformed_message = Count.transform([message])

        prediction = model.predict(transformed_message)[0]

        st.subheader("Prediction Result")

        if prediction == True:
            st.error("🚨 SPAM MESSAGE")
            st.write("This message is likely to be spam.")
        else:
            st.success("✅ HAM MESSAGE")
            st.write("This message is likely to be genuine.")

st.divider()

st.caption("Developed using Python, Scikit-learn and Streamlit.")
