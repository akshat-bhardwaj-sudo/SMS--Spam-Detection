
import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("spam_model.pkl")
Count = joblib.load("count_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="wide"
)

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = []

if "message" not in st.session_state:
    st.session_state.message = ""

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Custom styling
st.markdown("""
<style>
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: gray;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📩 SMS Detector")
st.sidebar.write("Machine Learning based Spam Classification")
st.sidebar.divider()

st.sidebar.subheader("About the project")
st.sidebar.write(
    "This application uses a trained ML model "
    "and CountVectorizer to classify SMS messages."
)

st.sidebar.divider()
st.sidebar.subheader("Session Statistics")

total = len(st.session_state.history)
spam_count = sum(
    item["result"] == "Spam"
    for item in st.session_state.history
)
ham_count = sum(
    item["result"] == "Ham"
    for item in st.session_state.history
)

st.sidebar.metric("Messages tested", total)
st.sidebar.metric("Spam detected", spam_count)
st.sidebar.metric("Ham detected", ham_count)

if st.sidebar.button("🗑️ Clear History"):
    st.session_state.history = []
    st.session_state.last_result = None
    st.rerun()

# Main heading
st.markdown(
    '<div class="main-title">📩 SMS Spam Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Detect unwanted messages using Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()

# Sample messages
st.subheader("🧪 Try an example")

examples = {
    "Select an example": "",
    "Ham - Meeting message":
        "Hey, are we still meeting at 6 for coffee?",
    "Ham - Personal message":
        "I will reach home in 10 minutes. See you soon.",
    "Spam - Prize message":
        "Congratulations! You have won a free prize. Click here to claim now!",
    "Spam - Urgent message":
        "URGENT! Your account has been suspended. Verify your details immediately."
}

selected_example = st.selectbox(
    "Choose a sample SMS:",
    list(examples.keys())
)

if st.button("Load Example"):
    if examples[selected_example]:
        st.session_state.message = examples[selected_example]

# Message input
st.subheader("✉️ Enter your message")

with st.form("prediction_form"):
    message = st.text_area(
        "Type or paste your SMS here:",
        key="message",
        height=130,
        placeholder="Enter your message..."
    )

    st.caption(f"Characters: {len(message)}")

    submitted = st.form_submit_button(
        "🔍 Analyse Message",
        use_container_width=True
    )

# Prediction
if submitted:

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        transformed_message = Count.transform([message])
        prediction = model.predict(transformed_message)[0]

        if prediction == True:
            result = "Spam"
        else:
            result = "Ham"

        st.session_state.last_result = {
            "message": message,
            "result": result
        }

        st.session_state.history.append({
            "message": message,
            "result": result
        })

# Display latest result
if st.session_state.last_result:

    result = st.session_state.last_result["result"]

    st.divider()
    st.subheader("📊 Prediction Result")

    if result == "Spam":
        st.error("🚨 SPAM MESSAGE DETECTED!")
        st.write("This message is classified as spam.")
    else:
        st.success("✅ HAM MESSAGE")
        st.write("This message is classified as genuine.")

    # Show probability only if supported by the model
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(
                Count.transform([st.session_state.last_result["message"]])
            )[0]

            predicted_index = list(model.classes_).index(
                True if result == "Spam" else False
            )

            confidence = float(probabilities[predicted_index])

            st.write("Predicted-class probability")
            st.progress(confidence)
            st.write(f"{confidence * 100:.2f}%")

        except (AttributeError, ValueError, IndexError):
            st.info("Prediction probability is unavailable.")

# Prediction history
st.divider()
st.subheader("📜 Prediction History")

if st.session_state.history:

    for i, item in enumerate(
        reversed(st.session_state.history), 1
    ):
        with st.expander(f"Message {i} - {item['result']}"):
            st.write(item["message"])

            if item["result"] == "Spam":
                st.error("Spam")
            else:
                st.success("Ham")

else:
    st.info("Your prediction history will appear here.")

# Footer
st.divider()
st.caption(
    "Developed using Python, Scikit-learn and Streamlit."
)
