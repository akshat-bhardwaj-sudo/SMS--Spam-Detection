
import streamlit as st
import joblib
import csv
import io

# Load model and vectorizer
model = joblib.load("spam_model.pkl")
Count = joblib.load("count_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="wide"
)

# Session state
if "history" not in st.session_state:
    st.session_state.history = []

if "message" not in st.session_state:
    st.session_state.message = ""

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #f5f8fc;
}
.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #17365d;
}
.subtitle {
    color: #60758d;
    font-size: 17px;
}
div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# Sidebar information
st.sidebar.title("📩 SMS Detector")
st.sidebar.caption("Machine Learning Application")
st.sidebar.divider()

st.sidebar.subheader("Navigation")
st.sidebar.write("Use the tabs to explore the application.")

# Header
st.markdown(
    '<div class="main-title">📩 SMS Spam Detection</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">An intelligent SMS classifier powered by Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()

# Navigation tabs
detector_tab, analytics_tab, about_tab = st.tabs(
    ["🔍 Spam Detector", "📊 Analytics", "ℹ️ About Project"]
)

# ---------------- DETECTOR TAB ----------------

with detector_tab:

    st.subheader("🧪 Try a sample message")

    examples = {
        "Select an example": "",
        "Ham - Meeting":
            "Hey, are we still meeting at 6 for coffee?",
        "Ham - Personal":
            "I will reach home in 10 minutes. See you soon.",
        "Spam - Prize":
            "Congratulations! You have won a free prize. Click here to claim now!",
        "Spam - Urgent":
            "URGENT! Your account has been suspended. Verify your details immediately."
    }

    selected_example = st.selectbox(
        "Choose a sample SMS",
        list(examples.keys())
    )

    if st.button("Load Example"):
        if examples[selected_example]:
            st.session_state.message = examples[selected_example]

    st.divider()

    st.subheader("✉️ Enter your message")

    with st.form("prediction_form"):

        message = st.text_area(
            "Type or paste your SMS:",
            key="message",
            height=130,
            placeholder="Enter your SMS message here..."
        )

        st.caption(f"Characters: {len(message)}")

        submitted = st.form_submit_button(
            "🔍 Analyse Message",
            use_container_width=True
        )

    if submitted:

        if not message.strip():
            st.warning("Please enter a message first.")

        else:
            transformed_message = Count.transform([message])
            prediction = model.predict(transformed_message)[0]

            result = "Spam" if prediction == True else "Ham"

            st.session_state.last_result = {
                "message": message,
                "result": result
            }

            st.session_state.history.append({
                "message": message,
                "result": result
            })

    # Display prediction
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

        # Probability, if supported
        if hasattr(model, "predict_proba"):

            try:
                current_message = st.session_state.last_result["message"]

                probabilities = model.predict_proba(
                    Count.transform([current_message])
                )[0]

                predicted_value = (
                    True if result == "Spam" else False
                )

                predicted_index = list(model.classes_).index(
                    predicted_value
                )

                confidence = float(probabilities[predicted_index])

                st.write("Predicted-class probability")
                st.progress(confidence)
                st.write(f"{confidence * 100:.2f}%")

            except (AttributeError, ValueError, IndexError):
                st.info("Probability information is unavailable.")

    # History
    st.divider()
    st.subheader("📜 Recent Predictions")

    if st.session_state.history:

        for i, item in enumerate(
            reversed(st.session_state.history), 1
        ):
            with st.expander(
                f"Message {i} - {item['result']}"
            ):
                st.write(item["message"])

                if item["result"] == "Spam":
                    st.error("Spam")
                else:
                    st.success("Ham")

    else:
        st.info("No messages analysed yet.")

# ---------------- ANALYTICS TAB ----------------

with analytics_tab:

    st.subheader("📊 Session Analytics")

    history = st.session_state.history

    spam_count = sum(
        item["result"] == "Spam" for item in history
    )

    ham_count = sum(
        item["result"] == "Ham" for item in history
    )

    total = len(history)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Messages", total)
    col2.metric("Spam Detected", spam_count)
    col3.metric("Ham Detected", ham_count)

    st.divider()

    st.subheader("Spam vs Ham Distribution")

    if total > 0:

        chart_data = {
            "values": [
                {"category": "Spam", "count": spam_count},
                {"category": "Ham", "count": ham_count}
            ]
        }

        chart_spec = {
            "mark": {
                "type": "arc",
                "innerRadius": 65
            },
            "encoding": {
                "theta": {
                    "field": "count",
                    "type": "quantitative"
                },
                "color": {
                    "field": "category",
                    "type": "nominal",
                    "scale": {
                        "domain": ["Spam", "Ham"],
                        "range": ["#E05252", "#32A879"]
                    }
                },
                "tooltip": [
                    {"field": "category", "type": "nominal"},
                    {"field": "count", "type": "quantitative"}
                ]
            }
        }

        st.vega_lite_chart(
            chart_data,
            chart_spec,
            use_container_width=True
        )

        # CSV download
        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow(["Message", "Prediction"])

        for item in history:
            writer.writerow([
                item["message"],
                item["result"]
            ])

        st.download_button(
            "⬇️ Download Prediction History (CSV)",
            data=output.getvalue(),
            file_name="spam_detection_history.csv",
            mime="text/csv"
        )

    else:
        st.info("Analyse some messages to see analytics.")

    if st.button("🗑️ Clear Prediction History"):
        st.session_state.history = []
        st.session_state.last_result = None
        st.rerun()

# ---------------- ABOUT TAB ----------------

with about_tab:

    st.subheader("About This Project")

    st.write(
        "SMS Spam Detection is a Machine Learning application "
        "that classifies SMS messages into Spam and Ham categories."
    )

    st.divider()

    st.subheader("Model Information")

    col1, col2 = st.columns(2)

    col1.metric("Test Accuracy", "98.26%")
    col2.metric("Classification Type", "Binary")

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - CountVectorizer
    - Streamlit
    - Joblib
    """)

    st.subheader("How It Works")

    st.write("""
    1. User enters an SMS message.
    2. CountVectorizer converts text into numerical features.
    3. The trained ML model processes these features.
    4. The message is classified as Spam or Ham.
    """)

    st.info(
        "The reported accuracy is from the model's test evaluation."
    )

# ---------------- SIDEBAR STATISTICS ----------------

st.sidebar.divider()
st.sidebar.subheader("📈 Session Statistics")

history = st.session_state.history

total = len(history)
spam_count = sum(
    item["result"] == "Spam" for item in history
)
ham_count = sum(
    item["result"] == "Ham" for item in history
)

st.sidebar.metric("Messages Tested", total)
st.sidebar.metric("Spam Detected", spam_count)
st.sidebar.metric("Ham Detected", ham_count)

if st.sidebar.button("🗑️ Reset All History"):
    st.session_state.history = []
    st.session_state.last_result = None
    st.rerun()

st.divider()

st.caption(
    "Developed using Python, Scikit-learn and Streamlit | SMS Spam Detection"
)
