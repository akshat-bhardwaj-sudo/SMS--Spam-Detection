    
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


# ================= CUSTOM STYLING =================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F5F8FC !important;
}

/* General text visibility */
.stApp p,
.stApp label,
.stApp li,
.stMarkdown,
[data-testid="stMarkdownContainer"] {
    color: #1F2937 !important;
}

/* Main title */
.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #17365D !important;
}

/* Subtitle */
.subtitle {
    color: #475569 !important;
    font-size: 17px;
}

/* Headings */
h1, h2, h3, h4 {
    color: #17365D !important;
    font-weight: 700 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #1F2937 !important;
    font-weight: 600 !important;
}

/* Selected tab */
.stTabs [aria-selected="true"] {
    color: #B4233A !important;
}

/* Text input and text area */
.stTextInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border: 1px solid #94A3B8 !important;
    font-size: 16px !important;
}

/* Input placeholders */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

/* Dropdown */
.stSelectbox div[data-baseweb="select"] {
    color: #111827 !important;
}

/* Buttons */
div.stButton > button,
div.stFormSubmitButton > button,
[data-testid="stFormSubmitButton"] button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #2563EB !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

/* Button text */
[data-testid="stFormSubmitButton"] button p,
[data-testid="stFormSubmitButton"] button span {
    color: #FFFFFF !important;
}

/* Hover effect */
[data-testid="stFormSubmitButton"] button:hover {
    background-color: #1D4ED8 !important;
}

/* Metrics */
[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricValue"] {
    color: #17365D !important;
}

/* Expanders */
[data-testid="stExpander"] {
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}

/* Captions */
.stCaption {
    color: #475569 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #EAF0F8 !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: #1F2937 !important;
}

/* Mobile responsiveness */
@media (max-width: 768px) {

    .main-title {
        font-size: 28px !important;
    }

    .subtitle {
        font-size: 15px !important;
    }

    h1, h2, h3 {
        font-size: 23px !important;
    }

    .stMarkdown p {
        font-size: 16px !important;
        line-height: 1.7 !important;
    }

    .stTabs [data-baseweb="tab"] {
        font-size: 13px !important;
    }

    .stTextArea textarea,
    .stTextInput input {
        font-size: 16px !important;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        min-height: 45px !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 24px !important;
    }
}

/* Spam result card */
.spam-result {
    background-color: #991B1B !important;
    color: #FFFFFF !important;
    padding: 18px;
    border-radius: 12px;
    font-size: 20px;
    font-weight: 700;
}

/* Ham result card */
.ham-result {
    background-color: #166534 !important;
    color: #FFFFFF !important;
    padding: 18px;
    border-radius: 12px;
    font-size: 20px;
    font-weight: 700;
}

/* Force result text to remain white */
.spam-result *,
.ham-result * {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# ================= SIDEBAR INFORMATION =================

st.sidebar.title("📩 SMS Detector")
st.sidebar.caption("Machine Learning Application")
st.sidebar.divider()

st.sidebar.subheader("Navigation")
st.sidebar.write("Use the tabs to explore the application.")


# ================= HEADER =================

st.markdown(
    '<div class="main-title">📩 SMS Spam Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">An intelligent SMS classifier powered by Machine Learning</div>',
    unsafe_allow_html=True
)

st.divider()


# ================= NAVIGATION TABS =================

detector_tab, analytics_tab, about_tab = st.tabs(
    ["🔍 Spam Detector", "📊 Analytics", "ℹ️ About Project"]
)


# ================= DETECTOR TAB =================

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
            st.markdown(
                '<div class="spam-result">🚨 SPAM MESSAGE DETECTED!</div>',
                    unsafe_allow_html=True
            )
            st.write("This message is classified as spam.")

        else:
            st.markdown(
            '<div class="ham-result">✅ HAM MESSAGE</div>',
                unsafe_allow_html=True
            )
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


# ================= ANALYTICS TAB =================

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


# ================= ABOUT TAB =================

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


# ================= SIDEBAR STATISTICS =================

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

