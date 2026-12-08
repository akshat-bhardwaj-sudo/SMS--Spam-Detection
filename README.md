# 📩 SMS Spam Detection Using Machine Learning

An interactive Machine Learning application that classifies SMS messages as **Spam** or **Ham (Genuine)** using Natural Language Processing and Multinomial Naive Bayes.

🚀 **Live Demo:** https://sms-spam-detection-akshat.streamlit.app/

## 📌 Project Overview

SMS spam messages are commonly used for fraudulent promotions, phishing attempts and unwanted advertisements.

This project aims to identify whether an SMS message is spam or genuine using Machine Learning techniques.

Users can enter a message into the web application and receive an instant prediction.

The application uses Multinomial Naive Bayes along with CountVectorizer to classify incoming SMS messages.

## ✨ Features

- SMS classification into Spam and Ham.
- Interactive Streamlit web application.
- Text preprocessing using CountVectorizer.
- Prediction probability display (where supported by the model).
- Sample SMS messages for quick testing.
- Session-based prediction history.
- Spam vs Ham analytics with visual representation.
- Download prediction history as a CSV file.
- Project information and model performance section.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- CountVectorizer
- Streamlit
- Joblib

## ⚙️ How It Works

1. The user enters an SMS message.
2. CountVectorizer converts the text into numerical features.
3. The trained Machine Learning model processes the transformed message.
4. The model predicts whether the message is Spam or Ham.
5. The result is displayed on the Streamlit application.

## 📊 Model Performance

| Evaluation Metric | Result |
|---|---|
| Test Accuracy | 98.26% |
| Classification Type | Binary Classification |
| Output Classes | Spam / Ham |

## 🖥️ Application Preview

Visit the live application:

https://sms-spam-detection-akshat.streamlit.app/

## 📂 Project Structure

```text
sms-spam-detection/
│
├── app.py
├── spam_model.pkl
├── count_vectorizer.pkl
├── requirements.txt
└── README.md
```

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/akshat-bhardwaj-sudo/sms--spam-detection.git
```

Navigate to the project folder:

```bash
cd sms--spam-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 📸 Application Screenshots

### 1. Spam Detector
![Spam Detector](screenshots/spam-detector.png)

### 2. Analytics Dashboard
![Analytics](screenshots/analytics.png)

### 3. About Project
![About Project](screenshots/about-project.png)

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Text classification using Machine Learning.
- Converting textual data into numerical features.
- Model training and evaluation.
- Integrating a trained ML model with Streamlit.
- Deploying an interactive application using Streamlit Community Cloud.
- Building a complete end-to-end Machine Learning project.

## 👨‍💻 Author

**Akshat Bhardwaj**

Second-Year EXTC Engineering Student | Aspiring AI/ML Engineer

[GitHub](https://github.com/akshat-bhardwaj-sudo)

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!
