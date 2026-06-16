import streamlit as st
import joblib

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("📱 SMS Spam Detector")
st.write("Enter a message below to check whether it is spam or ham.")

message = st.text_area("Enter your message:")

if st.button("Predict"):

    transformed_message = vectorizer.transform([message])

    prediction = model.predict(transformed_message)[0]

    probability = model.predict_proba(transformed_message)[0]

    spam_prob = probability[1] * 100
    ham_prob = probability[0] * 100

    if prediction == "spam":
        st.error(f"🚨 SPAM ({spam_prob:.2f}% confidence)")
    else:
        st.success(f"✅ HAM ({ham_prob:.2f}% confidence)")

    st.subheader("Prediction Probabilities")

    st.write(f"Spam: {spam_prob:.2f}%")
    st.progress(spam_prob / 100)

    st.write(f"Ham: {ham_prob:.2f}%")
    st.progress(ham_prob / 100)