import streamlit as st
import pickle

# Load the saved TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Load the trained classification model
with open("document_classifier.pkl", "rb") as f:
    model = pickle.load(f)

# Define a mapping for category labels with emojis
label_mapping = {
    0: "📊 Business",
    1: "🎭 Entertainment",
    2: "🏛️ Politics",
    3: "⚽ Sports",
    4: "💻 Technology",
    5: "🩺 Health"
}

# Streamlit UI
st.title("📰 Document Classification App")
st.write("Enter text below to classify the document:")

# User Input
user_input = st.text_area("✍️ Enter text for classification:", height=150)

if st.button("🔍 Predict"):
    if user_input.strip():
        # Transform the input using the loaded vectorizer
        input_tfidf = vectorizer.transform([user_input])

        # Make a prediction using the trained model
        prediction = model.predict(input_tfidf)[0]  # Get the first value

        # Convert numeric label to category name
        predicted_category = label_mapping.get(prediction, "Unknown")

        # Display the result in green color
        st.markdown(f"<h3 style='color: green;'>✅ Predicted Category: {predicted_category}</h3>", unsafe_allow_html=True)
    else:
        st.warning("⚠️ Please enter some text before predicting.")
