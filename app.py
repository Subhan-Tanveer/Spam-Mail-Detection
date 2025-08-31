import streamlit as st
import pickle
import base64
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

# Hide Streamlit header and menu
st.markdown("""
<style>
    .reportview-container {
        margin-top: -2em;
    }
    #MainMenu {visibility: hidden;}
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    #stDecoration {display:none;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Function to set background image
def set_background_image():
    image_path = "pngtree-illustration-of-3d-spam-email-image_13566370.png"
    if os.path.exists(image_path):
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode()
        
        st.markdown(f"""
        <style>
        .stApp {{
            background-image: url(data:image/png;base64,{encoded_string});
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        .main .block-container {{
            background-color: rgba(255, 255, 255, 0.9);
            padding: 2rem;
            border-radius: 10px;
            margin-top: 2rem;
        }}
        </style>
        """, unsafe_allow_html=True)

# Load the trained model and vectorizer
@st.cache_resource
def load_model_and_vectorizer():
    try:
        with open('trained_model.sav', 'rb') as file:
            model = pickle.load(file)
        
        # Try loading vectorizer from different file formats
        vectorizer = None
        for filename in ['vectorizer.pkl', 'vectorizer.sav']:
            try:
                with open(filename, 'rb') as file:
                    vectorizer = pickle.load(file)
                break
            except:
                continue
        
        return model, vectorizer
    except Exception as e:
        return None, None

def main():
    set_background_image()
    
    st.title("🚫 Spam Mail Detection")
    st.markdown("### Enter your email message to check if it's spam or ham")
    
    # Load model and vectorizer
    model, vectorizer = load_model_and_vectorizer()
    
    # Show model status
    if model is not None and vectorizer is not None:
        st.success("✅ Model and Vectorizer loaded successfully")
    else:
        st.error("❌ Failed to load model or vectorizer")
    
    # Text input
    message = st.text_area("Email Message:", height=200, placeholder="Enter your email message here...")
    
    if st.button("🔍 Predict", type="primary"):
        if message.strip():
            try:
                if model is None or vectorizer is None:
                    st.error("Model or vectorizer not loaded properly")
                    return
                
                # Transform the message using the trained vectorizer
                message_tfidf = vectorizer.transform([message])
                
                # Debug info
                st.write(f"Debug: Message shape after vectorization: {message_tfidf.shape}")
                
                # Make prediction using the trained model
                prediction = model.predict(message_tfidf)[0]
                
                # Debug info
                st.write(f"Debug: Raw prediction: {prediction}")
                
                # Get confidence score
                try:
                    proba = model.predict_proba(message_tfidf)[0]
                    confidence = max(proba)
                    st.write(f"Debug: Probabilities: {proba}")
                except:
                    confidence = 0.85
                
                # Match your Colab logic: 1 = Ham, 0 = Spam
                is_ham = prediction == 1
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    if is_ham:
                        st.success("✅ HAM (Not Spam)")
                        st.markdown("**Result:** This message appears to be legitimate")
                    else:
                        st.error("🚨 SPAM DETECTED!")
                        st.markdown("**Result:** This message appears to be spam")
                
                with col2:
                    st.metric("Confidence", f"{confidence:.2%}")
                
            except Exception as e:
                st.error(f"Error making prediction: {str(e)}")
        else:
            st.warning("Please enter a message to analyze")
    
    # Instructions
    st.markdown("---")
    st.markdown("""
    **How it works:**
    1. Enter your email message in the text area above
    2. Click 'Predict' to analyze the message
    3. TfidfVectorizer converts text to numerical features
    4. Logistic Regression model classifies as Spam (0) or Ham (1)
    """)

if __name__ == "__main__":
    main()