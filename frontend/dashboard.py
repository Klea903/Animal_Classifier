import streamlit as st
import requests
from PIL import Image
import io
import os

# Page config
st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐾",
    layout="wide"
)

# API endpoint
API_URL = "http://localhost:8000"

# Title and description
st.title("🐱🐶 Cat vs Dog Image Classifier")
st.markdown("""
This application uses a Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset 
to classify images as either cats or dogs.
""")

# Sidebar
st.sidebar.title("About")
st.sidebar.info("""
**Model Architecture:**
- CNN with 3 convolutional blocks
- Data augmentation
- Dropout and Batch Normalization
- Trained on CIFAR-10 subset

**Dataset:**
- 10,000 cat and dog images
- 32x32 pixel resolution
""")

# Check API health
try:
    health_response = requests.get(f"{API_URL}/health", timeout=2)
    if health_response.status_code == 200:
        health_data = health_response.json()
        if health_data.get("model_loaded"):
            st.sidebar.success("✅ API Connected")
            st.sidebar.success("✅ Model Loaded")
        else:
            st.sidebar.error("❌ Model Not Loaded")
    else:
        st.sidebar.error("❌ API Not Responding")
except:
    st.sidebar.error("❌ Cannot Connect to API")
    st.error("⚠️ Make sure the backend API is running on port 8000")

# Main content
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 Upload Image")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image of a cat or dog",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear image of a cat or dog for best results"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Predict button
        if st.button("🔮 Classify Image", type="primary", use_container_width=True):
            with st.spinner("Analyzing image..."):
                try:
                    # Reset file pointer
                    uploaded_file.seek(0)
                    
                    # Send to API
                    files = {"file": uploaded_file}
                    response = requests.post(f"{API_URL}/predict", files=files)
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Store in session state
                        st.session_state['result'] = result
                        st.session_state['image'] = image
                        st.rerun()
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
                        
                except Exception as e:
                    st.error(f"Error connecting to API: {str(e)}")

with col2:
    st.header("🎯 Prediction Results")
    
    if 'result' in st.session_state and 'image' in st.session_state:
        result = st.session_state['result']
        
        # Display prediction
        prediction = result['prediction']
        confidence = result['confidence']
        
        # Emoji and color based on prediction
        if prediction == "cat":
            emoji = "🐱"
            color = "blue"
        else:
            emoji = "🐶"
            color = "orange"
        
        # Big prediction display
        st.markdown(f"""
        <div style='text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px;'>
            <h1 style='font-size: 4em; margin: 0;'>{emoji}</h1>
            <h2 style='color: {color}; margin: 10px 0;'>It's a {prediction.upper()}!</h2>
            <p style='font-size: 1.5em; color: #666;'>Confidence: {confidence * 100:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Detailed probabilities
        st.subheader("📊 Probability Breakdown")
        
        cat_prob = result['probabilities']['cat']
        dog_prob = result['probabilities']['dog']
        
        # Progress bars
        st.write("**Cat Probability:**")
        st.progress(cat_prob)
        st.write(f"{cat_prob * 100:.2f}%")
        
        st.write("**Dog Probability:**")
        st.progress(dog_prob)
        st.write(f"{dog_prob * 100:.2f}%")
        
        # Raw score
        st.markdown("---")
        st.caption(f"Raw model output: {result['raw_score']:.4f}")
        
    else:
        st.info("👆 Upload an image and click 'Classify Image' to see results")

# Model metrics section
st.markdown("---")
st.header("📈 Model Performance Metrics")

if st.button("Load Model Metrics"):
    try:
        metrics_response = requests.get(f"{API_URL}/metrics")
        if metrics_response.status_code == 200:
            metrics_data = metrics_response.json()
            st.text(metrics_data['metrics'])
        else:
            st.error("Could not load metrics")
    except:
        st.error("API not available")

# Display training visualizations if available
st.markdown("---")
st.header("📊 Training Visualizations")

col1, col2 = st.columns(2)

history_path = "../model/training_history.png"
confusion_path = "../model/confusion_matrix.png"

with col1:
    if os.path.exists(history_path):
        st.image(history_path, caption="Training History", use_container_width=True)
    else:
        st.info("Training history plot not available")

with col2:
    if os.path.exists(confusion_path):
        st.image(confusion_path, caption="Confusion Matrix", use_container_width=True)
    else:
        st.info("Confusion matrix not available")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>Built with TensorFlow, FastAPI, and Streamlit</p>
    <p>Cat vs Dog Classifier Project</p>
</div>
""", unsafe_allow_html=True)