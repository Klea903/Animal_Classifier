from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model
MODEL_PATH = '../model/saved_model/cat_dog_classifier.h5'
METRICS_PATH = '../model/saved_model/metrics.txt'

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    model_loaded = True
    print("✅ Model loaded successfully")
except Exception as e:
    model = None
    model_loaded = False
    print(f"❌ Error loading model: {e}")

# Load metrics
try:
    with open(METRICS_PATH, 'r') as f:
        metrics_text = f.read()
except:
    metrics_text = "Metrics file not found"

def preprocess_image(image: Image.Image):
    """Preprocess image to match training format"""
    # Resize to 32x32
    image = image.resize((32, 32))
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    # Convert to array and normalize
    img_array = np.array(image).astype('float32') / 255.0
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.get("/")
def read_root():
    return {
        "message": "Cat vs Dog Classifier API",
        "status": "running",
        "model_loaded": model_loaded
    }

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model_loaded
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image file and returns prediction with detailed probabilities
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read and process image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Preprocess
        processed_image = preprocess_image(image)
        
        # Make prediction
        prediction_prob = model.predict(processed_image, verbose=0)[0][0]
        
        # Convert to class (0 = cat, 1 = dog)
        predicted_class = "dog" if prediction_prob > 0.5 else "cat"
        confidence = float(prediction_prob if prediction_prob > 0.5 else 1 - prediction_prob)
        
        # Calculate probabilities for both classes
        dog_prob = float(prediction_prob)
        cat_prob = float(1 - prediction_prob)
        
        return {
            "prediction": predicted_class,
            "confidence": confidence,
            "raw_score": float(prediction_prob),
            "probabilities": {
                "cat": cat_prob,
                "dog": dog_prob
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.get("/metrics")
def get_metrics():
    """
    Returns model metrics and training statistics
    """
    return {
        "metrics": metrics_text,
        "model_info": {
            "architecture": "CNN",
            "input_shape": "(32, 32, 3)",
            "classes": ["cat", "dog"],
            "model_loaded": model_loaded
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)