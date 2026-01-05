import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model
import streamlit as st
import numpy as np
from PIL import Image
import io


# ADD THIS LINE to force reload:
st.cache_resource.clear()

# Page configuration
st.set_page_config(
    page_title="Image Classification System",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 15px 32px;
        text-align: center;
        font-size: 16px;
        font-weight: bold;
        border-radius: 8px;
        border: none;
        cursor: pointer;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .upload-section {
        border: 2px dashed #4CAF50;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        background-color: #f9f9f9;
    }
    .result-card {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
    }
    h1 {
        color: #2c3e50;
        text-align: center;
        padding: 20px 0;
    }
    .subtitle {
        text-align: center;
        color: #7f8c8d;
        font-size: 18px;
        margin-bottom: 30px;
    }
    </style>
    """, unsafe_allow_html=True)

# Header
st.title("🔍 Image Classification System")
st.markdown('<p class="subtitle">Upload multiple images for fruit and vegetable classification</p>', unsafe_allow_html=True)

# Model status check
model_status = st.empty()

# Load model
@st.cache_resource
def load_classification_model():
    try:
        model = load_model(r'D:\DevOps\DL\Image_classification\Image_classify_best.keras')
        # model = load_model(r'D:\DevOps\DL\Image_classification\Image_classify_final.keras')

        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

model = load_classification_model()

# Display model status
if model:
    model_status.success("✅ Model loaded successfully")
else:
    model_status.error("❌ Model failed to load. Please check the model path.")
    st.stop()

# Categories
data_cat = ['Apple', 'Banana', 'Beetroot', 'Bell Pepper', 'Cabbage', 'Capsicum', 
            'Carrot', 'Cauliflower', 'Chilli Pepper', 'Corn', 'Cucumber', 'Eggplant',
            'Garlic', 'Ginger', 'Grapes', 'Jalepeno', 'Kiwi', 'Lemon', 'Lettuce',
            'Mango', 'Onion', 'Orange', 'Paprika', 'Pear', 'Peas', 'Pineapple',
            'Pomegranate', 'Potato', 'Raddish', 'Soy Beans', 'Spinach', 'Sweetcorn',
            'Sweet Potato', 'Tomato', 'Turnip', 'Watermelon']

img_height = 180
img_width = 180

# File uploader with drag and drop
st.markdown('<div class="upload-section">', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Drag and drop images here or click to browse",
    type=['jpg', 'jpeg', 'png'],
    accept_multiple_files=True,
    help="Upload one or more images for classification"
)
st.markdown('</div>', unsafe_allow_html=True)

# Initialize session state for results
if 'results' not in st.session_state:
    st.session_state.results = []

# Classification function
def classify_image(image):
    """Classify a single image"""
    try:
        # Convert to RGB (handles both grayscale and RGBA images)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize image
        img_resized = image.resize((img_width, img_height))
        
        # Convert to array
        img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
        img_array = tf.expand_dims(img_array, 0)
        
        # Normalize
        img_array = img_array / 255.0
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        score = tf.nn.softmax(predictions[0])
        
        # Get top results
        predicted_class = data_cat[np.argmax(score)]
        confidence = np.max(score) * 100
        
        # Get top 5 predictions
        top_5_idx = np.argsort(score)[-5:][::-1]
        top_5_predictions = [(data_cat[i], float(score[i] * 100)) for i in top_5_idx]
        
        return predicted_class, confidence, top_5_predictions
    except Exception as e:
        return None, str(e), []
    
# Display uploaded images
if uploaded_files:
    st.markdown("---")
    st.subheader(f"📁 Uploaded Images ({len(uploaded_files)})")
    
    # Display images in a grid
    cols = st.columns(min(4, len(uploaded_files)))
    for idx, uploaded_file in enumerate(uploaded_files):
        with cols[idx % 4]:
            image = Image.open(uploaded_file)
            st.image(image, caption=uploaded_file.name, width=200)
    
    st.markdown("---")
    
    # Classification button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        classify_button = st.button("🚀 Click to Classify Images", use_container_width=True)
    
    # Perform classification
    if classify_button and model is not None:
        st.session_state.results = []
        
        with st.spinner('Classifying images...'):
            progress_bar = st.progress(0)
            
            for idx, uploaded_file in enumerate(uploaded_files):
                # Load and classify image
                image = Image.open(uploaded_file)
                predicted_class, confidence, top_5 = classify_image(image)
                
                # Store results
                st.session_state.results.append({
                    'filename': uploaded_file.name,
                    'image': image,
                    'prediction': predicted_class,
                    'confidence': confidence,
                    'top_5': top_5
                })
                
                # Update progress
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            progress_bar.empty()
        
        st.success(f"✅ Successfully classified {len(uploaded_files)} images!")

# Display results
if st.session_state.results:
    st.markdown("---")
    st.subheader("📊 Classification Results")
    
    for result in st.session_state.results:
        col1, col2 = st.columns([1, 3])
        
        with col1:
            st.image(result['image'], width=200)
        
        with col2:
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown(f"**File:** {result['filename']}")
            
            if isinstance(result['confidence'], str):
                st.error(f"❌ Classification Error: {result['confidence']}")
            else:
                # Warning for low confidence
                if result['confidence'] < 50:
                    st.warning(f"⚠️ Low confidence prediction ({result['confidence']:.2f}%) - Model may be unreliable")
                
                st.markdown(f"**Predicted Class:** :green[{result['prediction']}]")
                st.markdown(f"**Confidence:** {result['confidence']:.2f}%")
                
                # Confidence bar - ensure value is between 0.0 and 1.0
                confidence_value = float(result['confidence']) / 100.0
                confidence_value = max(0.0, min(1.0, confidence_value))  # Clamp between 0 and 1
                st.progress(confidence_value)
                
                # Show top 5 predictions
                if 'top_5' in result and result['top_5']:
                    with st.expander("📊 View Top 5 Predictions"):
                        for rank, (class_name, conf) in enumerate(result['top_5'], 1):
                            if rank == 1:
                                st.markdown(f"**{rank}. {class_name}** - {conf:.2f}% 🏆")
                            else:
                                st.markdown(f"{rank}. {class_name} - {conf:.2f}%")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("---")
    
    # Download results option
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔄 Clear Results", use_container_width=True):
            st.session_state.results = []
            st.rerun()

# Info section
with st.expander("ℹ️ About this Application"):
    st.markdown("""
    ### Image Classification System
    
    This application uses a deep learning model to classify fruits and vegetables.
    
    **Supported Categories:**
    - 36 different types of fruits and vegetables
    - High accuracy classification using CNN
    
    **How to Use:**
    1. Upload one or more images using drag-and-drop or file browser
    2. Click "Click to Classify Images" button
    3. View the classification results with confidence scores
    
    **Supported Formats:** JPG, JPEG, PNG
    """)

with st.expander("🔧 Troubleshooting Misclassifications"):
    st.markdown("""
    ### Why might the model misclassify images?
    
    **Common Issues:**
    1. **Image Quality**: Blurry, low-resolution, or poorly lit images
    2. **Angle & Orientation**: Images taken from unusual angles
    3. **Background Noise**: Cluttered backgrounds or multiple objects
    4. **Similar Appearance**: Some fruits/vegetables look similar (e.g., yellow peppers vs. mangoes)
    5. **Preprocessing**: Images are resized to 180x180, which may lose detail
    
    **Tips for Better Results:**
    - Use clear, well-lit images
    - Center the fruit/vegetable in the frame
    - Use plain backgrounds when possible
    - Ensure the item takes up most of the image
    - Check the "Top 5 Predictions" to see alternative classifications
    
    **Model Limitations:**
    - The model's accuracy depends on its training data
    - Some categories may have fewer training examples
    - Similar-looking items may be confused
    """)

with st.expander("🚨 Model Performance Issues - Read This!"):
    st.markdown("""
    ### Your Model Needs Retraining!
    
    Based on the predictions shown, your model has serious accuracy issues:
    - Low confidence predictions (below 50%)
    - Consistently wrong classifications
    - Bias towards certain classes (especially "Potato")
    - Correct class not appearing in top 5 predictions
    
    ### 🔨 How to Fix Your Model:
    
    #### 1. **Check Your Training Data**
    ```python
    # Verify data distribution
    import os
    from collections import Counter
    
    data_dir = "path/to/your/dataset"
    class_counts = Counter()
    
    for class_name in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            count = len(os.listdir(class_path))
            class_counts[class_name] = count
            print(f"{class_name}: {count} images")
    
    # You need at least 100-200 images per class
    # All classes should have similar counts
    ```
    
    #### 2. **Retrain with Better Parameters**
    ```python
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    
    # Use transfer learning
    base_model = MobileNetV2(weights='imagenet', include_top=False, 
                             input_shape=(180, 180, 3))
    base_model.trainable = False  # Freeze base model
    
    # Add custom layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(36, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    ```
    
    #### 3. **Use Data Augmentation**
    ```python
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest',
        validation_split=0.2
    )
    
    train_generator = train_datagen.flow_from_directory(
        'path/to/dataset',
        target_size=(180, 180),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )
    
    validation_generator = train_datagen.flow_from_directory(
        'path/to/dataset',
        target_size=(180, 180),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )
    ```
    
    #### 4. **Train with Proper Callbacks**
    ```python
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5)
    ]
    
    history = model.fit(
        train_generator,
        epochs=50,
        validation_data=validation_generator,
        callbacks=callbacks
    )
    ```
    
    #### 5. **Evaluate Your Model**
    ```python
    # Check training results
    print(f"Training Accuracy: {max(history.history['accuracy']):.2%}")
    print(f"Validation Accuracy: {max(history.history['val_accuracy']):.2%}")
    
    # Test on new images
    test_loss, test_accuracy = model.evaluate(validation_generator)
    print(f"Test Accuracy: {test_accuracy:.2%}")
    
    # Target: At least 85-90% accuracy for good performance
    ```
    
    ### 📊 Minimum Requirements:
    - **100-200 images per class** (balanced across all 36 classes)
    - **Validation accuracy > 85%**
    - **Use transfer learning** (MobileNetV2, ResNet, EfficientNet)
    - **Data augmentation** to increase variety
    - **Early stopping** to prevent overfitting
    
    ### 🎯 Expected Results After Retraining:
    - Confidence scores above 70% for correct predictions
    - Top-1 prediction should be correct for clear images
    - Correct class should appear in top 3 predictions
    """)