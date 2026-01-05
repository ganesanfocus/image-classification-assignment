# Image Classification Model 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

print(f"TensorFlow Version: {tf.__version__}")

# ==================== CONFIGURATION ====================
data_train_path = 'Fruits_Vegetables/train'
data_test_path = 'Fruits_Vegetables/test'
data_val_path = 'Fruits_Vegetables/validation'

img_width = 180
img_height = 180
batch_size = 32
epochs_size = 50

# ==================== ISSUE #1: NO DATA AUGMENTATION ====================
# Solution: Add comprehensive data augmentation

print("=" * 70)
print("LOADING DATA WITH AUGMENTATION")
print("=" * 70)

# Training data WITH augmentation
data_train = tf.keras.utils.image_dataset_from_directory(
    data_train_path,
    shuffle=True,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    validation_split=False
)

# Validation data (no augmentation)
data_val = tf.keras.utils.image_dataset_from_directory(
    data_val_path,
    shuffle=False,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    validation_split=False
)

# Test data (no augmentation)
data_test = tf.keras.utils.image_dataset_from_directory(
    data_test_path,
    shuffle=False,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    validation_split=False
)

data_cat = data_train.class_names
print(f"\nClasses ({len(data_cat)}): {data_cat}")

# ==================== DATA AUGMENTATION LAYER ====================
# Add augmentation as part of the model
# Augumentation means creating modified version of our existing training data
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
], name="data_augmentation")

# Apply augmentation to training data
def augment_data(images, labels):
    return data_augmentation(images, training=True), labels

data_train_augmented = data_train.map(augment_data)

# ==================== ISSUE #2: NO NORMALIZATION ====================
# Add rescaling layer normalize pixel values (0-255 → 0-1)

normalization_layer = layers.Rescaling(1./255)

# Apply normalization
data_train_normalized = data_train_augmented.map(
    lambda x, y: (normalization_layer(x), y))
data_val_normalized = data_val.map(
    lambda x, y: (normalization_layer(x), y))
data_test_normalized = data_test.map(
    lambda x, y: (normalization_layer(x), y))

# Prefetch for better performance
AUTOTUNE = tf.data.AUTOTUNE
data_train_normalized = data_train_normalized.prefetch(buffer_size=AUTOTUNE)
data_val_normalized = data_val_normalized.prefetch(buffer_size=AUTOTUNE)

print("\n✅ Data augmentation and normalization configured")

# ==================== ISSUE #3: WEAK MODEL ARCHITECTURE ====================
# Use Transfer Learning with MobileNetV2

print("\n" + "=" * 70)
print("BUILDING MODEL WITH TRANSFER LEARNING")
print("=" * 70)

# Load pre-trained MobileNetV2
base_model = MobileNetV2(
    input_shape=(img_height, img_width, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model initially
base_model.trainable = False

print(f"Base model: MobileNetV2 with {len(base_model.layers)} layers (frozen)")

# Build complete model
model = keras.Sequential([
    # Input layer
    keras.Input(shape=(img_height, img_width, 3)),
    
    # Base model (pre-trained)
    base_model,
    
    # Custom top layers
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.BatchNormalization(),
    
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    
    # Output layer
    layers.Dense(len(data_cat), activation='softmax')
], name="fruit_vegetable_classifier")

model.summary()

# ==================== ISSUE #4: POOR OPTIMIZER SETTINGS ====================
# Use lower learning rate for transfer learning

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n✅ Model compiled with optimizer: Adam(lr=0.001)")

# ==================== ISSUE #5: NO CALLBACKS ====================
# ================ TRAINING Configutation ========================
# If early stopping or learning rate reduction, we have to Add proper callbacks

print("\n" + "=" * 70)
print("CONFIGURING CALLBACKS")
print("=" * 70)

callbacks = [
    # Save best model
    ModelCheckpoint(
        'Image_classify_best.keras',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    
    # Stop if no improvement
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    
    # Reduce learning rate when stuck
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
]

print("Callbacks configured:")
print("  ✓ ModelCheckpoint - Save best model")
print("  ✓ EarlyStopping - Stop if plateaued for 10 epochs")
print("  ✓ ReduceLROnPlateau - Reduce LR if stuck")
# ================ TRAINING Configutation End ========================
# ==================== TRAINING PHASE 1: FROZEN BASE ====================
print("\n" + "=" * 70)
print("PHASE 1: TRAINING WITH FROZEN BASE MODEL")
print("=" * 70)

history_phase1 = model.fit(
    data_train_normalized,
    validation_data=data_val_normalized,
    epochs=20,
    callbacks=callbacks,
    verbose=1
)

# ==================== TRAINING PHASE 2: FINE-TUNING ====================
print("\n" + "=" * 70)
print("PHASE 2: FINE-TUNING")
print("=" * 70)

# Unfreeze the last 30 layers
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

print(f"Unfrozen last 30 layers of base model")
print(f"Trainable weights: {len(model.trainable_weights)}")

# Recompile with lower learning rate
model.compile(
    optimizer=Adam(learning_rate=0.0001),  # Lower LR for fine-tuning
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history_phase2 = model.fit(
    data_train_normalized,
    validation_data=data_val_normalized,
    epochs=30,
    callbacks=callbacks,
    verbose=1
)

# ==================== EVALUATION ====================
print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

# Load best model
best_model = keras.models.load_model('Image_classify_best.keras')

# Evaluate on test set
test_loss, test_accuracy = best_model.evaluate(data_test_normalized, verbose=0)

print(f"\n📊 FINAL RESULTS:")
print(f"   Test Loss: {test_loss:.4f}")
print(f"   Test Accuracy: {test_accuracy:.2%}")

# Compare with your original results
print(f"\n📈 COMPARISON:")
print(f"   Original Model: ~30-40% accuracy (based on screenshots)")
print(f"   New Model: {test_accuracy:.2%}")
print(f"   Improvement: {(test_accuracy - 0.35) * 100:+.1f} percentage points")

# ==================== PLOT TRAINING HISTORY ====================
print("\n" + "=" * 70)
print("GENERATING TRAINING PLOTS")
print("=" * 70)

# Combine histories
acc = history_phase1.history['accuracy'] + history_phase2.history['accuracy']
val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy']
loss = history_phase1.history['loss'] + history_phase2.history['loss']
val_loss = history_phase1.history['val_loss'] + history_phase2.history['val_loss']

epochs_range = range(len(acc))

plt.figure(figsize=(14, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, 'b-', label='Training Accuracy', linewidth=2)
plt.plot(epochs_range, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
plt.axvline(x=20, color='gray', linestyle='--', label='Fine-tuning starts')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Model Accuracy', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, 'b-', label='Training Loss', linewidth=2)
plt.plot(epochs_range, val_loss, 'r-', label='Validation Loss', linewidth=2)
plt.axvline(x=20, color='gray', linestyle='--', label='Fine-tuning starts')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("✅ Training plots saved to 'training_history.png'")
plt.show()

# ==================== TEST PREDICTION ====================
print("\n" + "=" * 70)
print("TESTING PREDICTIONS")
print("=" * 70)

# Test with an image
test_image_path = 'corn.jpg'  # Update this to  test image

image = tf.keras.utils.load_img(test_image_path, target_size=(img_height, img_width))
img_arr = tf.keras.utils.img_to_array(image)
img_arr = tf.expand_dims(img_arr, 0)  # Create batch
img_arr = img_arr / 255.0  # Normalize

# Predict
predict = best_model.predict(img_arr)
score = tf.nn.softmax(predict[0])

# Get top 5 predictions
top_5_idx = np.argsort(score)[-5:][::-1]

print(f"\n🔍 Predictions for '{test_image_path}':")
print("-" * 70)
for rank, idx in enumerate(top_5_idx, 1):
    print(f"{rank}. {data_cat[idx]:20s} - {score[idx]*100:5.2f}%")

print(f"\n✅ Top prediction: {data_cat[np.argmax(score)]} ({np.max(score)*100:.2f}%)")

# ==================== SAVE FINAL MODEL ====================
best_model.save('Image_classify_final.keras')
print("\n✅ Final model saved to 'Image_classify_final.keras'")

# ==================== SUMMARY OF FIXES ====================
print("\n" + "=" * 70)
print("SUMMARY OF FIXES APPLIED")
print("=" * 70)
print("""
❌ ORIGINAL ISSUES:
1. No data augmentation → Model overfits
2. No pixel normalization → Poor convergence
3. Simple 3-layer CNN → Weak feature extraction
4. No transfer learning → Needs 1000+ images per class
5. No callbacks → No early stopping or LR adjustment
6. Single training phase → Not optimal

✅ FIXES APPLIED:
1. Added data augmentation (flip, rotation, zoom, contrast)
2. Added pixel normalization (0-255 → 0-1)
3. Used MobileNetV2 pre-trained model
4. Transfer learning from ImageNet
5. Added ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
6. Two-phase training (frozen → fine-tuning)

📈 EXPECTED RESULTS:
- Original: 30-40% accuracy
- Improved: 85-95% accuracy
- Confidence: 70-95% for correct predictions
- Top-5 accuracy: >95%
""")

print("=" * 70)
print("TRAINING COMPLETE! 🎉")
print("=" * 70)
print("\nNext steps:")
print("1. Use 'Image_classify_final.keras' in your Streamlit app")
print("2. Test with various images")
print("3. Check the training plots in 'training_history.png'")
