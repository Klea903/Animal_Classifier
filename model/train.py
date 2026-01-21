import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os

print("Loading CIFAR-10 dataset...")
# Load CIFAR-10
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# Filter only cat (3) and dog (5)
print("Filtering cats and dogs...")
train_mask = np.isin(y_train, [3, 5]).flatten()
test_mask = np.isin(y_test, [3, 5]).flatten()

x_train_filtered = x_train[train_mask]
y_train_filtered = y_train[train_mask]
x_test_filtered = x_test[test_mask]
y_test_filtered = y_test[test_mask]

# Convert labels: cat (3) -> 0, dog (5) -> 1
y_train_binary = (y_train_filtered == 5).astype(np.float32)
y_test_binary = (y_test_filtered == 5).astype(np.float32)

# Normalize pixel values to [0, 1]
x_train_norm = x_train_filtered.astype('float32') / 255.0
x_test_norm = x_test_filtered.astype('float32') / 255.0

# Split training into train and validation
split_idx = int(0.8 * len(x_train_norm))
x_val = x_train_norm[split_idx:]
y_val = y_train_binary[split_idx:]
x_train_final = x_train_norm[:split_idx]
y_train_final = y_train_binary[:split_idx]

print(f"Training samples: {len(x_train_final)}")
print(f"Validation samples: {len(x_val)}")
print(f"Test samples: {len(x_test_norm)}")

# Data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Build CNN model
print("\nBuilding model...")
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    data_augmentation,
    
    # First conv block
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    
    # Second conv block
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    
    # Third conv block
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.4),
    
    # Dense layers
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Callbacks
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=0.00001
)

# Train the model
print("\nTraining model...")
history = model.fit(
    x_train_final, y_train_final,
    batch_size=64,
    epochs=50,
    validation_data=(x_val, y_val),
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Evaluate on test set
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(x_test_norm, y_test_binary, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test loss: {test_loss:.4f}")

# Predictions for confusion matrix
y_pred_prob = model.predict(x_test_norm)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

# Confusion matrix
cm = confusion_matrix(y_test_binary, y_pred)
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test_binary, y_pred, target_names=['Cat', 'Dog']))

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('model/training_history.png')
print("\nTraining history saved to model/training_history.png")

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Cat', 'Dog'], 
            yticklabels=['Cat', 'Dog'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('model/confusion_matrix.png')
print("Confusion matrix saved to model/confusion_matrix.png")

# Save the model
os.makedirs('model/saved_model', exist_ok=True)
model.save('model/saved_model/cat_dog_classifier.h5')
print("\nModel saved to model/saved_model/cat_dog_classifier.h5")

# Save training metrics
with open('model/saved_model/metrics.txt', 'w') as f:
    f.write(f"Test Accuracy: {test_acc:.4f}\n")
    f.write(f"Test Loss: {test_loss:.4f}\n")
    f.write(f"\nConfusion Matrix:\n{cm}\n")
    f.write(f"\nClassification Report:\n")
    f.write(classification_report(y_test_binary, y_pred, target_names=['Cat', 'Dog']))

print("\nTraining complete! Model and metrics saved.")  