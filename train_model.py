import tensorflow as tf
import matplotlib.pyplot as plt

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Original training shape:", x_train.shape)

# Normalize pixel values
x_train = x_train / 255.0
x_test = x_test / 255.0

# Add channel dimension for CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

print("CNN training shape:", x_train.shape)

# Create CNN model
model = tf.keras.Sequential([

    # Convolution layer
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(28, 28, 1)
    ),

    # Reduce image size
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second convolution layer
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    # Reduce image size again
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Convert image features into one-dimensional data
    tf.keras.layers.Flatten(),

    # Fully connected layer
    tf.keras.layers.Dense(128, activation="relu"),

    # Output layer: 10 digits
    tf.keras.layers.Dense(10, activation="softmax")
])

# Display model structure
model.summary()

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.1
)

# Test model
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test
)

print("CNN Test Accuracy:", test_accuracy)

# Save the trained model
import os

save_path = r"D:\python\HandwrittenDigitRecognizer\digit_recognizer.keras"

model.save(save_path)

print("Model saved at:", save_path)

print("Model saved successfully!")

# Make predictions
predictions = model.predict(x_test)

# Display predictions
plt.figure(figsize=(10, 5))

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(
        x_test[i].reshape(28, 28),
        cmap="gray"
    )

    predicted_label = predictions[i].argmax()
    actual_label = y_test[i]

    plt.title(
        f"Predicted: {predicted_label}\nActual: {actual_label}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()