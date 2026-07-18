import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

# Load the trained CNN model
model = tf.keras.models.load_model("digit_recognizer.keras")

# Create the main window
window = tk.Tk()
window.title("Handwritten Digit Recognizer")

# Create drawing canvas
canvas = tk.Canvas(
    window,
    width=280,
    height=280,
    bg="black"
)

canvas.pack()

# Create an image for drawing
image = Image.new("L", (280, 280), 0)
draw = ImageDraw.Draw(image)

# Draw when mouse moves
def draw_digit(event):

    x = event.x
    y = event.y

    # Draw white line on canvas
    canvas.create_oval(
        x - 10,
        y - 10,
        x + 10,
        y + 10,
        fill="white",
        outline="white"
    )

    # Draw on image
    draw.ellipse(
        (x - 10, y - 10, x + 10, y + 10),
        fill=255
    )

# Connect mouse movement to drawing
canvas.bind("<B1-Motion>", draw_digit)

# Predict digit
def predict_digit():

    # Resize image to MNIST size
    resized_image = image.resize((28, 28))

    # Convert image to NumPy array
    img_array = np.array(resized_image)

    # Normalize pixels
    img_array = img_array / 255.0

    # Add dimensions for CNN
    img_array = img_array.reshape(1, 28, 28, 1)

    # Make prediction
    prediction = model.predict(img_array, verbose=0)

    # Find predicted digit
    predicted_digit = np.argmax(prediction)

    # Display result
    result_label.config(
        text=f"Predicted Digit: {predicted_digit}"
    )

# Clear drawing
def clear_canvas():

    canvas.delete("all")

    draw.rectangle(
        (0, 0, 280, 280),
        fill=0
    )

    result_label.config(
        text="Draw a digit"
    )

# Predict button
predict_button = tk.Button(
    window,
    text="Predict",
    command=predict_digit
)

predict_button.pack()

# Clear button
clear_button = tk.Button(
    window,
    text="Clear",
    command=clear_canvas
)

clear_button.pack()

# Result label
result_label = tk.Label(
    window,
    text="Draw a digit",
    font=("Arial", 20)
)

result_label.pack()

# Start application
window.mainloop()