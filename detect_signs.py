import cv2
import numpy as np
import tensorflow as tf
import os
import serial
import time

# ==== SERIAL SETUP ====
try:
    ser = serial.Serial('COM4', 9600)  # 🔁 Change COM3 to your ESP32's port
    time.sleep(2)  # Wait for serial to connect
    print("✅ Serial connection established.")
except Exception as e:
    print("❌ Failed to connect to ESP32:", e)
    ser = None

# ==== MODEL SETUP ====
model_path = os.path.join("converted_keras_1", "keras_model.h5")
label_path = os.path.join("converted_keras_1", "labels.txt")

print("📦 Loading model...")
try:
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully.")
except Exception as e:
    print("❌ Failed to load model:", e)
    exit()

print("📄 Loading labels...")
try:
    with open(label_path, "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    print("✅ Labels loaded:", class_names)
except Exception as e:
    print("❌ Failed to load labels:", e)
    exit()

print("🎥 Accessing webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()
print("✅ Webcam accessed.")

# ==== PREDICTION LOOP ====
print("🚀 Starting detection. Press 'q' to quit.")
prev_label = ""
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to grab frame.")
            continue

        image = cv2.resize(frame, (224, 224))
        image = np.expand_dims(image, axis=0)
        image = (image.astype(np.float32) / 127.5) - 1

        predictions = model.predict(image)
        index = np.argmax(predictions[0])
        class_name = class_names[index]
        confidence = predictions[0][index]

        # Show only if confidence > threshold
        if confidence > 0.8 and class_name != prev_label:
            prev_label = class_name
            print(f"🖐 Detected: {class_name} ({confidence*100:.2f}%)")
            if ser:
                ser.write((class_name + "\n").encode())  # 🔁 Send to ESP32

        # Display on frame
        display_text = f"{class_name} ({confidence * 100:.2f}%)"
        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("Sign Language Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Exiting...")
            break
except KeyboardInterrupt:
    print("⛔ Interrupted by user.")
finally:
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
    print("🧹 Resources released. Goodbye!")
