# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model

# # Load trained model
# model = load_model("model.h5")

# # Class labels (must match your dataset folder names)
# classes = ["normal", "osteopenia", "osteoporosis"]

# # 🔥 Preprocessing function (VERY IMPORTANT)
# def preprocess_image(path):
#     img = cv2.imread(path)

#     # Resize (same as training)
#     img = cv2.resize(img, (224,224))

#     # Convert to grayscale
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Convert to binary (match your dataset style)
#     _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

#     # Normalize
#     binary = binary / 255.0

#     # Expand dimensions for model
#     binary = np.expand_dims(binary, axis=(0,-1))

#     return binary


# # 👉 GIVE YOUR IMAGE NAME HERE
# image_path = "test.jpg"

# # Preprocess image
# img = preprocess_image(image_path)

# # Predict
# pred = model.predict(img)
# class_index = np.argmax(pred)
# prob = np.max(pred)

# result = classes[class_index]

# print("\n===== RESULT =====")
# print("Prediction:", result)
# print("Confidence:", prob)






# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model

# # Load trained model
# model = load_model("model.h5")

# # Class labels (must match dataset folder order)
# classes = ["normal", "osteopenia", "osteoporosis"]


# # 🔥 NEW: Clean binary function
# def clean_binary(binary):
#     kernel = np.ones((3,3), np.uint8)

#     # Remove noise
#     opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

#     # Fill small gaps
#     closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)

#     return closing


# # 🔥 UPDATED Preprocessing
# def preprocess_image(path):
#     img = cv2.imread(path)

#     # Resize (same as training)
#     img = cv2.resize(img, (224,224))

#     # Convert to grayscale
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # 🔥 Better threshold (Otsu instead of fixed 127)
#     _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     # 🔥 Clean noise
#     binary = clean_binary(binary)

#     # Normalize
#     binary = binary / 255.0

#     # Expand dimensions for model (224,224,1)
#     binary = np.expand_dims(binary, axis=(0,-1))

#     return binary


# # 👉 GIVE YOUR IMAGE NAME HERE
# image_paths = ["test3.jpg"]  # You can test multiple images by changing this to a list and looping through it

# for image_path in image_paths:
#     # Preprocess image
#     img = preprocess_image(image_path)

# # Predict
# pred = model.predict(img)
# class_index = np.argmax(pred)
# prob = np.max(pred)

# result = classes[class_index]
# print("\nClass Probabilities:")
# for i, c in enumerate(classes):
#     print(f"{c}: {round(pred[0][i]*100,2)}%")

# print("\n===== RESULT =====")
# print("Prediction:", result)
# print("Confidence:", round(prob * 100, 2), "%")



# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model

# # Load trained model
# model = load_model("model.h5")

# # Class labels (must match dataset folder order)
# classes = ["normal", "osteopenia", "osteoporosis"]


# # 🔥 Clean binary function
# def clean_binary(binary):
#     kernel = np.ones((3,3), np.uint8)

#     opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
#     closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)

#     return closing


# # 🔥 UPDATED Preprocessing (with ROI for demo)
# def preprocess_image(path):
#     img = cv2.imread(path)

#     # 🔥 ROI extraction (ONLY for visualization)
#     h, w = img.shape[:2]
#     roi = img[int(h*0.3):int(h*0.85), int(w*0.2):int(w*0.8)]
#     cv2.imwrite(f"roi_{path}", roi)  # save ROI image

#     # ⚠️ Use FULL image for prediction
#     img = cv2.resize(img, (224,224))

#     # Grayscale
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Otsu threshold
#     _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     # Clean noise
#     binary = clean_binary(binary)

#     # Save processed image (for demo)
#     cv2.imwrite(f"processed_{path}", binary)

#     # Normalize
#     binary = binary / 255.0

#     # Expand dims
#     binary = np.expand_dims(binary, axis=(0,-1))

#     return binary


# # 👉 Images list
# image_paths = ["test3.jpg"]  # add more if needed


# # 🔥 LOOP CORRECTED
# for image_path in image_paths:
#     print("\nProcessing:", image_path)

#     # Preprocess
#     img = preprocess_image(image_path)

#     # Predict
#     pred = model.predict(img)
#     class_index = np.argmax(pred)
#     prob = np.max(pred)

#     result = classes[class_index]

#     # Show all probabilities
#     print("\nClass Probabilities:")
#     for i, c in enumerate(classes):
#         print(f"{c}: {round(pred[0][i]*100,2)}%")

#     print("\n===== RESULT =====")
#     print("Prediction:", result)
#     print("Confidence:", round(prob * 100, 2), "%")


# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 🔥 cleaner output

# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model

# # Load trained model
# model = load_model("model.h5")

# # Class labels (must match dataset folder order)
# classes = ["normal", "osteopenia", "osteoporosis"]


# # 🔥 Clean binary function
# def clean_binary(binary):
#     kernel = np.ones((3,3), np.uint8)
#     opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
#     closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
#     return closing


# # 🔥 Preprocessing (with ROI for visualization)
# def preprocess_image(path):
#     img = cv2.imread(path)

#     # ❌ Handle error
#     if img is None:
#         print(f"❌ Error: Cannot read image {path}")
#         return None

#     # 🔥 ROI 
#     h, w = img.shape[:2]
#     roi = img[int(h*0.3):int(h*0.85), int(w*0.2):int(w*0.8)]
#     cv2.imwrite(f"roi_{path}", roi)

#     # 🔥 FULL image used for prediction
#     img = cv2.resize(img, (224,224))

#     # Grayscale
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Otsu threshold
#     _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     # Clean noise
#     binary = clean_binary(binary)

#     # Save processed image (for demo)
#     cv2.imwrite(f"processed_{path}", binary)

#     # Normalize
#     binary = binary / 255.0

#     # Expand dims (224,224,1)
#     binary = np.expand_dims(binary, axis=(0,-1))

#     return binary


# # 👉 Add your test images here
# image_paths = ["image.jpg"]


# # 🔥 Prediction loop
# for image_path in image_paths:
#     print("\nProcessing:", image_path)

#     img = preprocess_image(image_path)
#     if img is None:
#         continue

#     pred = model.predict(img)
#     class_index = np.argmax(pred)
#     prob = np.max(pred)

#     result = classes[class_index]

#     # 🔥 Show all probabilities
#     print("\nClass Probabilities:")
#     for i, c in enumerate(classes):
#         print(f"{c}: {round(pred[0][i]*100,2)}%")

#     print("\n===== RESULT =====")
#     print("Prediction:", result)
#     print("Confidence:", round(prob * 100, 2), "%")


# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # cleaner output

# import cv2
# import numpy as np
# from tensorflow.keras.models import load_model

# # Load trained model
# model = load_model("model.h5")

# # Class labels
# classes = ["normal", "osteopenia", "osteoporosis"]


# # 🔥 X-ray validation function
# def is_xray(img):
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     b, g, r = cv2.split(img)
#     color_diff = np.mean(np.abs(b - g)) + np.mean(np.abs(g - r))

#     mean_intensity = np.mean(gray)

#     if color_diff < 15 and 50 < mean_intensity < 200:
#         return True
#     return False


# # 🔥 Clean binary function
# def clean_binary(binary):
#     kernel = np.ones((3,3), np.uint8)
#     opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
#     closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
#     return closing


# # 🔥 Preprocessing (with ROI + validation)
# def preprocess_image(path):
#     img = cv2.imread(path)

#     # ❌ File error check
#     if img is None:
#         print(f"❌ Error: Cannot read image {path}")
#         return None

#     # 🔥 X-ray validation
#     if not is_xray(img):
#         print(f"❌ {path} is NOT a valid X-ray image")
#         return None

#     # 🔥 ROI (for visualization only)
#     h, w = img.shape[:2]
#     roi = img[int(h*0.3):int(h*0.85), int(w*0.2):int(w*0.8)]
#     cv2.imwrite(f"roi_{path}", roi)

#     # 🔥 FULL image used for prediction
#     img = cv2.resize(img, (224,224))

#     # Grayscale
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     # Otsu threshold
#     _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     # Clean noise
#     binary = clean_binary(binary)

#     # Save processed image
#     cv2.imwrite(f"processed_{path}", binary)

#     # Normalize
#     binary = binary / 255.0

#     # Expand dims
#     binary = np.expand_dims(binary, axis=(0,-1))

#     return binary


# # 👉 Test images
# image_paths = ["test.jpg"]


# # 🔥 Prediction loop
# for image_path in image_paths:
#     print("\nProcessing:", image_path)

#     img = preprocess_image(image_path)
#     if img is None:
#         continue

#     pred = model.predict(img)
#     class_index = np.argmax(pred)
#     prob = np.max(pred)

#     result = classes[class_index]

#     # Show all probabilities
#     print("\nClass Probabilities:")
#     for i, c in enumerate(classes):
#         print(f"{c}: {round(pred[0][i]*100,2)}%")

#     print("\n===== RESULT =====")
#     print("Prediction:", result)
#     print("Confidence:", round(prob * 100, 2), "%")


# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# import cv2
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras.models import load_model

# # Load model
# model = load_model("model.h5")

# classes = ["normal", "osteopenia", "osteoporosis"]


# # 🔥 X-ray validation
# def is_xray(img):
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#     b, g, r = cv2.split(img)
#     color_diff = np.mean(np.abs(b - g)) + np.mean(np.abs(g - r))

#     mean_intensity = np.mean(gray)

#     return color_diff < 15 and 50 < mean_intensity < 200


# # 🔥 Clean binary
# def clean_binary(binary):
#     kernel = np.ones((3,3), np.uint8)
#     opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
#     closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
#     return closing


# # 🔥 Grad-CAM function
# def generate_gradcam(model, img, original_img, layer_name="conv2d_2"):
#     grad_model = tf.keras.models.Model(
#         [model.inputs],
#         [model.get_layer(layer_name).output, model.output]
#     )

#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(img)
#         class_index = tf.argmax(predictions[0])
#         loss = predictions[:, class_index]

#     grads = tape.gradient(loss, conv_outputs)
#     pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

#     conv_outputs = conv_outputs[0]
#     heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
#     heatmap = tf.squeeze(heatmap)

#     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
#     heatmap = heatmap.numpy()

#     heatmap = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
#     heatmap = np.uint8(255 * heatmap)
#     heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

#     superimposed = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)

#     cv2.imwrite("gradcam.jpg", superimposed)
#     print("🔥 Grad-CAM saved as gradcam.jpg")


# # 🔥 Preprocessing
# def preprocess_image(path):
#     img = cv2.imread(path)

#     if img is None:
#         print(f"❌ Error: Cannot read image {path}")
#         return None

#     if not is_xray(img):
#         print(f"❌ {path} is NOT a valid X-ray image")
#         return None

#     # ROI (visual only)
#     h, w = img.shape[:2]
#     roi = img[int(h*0.3):int(h*0.85), int(w*0.2):int(w*0.8)]
#     cv2.imwrite(f"roi_{path}", roi)

#     # Full image for prediction
#     resized = cv2.resize(img, (224,224))
#     gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

#     _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#     binary = clean_binary(binary)

#     cv2.imwrite(f"processed_{path}", binary)

#     binary = binary / 255.0
#     binary = np.expand_dims(binary, axis=(0,-1))

#     return binary


# # 👉 Test images
# image_paths = ["test.jpg"]


# # 🔥 Prediction loop
# for image_path in image_paths:
#     print("\nProcessing:", image_path)

#     original_img = cv2.imread(image_path)

#     img = preprocess_image(image_path)
#     if img is None:
#         continue

#     pred = model.predict(img)
#     class_index = np.argmax(pred)
#     prob = np.max(pred)

#     result = classes[class_index]

#     print("\nClass Probabilities:")
#     for i, c in enumerate(classes):
#         print(f"{c}: {round(pred[0][i]*100,2)}%")

#     print("\n===== RESULT =====")
#     print("Prediction:", result)
#     print("Confidence:", round(prob * 100, 2), "%")

#     # 🔥 Generate Grad-CAM
#     generate_gradcam(model, img, original_img)


import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load model
model = load_model("model.h5")

classes = ["normal", "osteopenia", "osteoporosis"]


# 🔥 X-ray validation
def is_xray(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(img)
    color_diff = np.mean(np.abs(b - g)) + np.mean(np.abs(g - r))
    mean_intensity = np.mean(gray)
    return color_diff < 15 and 50 < mean_intensity < 200


# 🔥 Clean binary
def clean_binary(binary):
    kernel = np.ones((3,3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    return closing


# 🔥 PROPER Grad-CAM (fixed)
def generate_gradcam(model, grad_input, original_img, layer_name="conv2d"):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(grad_input)
        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()

    # Weight channels
    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)

    # 🔥 Better normalization
    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-8)

    # 🔥 Remove weak noise
    heatmap = np.where(heatmap > 0.3, heatmap, 0)

    # Resize
    original_img = cv2.resize(original_img, (224,224))
    heatmap = cv2.resize(heatmap, (224,224))

    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # 🔥 Better overlay
    superimposed = cv2.addWeighted(original_img, 0.7, heatmap, 0.6, 0)

    cv2.imwrite("gradcam.jpg", superimposed)
    print("🔥 Grad-CAM saved (improved explainable output)")


# 🔥 Preprocessing
def preprocess_image(path):
    img = cv2.imread(path)

    if img is None:
        print(f"❌ Error: Cannot read image {path}")
        return None, None

    if not is_xray(img):
        print(f"❌ {path} is NOT a valid X-ray image")
        return None, None

    # ROI (visual only)
    h, w = img.shape[:2]
    roi = img[int(h*0.3):int(h*0.85), int(w*0.2):int(w*0.8)]
    cv2.imwrite(f"roi_{path}", roi)

    resized = cv2.resize(img, (224,224))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Binary for prediction
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = clean_binary(binary)

    cv2.imwrite(f"processed_{path}", binary)

    # Model input (binary)
    binary_input = binary / 255.0
    binary_input = np.expand_dims(binary_input, axis=(0,-1))

    # 🔥 Grad-CAM input (grayscale)
    grad_input = gray / 255.0
    grad_input = np.expand_dims(grad_input, axis=(0,-1))

    return binary_input, grad_input


# 👉 Test images
image_paths = ["test3.jpg"]


# 🔥 Prediction loop
for image_path in image_paths:
    print("\nProcessing:", image_path)

    original_img = cv2.imread(image_path)

    img, grad_input = preprocess_image(image_path)
    if img is None:
        continue

    pred = model.predict(img)
    class_index = np.argmax(pred)
    prob = np.max(pred)

    result = classes[class_index]

    print("\nClass Probabilities:")
    for i, c in enumerate(classes):
        print(f"{c}: {round(pred[0][i]*100,2)}%")

    print("\n===== RESULT =====")
    print("Prediction:", result)
    print("Confidence:", round(prob * 100, 2), "%")

    # 🔥 Grad-CAM (Explainable AI)
    generate_gradcam(model, grad_input, original_img)