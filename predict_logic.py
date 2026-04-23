import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Load model locally via global context
MODEL_PATH = "model.h5"
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    model = None

classes = ["normal", "osteopenia", "osteoporosis"]

def is_xray(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(img)
    color_diff = np.mean(np.abs(b - g)) + np.mean(np.abs(g - r))
    mean_intensity = np.mean(gray)
    return color_diff < 15 and 50 < mean_intensity < 200

def clean_binary(binary):
    kernel = np.ones((3,3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
    return closing

def generate_gradcam(model, grad_input, original_img, output_path, layer_name="conv2d"):
    try:
        grad_model = tf.keras.models.Model(
            [model.inputs],
            [model.get_layer(layer_name).output, model.output]
        )
    except Exception as e:
        return False

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(grad_input)
        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()

    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)

    # EXACT Match from predict.py:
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

    cv2.imwrite(output_path, superimposed)
    return True

def process_and_predict(image_path, outputs_dir):
    if model is None:
        return {"error": "Model not loaded"}

    img = cv2.imread(image_path)
    if img is None:
        return {"error": f"Cannot read image {image_path}"}

    if not is_xray(img):
        return {"error": "File does not appear to be a valid X-ray image."}

    basename = os.path.basename(image_path)
    roi_path = os.path.join(outputs_dir, f"roi_{basename}")
    processed_path = os.path.join(outputs_dir, f"processed_{basename}")
    gradcam_path = os.path.join(outputs_dir, f"gradcam_{basename}")

    # ROI Extraction (visual only, identically to predict.py)
    h, w = img.shape[:2]
    roi = img[int(h*0.3):int(h*0.85), int(w*0.2):int(w*0.8)]
    cv2.imwrite(roi_path, roi)

    # Use FULL IMAGE for processing and eval as dictated by predict.py
    resized = cv2.resize(img, (224,224))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = clean_binary(binary)
    cv2.imwrite(processed_path, binary)

    binary_input = binary / 255.0
    binary_input = np.expand_dims(binary_input, axis=(0,-1))
    grad_input = gray / 255.0
    grad_input = np.expand_dims(grad_input, axis=(0,-1))

    # Prediction
    pred = model.predict(binary_input)
    class_index = np.argmax(pred)
    prob = np.max(pred)

    result_class = classes[class_index]
    probabilities = {c: float(round(pred[0][i]*100, 2)) for i, c in enumerate(classes)}

    # Generate Grad-CAM using original full image
    has_gradcam = generate_gradcam(model, grad_input, img.copy(), gradcam_path)

    return {
        "prediction": result_class,
        "confidence": float(round(prob * 100, 2)),
        "probabilities": probabilities,
        "roi_filename": os.path.basename(roi_path),
        "processed_filename": os.path.basename(processed_path),
        "gradcam_filename": os.path.basename(gradcam_path) if has_gradcam else None
    }