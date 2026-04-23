import cv2
import os

# ROI function
def extract_roi(img):
    h, w = img.shape[:2]
    roi = img[int(h*0.3):int(h*0.85), int(w*0.2):int(w*0.8)]
    return roi


def process_folder(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for file in os.listdir(input_folder):
        img_path = os.path.join(input_folder, file)

        img = cv2.imread(img_path)
        if img is None:
            continue

        roi = extract_roi(img)

        save_path = os.path.join(output_folder, file)
        cv2.imwrite(save_path, roi)


# 🔥 Process all classes
base_input = "dataset"
base_output = "dataset_roi"

for split in ["train", "val"]:
    for cls in ["normal", "osteopenia", "osteoporosis"]:

        input_folder = os.path.join(base_input, split, cls)
        output_folder = os.path.join(base_output, split, cls)

        process_folder(input_folder, output_folder)

print("✅ ROI dataset created!")