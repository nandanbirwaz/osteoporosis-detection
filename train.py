# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# # Data generators (with augmentation for better learning)
# train_gen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=10,
#     zoom_range=0.1,
#     horizontal_flip=True
# )

# val_gen = ImageDataGenerator(rescale=1./255)

# train_data = train_gen.flow_from_directory(
#     "dataset/train",
#     target_size=(224,224),
#     color_mode='grayscale',   # IMPORTANT
#     batch_size=32,
#     class_mode='categorical'
# )

# val_data = val_gen.flow_from_directory(
#     "dataset/val",
#     target_size=(224,224),
#     color_mode='grayscale',
#     batch_size=32,
#     class_mode='categorical'
# )

# # CNN Model
# from tensorflow.keras.layers import Dropout

# model = Sequential([
#     Conv2D(32, (3,3), activation='relu', input_shape=(224,224,1)),
#     MaxPooling2D(),

#     Conv2D(64, (3,3), activation='relu'),
#     MaxPooling2D(),

#     Conv2D(128, (3,3), activation='relu'),
#     MaxPooling2D(),

#     Flatten(),
#     Dense(256, activation='relu'),
#     Dropout(0.5),
#     Dense(3, activation='softmax')
# ])

# model.compile(
#     optimizer='adam',
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# # Train
# model.fit(
#     train_data,
#     validation_data=val_data,
#     epochs=5
# )

# # Save model
# model.save("model.h5")

# print("✅ Training complete")



# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
# from tensorflow.keras.callbacks import EarlyStopping

# # 🔥 Data generators
# train_gen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=10,
#     zoom_range=0.1,
#     horizontal_flip=True
# )

# val_gen = ImageDataGenerator(rescale=1./255)

# # 🔥 USE ROI DATASET
# train_data = train_gen.flow_from_directory(
#     "dataset_roi/train",
#     target_size=(224,224),
#     color_mode='grayscale',
#     batch_size=32,
#     class_mode='categorical'
# )

# val_data = val_gen.flow_from_directory(
#     "dataset_roi/val",
#     target_size=(224,224),
#     color_mode='grayscale',
#     batch_size=32,
#     class_mode='categorical'
# )

# # 🔥 CNN Model
# model = Sequential([
#     Conv2D(32, (3,3), activation='relu', input_shape=(224,224,1)),
#     MaxPooling2D(),

#     Conv2D(64, (3,3), activation='relu'),
#     MaxPooling2D(),

#     Conv2D(128, (3,3), activation='relu'),
#     MaxPooling2D(),

#     Flatten(),
#     Dense(256, activation='relu'),
#     Dropout(0.3),   # 🔥 reduced
#     Dense(3, activation='softmax')
# ])

# model.compile(
#     optimizer='adam',
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# # 🔥 Early stopping
# early_stop = EarlyStopping(
#     monitor='val_loss',
#     patience=3,
#     restore_best_weights=True
# )

# # 🔥 Train
# model.fit(
#     train_data,
#     validation_data=val_data,
#     epochs=10,   # 🔥 increased
#     callbacks=[early_stop]
# )

# # Save model
# model.save("model.h5")

# print("✅ Training complete (ROI model)")



from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# 🔥 Data generators (FULL IMAGE DATASET)
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(rescale=1./255)

# ✅ BACK TO ORIGINAL DATASET (IMPORTANT)
train_data = train_gen.flow_from_directory(
    "dataset/train",
    target_size=(224,224),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical'
)

val_data = val_gen.flow_from_directory(
    "dataset/val",
    target_size=(224,224),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical'
)

# 🔥 CNN Model (slightly improved)
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,1)),
    MaxPooling2D(),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.3),   # balanced dropout
    Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 🔥 Early stopping (important)
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# 🔥 Train (slightly longer)
model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=[early_stop]
)

# Save model
model.save("model.h5")

print("✅ Training complete (FULL IMAGE MODEL)")