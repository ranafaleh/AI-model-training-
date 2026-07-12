# AI-model-training-
we train ai models to distinguish between different images this method can be used in computer vision projects  
 # python script 
 
import tf_keras as tk
from PIL import Image, ImageOps
import numpy as np

model = tk.models.load_model(
    "/content/keras_model.h5",
    compile=False
)


import tf_keras as tk
from PIL import Image, ImageOps
import numpy as np


np.set_printoptions(suppress=True)


model = tk.models.load_model(
    "/content/keras_model.h5",
    compile=False
)


with open("/content/labels.txt", "r", encoding="utf-8") as file:
    class_names = file.readlines()


data = np.ndarray(
    shape=(1, 224, 224, 3),
    dtype=np.float32
)


image_path = "/content/lc11.jpg"


image = Image.open(image_path).convert("RGB")


image = ImageOps.fit(
    image,
    (224, 224),
    Image.Resampling.LANCZOS
)


image_array = np.asarray(image)


normalized_image_array = (
    image_array.astype(np.float32) / 127.5
) - 1

data[0] = normalized_image_array


prediction = model.predict(data)


index = np.argmax(prediction)


class_name = class_names[index].strip()
confidence_score = float(prediction[0][index])

print("Prediction values:", prediction)
print("Predicted class:", class_name)
print("Confidence:", round(confidence_score * 100, 2), "%")
