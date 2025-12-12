import cv2
import numpy as np
import os

def procesar(img):
    img = cv2.resize(img, (100, 100))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.flatten()

X = []
y = []

labels = {
    "manzana": 0,
    "naranja": 1,
    "platano": 2
}

for fruta, label in labels.items():
    ruta = f"dataset/{fruta}"
    for archivo in os.listdir(ruta):
        img = cv2.imread(os.path.join(ruta, archivo))
        if img is not None:
            X.append(procesar(img))
            y.append(label)

X = np.array(X, dtype=np.float32)
y = np.array(y)

knn = cv2.ml.KNearest_create()
knn.train(X, cv2.ml.ROW_SAMPLE, y)

np.save("model.npy", X)
np.save("labels.npy", y)

print("✅ Entrenamiento terminado")
