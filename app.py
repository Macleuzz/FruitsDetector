from flask import Flask, render_template, Response
import cv2
import numpy as np

app = Flask(__name__)

# Abrir cámara
camara = cv2.VideoCapture(0)

# Cargar modelo entrenado
X = np.load("model.npy")
y = np.load("labels.npy")

knn = cv2.ml.KNearest_create()
knn.train(X, cv2.ml.ROW_SAMPLE, y)

# Precios
frutas = {
    0: ("Manzana", "S/. 3.50"),
    1: ("Naranja", "S/. 4.30"),
    2: ("Platano", "S/. 1.50")
}

def procesar(img):
    img = cv2.resize(img, (100, 100))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.flatten()

def generar_frames():
    while True:
        ok, frame = camara.read()
        if not ok:
            break

        sample = procesar(frame).astype(np.float32)
        _, result, _, _ = knn.findNearest(sample.reshape(1, -1), 1)
        clase = int(result[0][0])

        nombre, precio = frutas[clase]

        cv2.putText(frame, f"{nombre} - {precio}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(generar_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
