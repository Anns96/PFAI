from flask import Flask, render_template, request
import cv2
import dlib
import numpy as np
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor()
def get_facial_measurements(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    if len(faces) == 0:
        return None, "no face detected"
    for face in faces:
        landmarks = predictor(gray, face)
        coords = np.zeros((68, 2), dtype=int)
        for i in range(68):
            coords[i] = (landmarks.part(i).x, landmarks.part(i).y)
        eye_distance = np.linalg.norm(coords[39] - coords[42])
        nose_length = np.linalg.norm(coords[27] - coords[33])
        mouth_width = np.linalg.norm(coords[48] - coords[54])
        jaw_width = np.linalg.norm(coords[3] - coords[13])
        measurements = {
            "eye distance": round(eye_distance, 2),
            "nose length": round(nose_length, 2),
            "mouth width": round(mouth_width, 2),
            "jaw width": round(jaw_width, 2),
        }
        profile = predict_personality(measurements)
        return measurements, profile
def predict_personality(m):
    ratio = m["eye distance"] / m["mouth width"]
    if ratio > 0.5:
        return "the Campaigner"
    elif ratio > 0.4:
        return "the Architect"
    elif ratio > 0.3:
        return "the Defender"
    else:
        return "the Virtuoso"
@app.route('/')
def index():
    return render_template('index.html')
@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return "no file uploaded", 400
    file = request.files['image']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    measurements, profile = get_facial_measurements(filepath)
    if measurements is None:
        return "face not detected", 400
    return render_template('result.html', image_path=filepath, measurements=measurements, profile=profile)
if __name__ == '__main__':
    app.run(debug=True)
