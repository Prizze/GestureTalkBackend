from flask import Flask, request, jsonify
import pickle
import numpy as np
import json

app = Flask(__name__)

# Загрузка модели
with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"}), 200

def extract_features(landmarks):

    #Преобразует landmarks (список координат x, y, z) в признаки

    # Находим центроид
    centroid_x = np.mean([landmark[0] for landmark in landmarks])
    centroid_y = np.mean([landmark[1] for landmark in landmarks])
    centroid_z = np.mean([landmark[2] for landmark in landmarks])
    radii = []
    angles = []
    for x, y, z in landmarks:
        radius = np.sqrt((x - centroid_x) ** 2 + (y - centroid_y) ** 2 + (z - centroid_z) ** 2)
        radii.append(radius)
    for i in range(1, len(landmarks)):
        x1, y1, z1 = landmarks[i - 1][0:3]
        x2, y2, z2 = landmarks[i][0:3]
        angle = np.arccos(
            ((x2 - x1) * (x2 - centroid_x) + (y2 - y1) * (y2 - centroid_y) + (z2 - z1) * (z2 - centroid_z)) /
            (np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2) *
             np.sqrt((x2 - centroid_x) ** 2 + (y2 - centroid_y) ** 2 + (z2 - centroid_z) ** 2)))
        angles.append(angle)
    # Преобразуем радиусы и углы в массив признаков
    features = np.concatenate([radii, angles])
    # Преобразуем радиусы и углы в единый массив признаков
    return features

@app.route("/predict", methods=["POST"])
def predict():
    try:
        np.set_printoptions(precision=2, suppress=True)
        # Получаем данные из запроса
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data provided"}), 400

        input_data = data['input']
        image_width = data['image_width']
        image_height = data['image_height']

        # Преобразуем список координат в numpy массив
        input_data = np.array(input_data, dtype=np.float32)
        input_data[:, 0] = input_data[:, 0] * image_width  # Масштабируем x на ширину
        input_data[:, 1] = input_data[:, 1] * image_height  # Масштабируем y на высоту


        # Преобразуем данные в признаки (пример: радиусы и углы)
        features = extract_features(input_data)

        # Преобразуем в двумерный массив (требуется моделью)
        features = features.reshape(1, -1)

        probabilities = model.predict_proba(features)

        # Получаем максимальную вероятность и соответствующий класс
        max_prob = np.max(probabilities)
        predicted_class = np.argmax(probabilities)
        print(f"MAX_PROB: {max_prob}")

        if predicted_class==30:
            print (input_data[4][0] - input_data[8][0])
            if (input_data[4][0] - input_data[8][0] > 50):
                predicted_class = 33

        if (predicted_class == 29):
            print(input_data[8][1] - input_data[4][1])
            if (input_data[8][1] - input_data[4][1] > 50):
                predicted_class = 3

        if (predicted_class == 16):
            print(input_data[5][0] - input_data[8][0])
            if (input_data[5][0] - input_data[8][0] > 5):
                predicted_class = 12


        if max_prob >= 0.5:
            print(f"PREDICTED_CLASS_IF_PROB: {predicted_class}")
            return jsonify({"prediction": [int(predicted_class)], "confidence": max_prob})
        else:
            return jsonify({"prediction": [-1], "confidence": max_prob})

    except Exception as e:
        return jsonify({"error": str(e)}), 500



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
