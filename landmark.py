#landmark.py
import numpy as np
import cv2
import os
import pickle
import mediapipe as mp

# Инициализация MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def get_landmarks_and_labels(image_folders, labels):
    """
    Функция для извлечения landmarks и меток для изображений в указанных папках.
    Возвращает:
        X (numpy.ndarray): Массив с признаками (радиусы и углы) для каждого изображения.
        Y (numpy.ndarray): Массив меток.
    """
    # Матрицы для данных и меток
    X = []
    Y = []

    # Проход по папкам
    for folder, label in zip(image_folders, labels):
        # Считываем все изображения из папки
        for image_name in os.listdir(folder):
            if image_name.endswith(".jpg"):  # Проверка на расширение .jpg
                # Путь к изображению
                image_path = os.path.join(folder, image_name)

                # Открытие изображения
                image = cv2.imread(image_path)
                if image is None:
                    print(f"Не удалось загрузить изображение: {image_path}")
                    continue

                # Преобразуем изображение в RGB
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Обработка изображения с помощью модели Hands
                with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
                    results = hands.process(image_rgb)

                    # Проверка, удалось ли найти landmarks
                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            # Список для хранения координат landmarks
                            landmarks = []

                            # Сбор всех координат
                            for id, landmark in enumerate(hand_landmarks.landmark):
                                h, w, _ = image.shape
                                x, y = int(landmark.x * w), int(landmark.y * h)
                                z = landmark.z  # Получаем координату Z

                                # Добавляем координаты и индекс в список
                                landmarks.append((id, x, y, z))

                            # Найдем центроид (среднее значение всех координат)
                            centroid_x = np.mean([landmark[1] for landmark in landmarks])
                            centroid_y = np.mean([landmark[2] for landmark in landmarks])
                            centroid_z = np.mean([landmark[3] for landmark in landmarks])

                            # Теперь можно посчитать радиусы и углы
                            radii = []  # Радиусы от центроида до каждой точки
                            angles = []  # Углы между точками

                            # Расчет радиусов
                            for _, x, y, z in landmarks:
                                radius = np.sqrt((x - centroid_x) ** 2 + (y - centroid_y) ** 2 + (z - centroid_z) ** 2)
                                radii.append(radius)

                            # Расчет углов между соседними точками
                            for i in range(1, len(landmarks)):
                                x1, y1, z1 = landmarks[i - 1][1:4]
                                x2, y2, z2 = landmarks[i][1:4]
                                angle = np.arccos(((x2 - x1) * (x2 - centroid_x) + (y2 - y1) * (y2 - centroid_y) + (z2 - z1) * (z2 - centroid_z)) /
                                                  (np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2) *
                                                   np.sqrt((x2 - centroid_x) ** 2 + (y2 - centroid_y) ** 2 + (z2 - centroid_z) ** 2)))
                                angles.append(angle)

                            # Преобразуем радиусы и углы в массив признаков
                            features = radii + angles

                            # Добавляем признаки в X
                            X.append(features)

                            # Добавляем метку для каждого изображения
                            Y.append(label)

                    else:
                        print(f"Landmarks не найдены для изображения: {image_path}")

    # Преобразование списков в numpy массивы
    X = np.array(X)
    Y = np.array(Y)

    with open("data.pkl", "wb") as file:
        pickle.dump((X, Y), file)

    return X, Y

if __name__ == "__main__":
    image_folders = [f"img/{i}" for i in range(1, 36)]
    labels = list(range(1, 36))

    print(labels)

    #X, Y = get_landmarks_and_labels(image_folders, labels)

    #print(f"X: {X}")
    #print(f"Y: {Y}")

