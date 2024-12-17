import cv2
import os
import time

# Папка для хранения изображений
img_folder = "img"
# Список имен папок
folders = [str(i) for i in range(24, 35)]
images_per_folder = 200  # количество изображений в каждой папке
capture_interval = 0.1  # интервал захвата в секундах


def create_folder(folder_name):
    path = os.path.join(img_folder, folder_name)
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def capture_images():
    cap = cv2.VideoCapture(0)
    folder_index = 0
    current_folder = create_folder(folders[folder_index])

    print("Нажмите 's' для начала записи 200 изображений и 'q' для выхода.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Зеркальное отображение изображения
        mirrored_frame = cv2.flip(frame, 1)

        # Отображение зеркального кадра
        cv2.imshow("Camera", mirrored_frame)
        key = cv2.waitKey(1)

        if key == ord('s'):  # Нажатие 's' для начала захвата
            image_count = 0
            while image_count < images_per_folder:
                ret, frame = cap.read()
                if not ret:
                    break
                mirrored_frame = cv2.flip(frame, 1)

                # Сохранение изображения в текущую папку
                image_name = os.path.join(current_folder, f"image_{image_count + 1}.jpg")
                cv2.imwrite(image_name, mirrored_frame)
                image_count += 1
                print(f"Сохранено изображение: {image_name}")

                # Отображение зеркального кадра и задержка
                cv2.imshow("Camera", mirrored_frame)
                time.sleep(capture_interval)

                if cv2.waitKey(1) == ord('q'):  # Выход по нажатию 'q' во время записи
                    break

            # Переход к следующей папке после 200 изображений
            folder_index += 1
            if folder_index >= len(folders):
                print("Все изображения сохранены.")
                break
            current_folder = create_folder(folders[folder_index])
            print(f"Переключение на папку: {folders[folder_index]} - нажмите 's' для начала записи следующей буквы")

        elif key == ord('q'):  # Выход по нажатию 'q'
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    capture_images()


if __name__ == "__main__":
    main()
