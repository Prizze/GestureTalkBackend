import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Загрузка данных
with open("data.pkl", "rb") as file:
    X, Y = pickle.load(file)

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Обучение модели
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Оценка модели
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy}")

# Сохранение модели
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)