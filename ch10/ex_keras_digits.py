import keras
from keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

keras.utils.set_random_seed(42)                       # 결과 고정
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.2, random_state=42, stratify=y)
model = keras.Sequential([
    keras.Input(shape=(64,)),                         # 입력층: 피쳐 64개
    layers.Dense(32, activation="relu"),              # 은닉층
    layers.Dense(10, activation="softmax")])          # 출력층: 클래스 10개
model.compile(optimizer="adam",                       # 옵티마이저
              loss="sparse_categorical_crossentropy", # 손실 함수
              metrics=["accuracy"])                   # 평가 지표
history = model.fit(X_train, y_train, epochs=50, batch_size=32,
                    validation_split=0.2, verbose=0)  # 20%는 검증용
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("평가 정확도:", round(acc, 3))
