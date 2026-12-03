import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, keras
from keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_test = X_train.reshape(-1, 8, 8, 1), X_test.reshape(-1, 8, 8, 1)
keras.utils.set_random_seed(42)

def shift(imgs, dx, dy=0): # 이미지를 (dx, dy)픽셀 이동, 빈 곳은 0
    out = np.zeros_like(imgs)
    H, W = imgs.shape[1:3]
    ys, yd = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0))
    xs, xd = slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0))
    out[:, ys, xs] = imgs[:, yd, xd]
    return out

model = keras.Sequential([
    keras.Input(shape=(8, 8, 1)),
    layers.RandomTranslation(0.125, 0.125, fill_mode="constant", fill_value=0.0), # 데이터 증강: 최대 1픽셀 이동
    layers.Conv2D(16, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
    layers.Flatten(), layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)
print("원본:", round(model.evaluate(X_test, y_test, verbose=0)[1], 3))
accs = [model.evaluate(shift(X_test, *d), y_test, verbose=0)[1] for d in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
print("이동:", round(float(np.mean(accs)), 3))
