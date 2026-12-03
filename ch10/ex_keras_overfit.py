import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # 텐서플로 로그 숨김
import keras
from keras import layers
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

keras.utils.set_random_seed(42)
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.2, random_state=42, stratify=y)
model = keras.Sequential([
    keras.Input(shape=(64,)),
    layers.Dense(256, activation="relu"), layers.Dropout(0.3),  # 뉴런 30%를 무작위로 끔
    layers.Dense(256, activation="relu"), layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,      # 10 에포크 동안
                                     restore_best_weights=True)            # 개선 없으면 멈춤
history = model.fit(X_train, y_train, epochs=200, batch_size=32,
                    validation_split=0.2, callbacks=[stop], verbose=0)
print(len(history.history["loss"]), round(model.evaluate(X_test, y_test, verbose=0)[1], 3))
