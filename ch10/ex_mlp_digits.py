from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = load_digits(return_X_y=True) # (1797, 64)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.2, random_state=42, stratify=y) # 0~16 → 0~1

mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=42)
mlp.fit(X_train, y_train)

print(round(mlp.score(X_train, y_train), 3), round(mlp.score(X_test, y_test), 3))
print([w.shape for w in mlp.coefs_]) # 층별 가중치 행렬 크기
print(mlp.predict_proba(X_test[:1]).round(3)) # 클래스별 확률
