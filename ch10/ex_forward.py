import numpy as np

relu = lambda z: np.maximum(0, z)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

W1 = np.array([[0.5, -0.6],     # x1 → (h1, h2)
               [0.2,  0.1]])    # x2 → (h1, h2)
b1 = np.array([0.1, 0.2])
W2 = np.array([[0.8], [-0.5]])  # (h1, h2) → y_hat
b2 = np.array([-0.3])

X = np.array([[1.0, 2.0],       # 데이터 3개를 한 번에 계산
              [0.0, 1.0],
              [2.0, 0.5]])
H = relu(X @ W1 + b1)           # 은닉층: (3, 2) @ (2, 2) → (3, 2)
y_hat = sigmoid(H @ W2 + b2)    # 출력층: (3, 2) @ (2, 1) → (3, 1)
print(H.round(2))
print(y_hat.round(3))
