import numpy as np

x = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37]) # 무게(1,000파운드)
y = np.array([18, 15, 18, 16, 15, 14, 24]) # 연비(mpg)
w, b = 0.0, 0.0                    # 파라미터 초기값
lr = 0.05                          # 학습률

for epoch in range(1, 5001):
    y_hat = w * x + b              # ① 예측 (순전파)
    err = y_hat - y
    loss = (err ** 2).mean()       # ② 손실 (MSE)
    dw = 2 * (err * x).mean()      # ③ 기울기 ∂L/∂w
    db = 2 * err.mean()            #    기울기 ∂L/∂b
    w -= lr * dw                   # ④ 경사하강법 갱신
    b -= lr * db
    if epoch in (1, 100, 1000, 5000):
        print(epoch, round(loss, 3), round(w, 2), round(b, 2))
