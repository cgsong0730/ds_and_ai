import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)                                  # 결과 고정
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.2, random_state=42, stratify=y)
X_train = torch.tensor(X_train, dtype=torch.float32)   # 넘파이 → 텐서
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train, y_test = torch.tensor(y_train), torch.tensor(y_test)
loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)

model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
loss_fn = nn.CrossEntropyLoss()                        # 소프트맥스 + 교차 엔트로피
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
print(len(loader))                                     # 1 에포크의 반복 횟수

for epoch in range(1, 51):                  # 50 에포크
    total = 0.0
    for xb, yb in loader:                   # 미니배치 32개씩
        optimizer.zero_grad()               # ① 기울기 초기화
        loss = loss_fn(model(xb), yb)       # ② 순전파 · ③ 손실 계산
        loss.backward()                     # ④ 역전파
        optimizer.step()                    # ⑤ 가중치 갱신
        total += loss.item() * len(xb)
    if epoch % 10 == 0:                     # 10 에포크마다 평균 손실 출력
        print(epoch, round(total / len(X_train), 4))

with torch.no_grad():                       # 평가: 기울기 계산 생략
    pred = model(X_test).argmax(dim=1)      # 점수가 가장 큰 클래스
print("평가 정확도:", round((pred == y_test).float().mean().item(), 3))
