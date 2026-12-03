import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0, y, test_size=0.2, random_state=42, stratify=y)
X_train = torch.tensor(X_train, dtype=torch.float32).reshape(-1, 1, 8, 8)  # (N, 채널, 높이, 너비)
X_test = torch.tensor(X_test, dtype=torch.float32).reshape(-1, 1, 8, 8)
y_train, y_test = torch.tensor(y_train), torch.tensor(y_test)
print(X_train.shape)

model = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 8×8 → 4×4
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 4×4 → 2×2
    nn.Flatten(),
    nn.Linear(32 * 2 * 2, 10))                                                # 클래스 10개

print(sum(p.numel() for p in model.parameters()))

x = X_test[:1]
shapes = []
for layer in model:                                       # 층을 지날 때마다 출력 크기(채널, 높이, 너비) 확인
    x = layer(x)
    shapes.append(tuple(x.shape[1:]))
print(shapes)
