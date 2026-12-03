import torch
import torch.nn as nn

torch.manual_seed(42)
model = nn.Sequential(
    nn.Linear(64, 32),   # 입력층 → 은닉층: 64×32 + 32개
    nn.ReLU(),           # 은닉층의 활성화 함수
    nn.Linear(32, 10))   # 은닉층 → 출력층: 32×10 + 10개
print(model)
print(sum(p.numel() for p in model.parameters()))
