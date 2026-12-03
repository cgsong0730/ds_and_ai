import torch.nn as nn
from torchvision import models

model = models.resnet18(weights=None) # 수업에서는 weights="DEFAULT" (ImageNet 사전학습)
print(sum(p.numel() for p in model.parameters())) # 전체 파라미터 수

for p in model.parameters():
    p.requires_grad = False # 기존 층은 학습하지 않도록 고정
model.fc = nn.Linear(model.fc.in_features, 5) # 마지막 층만 5개 클래스용으로 교체

print(model.fc)
print(sum(p.numel() for p in model.parameters() if p.requires_grad)) # 학습할 파라미터 수
