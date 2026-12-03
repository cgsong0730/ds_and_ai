import torch

x, y = torch.tensor(2.0), torch.tensor(10.0)
w = torch.tensor(3.0, requires_grad=True)  # 기울기를 추적할 파라미터
b = torch.tensor(1.0, requires_grad=True)

z = w * x + b                    # 순전파
loss = (y - z) ** 2              # 손실
loss.backward()                  # 역전파: 기울기 자동 계산

print(z.item(), loss.item())
print(w.grad.item(), b.grad.item())
