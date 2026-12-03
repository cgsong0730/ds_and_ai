import numpy as np
import torch

a = np.array([[1.0, 2.0], [3.0, 4.0]])
t = torch.tensor(a, dtype=torch.float32)    # 넘파이 → 텐서
print(t.shape, t.dtype)
print((t @ t).numpy())                      # 행렬 곱 후 텐서 → 넘파이
print(torch.cuda.is_available())            # GPU 사용 가능 여부
