import numpy as np
from skimage import data

def conv2d(img, k): # 패딩 0, 스트라이드 1
    H, W = img.shape
    kh, kw = k.shape
    out = np.zeros((H - kh + 1, W - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (img[i:i + kh, j:j + kw] * k).sum() # 곱해서 모두 더함
    return out

x = np.array([[1, 1, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1],
              [0, 0, 1, 1, 0], [0, 1, 1, 0, 0]])
k = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) # 세로 에지 필터

print(conv2d(x, k).astype(int))
coins = data.coins() / 255.0 # 동전 이미지
print(coins.shape, conv2d(coins, k).shape) # 크기가 2씩 줄어듦
