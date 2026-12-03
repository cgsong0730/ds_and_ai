import numpy as np

x = np.array([[1, 3, 2, 1],
              [4, 4, 5, 0],
              [3, 1, 0, 2],
              [2, 2, 1, 5]])
blocks = x.reshape(2, 2, 2, 2) # 2×2 영역으로 나눔 (행블록, 행, 열블록, 열)
print(blocks.max(axis=(1, 3))) # 최대 풀링
print(blocks.mean(axis=(1, 3))) # 평균 풀링

def out_size(n, k, p=0, s=1): # 출력 크기 = (n + 2p - k) / s + 1
    return (n + 2 * p - k) // s + 1
print(out_size(5, 3), out_size(5, 3, p=1), out_size(5, 3, s=2), out_size(224, 7, p=3, s=2))
