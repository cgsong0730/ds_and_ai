import numpy as np

def iou(a, b): # IoU 계산 예시의 iou()와 같음
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)

def nms(boxes, scores, thr=0.5):
    order = scores.argsort()[::-1] # 점수가 높은 순서
    keep = []
    while len(order) > 0:
        best = order[0]
        keep.append(int(best)) # 가장 높은 박스는 남김
        order = np.array([j for j in order[1:]
                          if iou(boxes[best], boxes[j]) < thr], dtype=int)  # 많이 겹치면 제거
    return keep

boxes = np.array([[40, 30, 330, 270], [20, 10, 310, 250], [70, 50, 360, 285],
                  [90, 20, 390, 260], [150, 140, 440, 295]], dtype=float)
scores = np.array([0.92, 0.85, 0.78, 0.60, 0.55])

print(nms(boxes, scores, thr=0.5))
print([round(float(iou(boxes[0], b)), 2) for b in boxes[1:]]) # 0.92 박스와 나머지 박스의 IoU
