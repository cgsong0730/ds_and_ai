def iou(a, b): # 박스 = (x1, y1, x2, y2)
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1) # 교집합 넓이
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter) # 교집합 / 합집합
truth = (1, 1, 7, 7)
print(round(iou(truth, (5.2, 3.52, 11.2, 9.52)), 3)) # 겹침 적음
print(round(iou(truth, (2.6, 1.96, 8.6, 7.96)), 3)) # 겹침 보통
print(round(iou(truth, (1.3, 1.18, 7.3, 7.18)), 3)) # 거의 일치
