from ultralytics import YOLO
from skimage import data, io

io.imsave("cat.png", data.chelsea()) # 예제 이미지를 파일로 저장
io.imsave("coffee.png", data.coffee())
cls = YOLO("yolov8n-cls.pt") # 분류 모델
det = YOLO("yolov8n.pt") # 탐지 모델
seg = YOLO("yolov8n-seg.pt") # 분할 모델

r = cls("cat.png", verbose=False)[0]
print([(r.names[i], round(float(r.probs.data[i]), 3)) for i in r.probs.top5[:3]])

r = det("coffee.png", verbose=False)[0]
for b, c, s in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
    print(r.names[int(c)], round(float(s), 3), [round(float(v)) for v in b])

r = seg("cat.png", verbose=False)[0]
print(r.names[int(r.boxes.cls[0])], r.masks.xy[0].shape) # 물체 윤곽선의 점 좌표
