from sklearn.datasets import load_digits
from skimage import data, color, transform

digits = load_digits()
img = digits.images[3] # 손글씨 숫자 이미지 1장
print(img.shape, img.dtype, img.min(), img.max())

cat = data.chelsea() # 컬러 이미지 (고양이)
print(cat.shape, cat.dtype, cat.min(), cat.max())
print(cat[100, 200]) # (100행, 200열) 픽셀의 R, G, B
print(cat.mean(axis=(0, 1)).round(1)) # 채널별 평균 (R, G, B)

gray = color.rgb2gray(cat) # 흑백 변환: 채널 3개 → 1개
print(gray.shape, round(gray.min(), 3), round(gray.max(), 3))

small = transform.resize(cat, (64, 64), anti_aliasing=True) # 크기 조정
print(small.shape)
