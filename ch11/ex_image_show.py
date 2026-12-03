from sklearn.datasets import load_digits
from skimage import data
import matplotlib.pyplot as plt

digits = load_digits()
img = digits.images[1] # 손글씨 숫자 이미지 1장
plt.imshow(img, cmap="gray")
plt.title(f"Digit: {digits.target[1]}")
plt.axis("off")
plt.show()

cat = data.chelsea() # 컬러 이미지 - 고양이
plt.imshow(cat)
plt.title("Cat")
plt.axis("off")
plt.show()