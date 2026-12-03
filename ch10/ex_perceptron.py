def perceptron(x1, x2, w1, w2, b):
    z = w1 * x1 + w2 * x2 + b      # ① 가중합
    return int(z >= 0)             # ② 계단 함수

for x1, x2 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    AND = perceptron(x1, x2, 1, 1, -1.5)
    OR = perceptron(x1, x2, 1, 1, -0.5)
    print(x1, x2, AND, OR)
