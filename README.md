# 회귀·분류 신경망 실습 (TensorFlow)

TensorFlow/Keras로 **선형 회귀, 로지스틱 회귀, 신경망 회귀·분류**를 구현하고, 경사하강법 방식에 따른 차이를 비교했습니다.

## 데이터셋

모든 데이터는 `sklearn.datasets` 또는 `tf.keras.datasets`에서 불러오거나 생성합니다. 별도의 데이터 파일은 필요 없습니다.

| 데이터 | 사용 노트북 |
| --- | --- |
| 생성 데이터 `y = 3x + 2 + noise` | 선형 회귀 |
| California Housing (특성 1개 / 8개) | 선형 회귀 |
| Iris (특성 2개) | 로지스틱 회귀 |
| make_moons | 경사하강법 비교 |
| Diabetes | 신경망 회귀 |
| MNIST | 신경망 분류 |

## 소스 구성 및 분석 내용

| 노트북 | 내용 |
| --- | --- |
| `linear_regression(...).ipynb` | 단일 Dense 층으로 선형 회귀를 구현하고 학습된 가중치 확인 |
| `linear_regression_california(feat1)(...).ipynb` | 단일 특성 선형 회귀와 회귀선 시각화 |
| `linear_regression_california(feat8)(...).ipynb` | 표준화 후 다중 선형 회귀, 실제값–예측값 산점도 |
| `logistic_regression(...).ipynb` | 로지스틱 회귀 이진 분류, 결정 경계 시각화 |
| `logistic_regression_gd_moons(...).ipynb` | Batch / Mini-batch(32) / Stochastic(1) GD 비교 (SGD, lr=0.1, 100 epoch) |
| `diabetes_nn_regression.ipynb` | Dense 64-32-1 신경망 회귀(100 epoch), 학습 곡선 확인 |
| `mnist_nn_classification.ipynb` | Dense 256-128-10 신경망 분류(10 epoch) |

## 결과

| 실습 | 결과 |
| --- | --- |
| California Housing 다중 선형 회귀 | 검증 손실(MSE) 약 0.56 |
| Iris 로지스틱 회귀 | 테스트 정확도 1.000 |
| make_moons 경사하강법 비교 | Batch 0.825 / Mini-batch 0.850 / Stochastic 0.855 |
| MNIST 신경망 분류 | 테스트 정확도 0.977 |

## 실행 방법

```bash
pip install tensorflow scikit-learn numpy pandas matplotlib
jupyter notebook
```
