# 담수어류 군집의 환경 의존 복제자 동역학 모형

**Environment-dependent replicator dynamics for freshwater fish communities**

이 저장소는 환경 조건과 현재 어류 군집 조성으로부터 1년 뒤의 상대풍부도를 예측하는 복제자 동역학 모형의 추론 코드 및 학습 가중치를 제공한다. 환경 조건에 따른 종간 적합도 계수 행렬과 군집 평균 적합도를 계산할 수 있으며, 지정한 희소 후보 종의 가상 도입에 따른 상대풍부도 변화를 모의할 수 있다.

## 1. 모형 정의

현재 군집의 종별 개체수를 $n_i$, 총개체수를 $N_t=\sum_i n_i$라 하면 상대풍부도는 $z_i=n_i/N_t$이다. 환경변수 벡터 $E_t$는 15개 변수로 구성되며, 신경망은 환경에 의존하는 보수 행렬 $\Lambda(E_t)$을 생성한다.

$$
f_i(\mathbf z,E_t)=(\Lambda(E_t)\mathbf z)_i,\qquad
Q(\mathbf z,E_t)=\mathbf z^\top\Lambda(E_t)\mathbf z
$$

종별 상대풍부도는 다음 복제자 방정식에 따라 변화한다.

$$
\frac{dz_i}{dt}=\gamma\mu_t z_i\left[f_i(\mathbf z,E_t)-Q(\mathbf z,E_t)\right],
\qquad
\mu_t=\operatorname{clip}\left(\frac{\log(1+N_t)}{4.330733340286331},0.25,2\right)
$$

여기서 $\gamma=3$은 유효 동역학 시간 척도를 조절하는 모형 계수이다. 환경 조건은 예측 기간 동안 일정하다고 가정한다. 연속시간 복제자 방정식은 상대풍부도의 총합을 보존하고, 처음에 상대풍부도가 0인 종은 외부 유입이나 별도 도입 조건이 없으면 0으로 유지된다.

실제 구현은 1년 예측 구간을 15개 Euler substep으로 나누며, 각 적분 단계에서 음수 값을 0으로 제한하고 상대풍부도를 다시 정규화한다.

| 구성 요소 | 설정 |
|---|---|
| 대상 종 | 171종 |
| 환경 입력 | 15개 변수 |
| 환경 인코더 | 15 → 64 → 128 → 256 |
| 활성화 및 정규화 | GELU, LayerNorm, Dropout |
| 보수 행렬 | $UV^\top$ (인수 차원 16), 대각 원소 0, 계수 범위 [-2, 2] |
| 수치적분 | Euler, 15 substep |
| 예측 간격 | 1년 |

### 학습 목적함수

학습에는 현재 관측된 종의 조건부 조성에 대한 KL divergence와 군집 변화량 오차를 함께 사용한다. 현재 관측 종 집합을 $R_t$, 후속 관측 조성을 $y$라 하면, 조건부 후속 조성은 $y_i^R=y_i/\sum_{j\in R_t}y_j$ ($i\in R_t$)로 정의한다. 후속 관측에서 해당 집합의 상대풍부도 합이 0인 경우에는 이 조건부 조성을 정의할 수 없다.

군집 이동량은 정규화된 조성 사이의 Bray–Curtis 비유사도이다.

$$
d_{\mathrm{obs}}=\frac12\lVert y^R-z\rVert_1,\qquad
d_{\mathrm{pred}}=\frac12\lVert\hat z-z\rVert_1
$$

$$
\mathcal L=D_{\mathrm{KL}}(y^R\Vert\hat z)
+0.25(d_{\mathrm{obs}}-d_{\mathrm{pred}})^2
+0.001\frac{1}{171^2}\sum_{i,j}\Lambda_{ij}^2
$$

학습 목적함수는 보수 행렬의 계수를 추정하기 위한 것으로, 복제자 방정식에 외부 유입항을 추가하지 않는다.

## 2. 설치 및 실행

Python 환경에서 다음 명령을 실행한다.

```bash
python -m pip install -r requirements.txt
python inference.py
python -m unittest test_model
```

위 명령은 가상 개체수와 표준화된 환경 입력을 사용해 가중치 로드, 모형 순전파 및 조성의 수학적 조건을 확인한다. 실제 조사자료를 이용한 정확도 평가가 아니다.

```python
from inference import predict

counts = [3, 2] + [0] * 169
environment = [0.0] * 15  # 학습 표준화 공간에서의 예시 입력

result = predict(counts, environment)
print(result["composition"])
print(result["movement_BC"])
```

## 3. 실제 조사자료의 입력

| 입력 | 설명 |
|---|---|
| `counts` | 학습 시의 종 순서에 맞춘 171개 비음수 개체수. 총개체수는 양수여야 한다. |
| `standardized_environment` | 학습 시의 변수 순서와 표준화 기준으로 변환한 15개 환경값. |
| `candidate_indices` | 가상 도입을 시행할 후보 종의 인덱스(선택 사항). |

원 단위의 수질과 종별 개체수는 `preprocessing.prepare_counts_input` 또는 `predict_counts_scenario`로 변환할 수 있다. 이 경우 학습 당시의 종·환경변수 순서와 평균 및 표준편차가 들어 있는 전처리 메타데이터를 별도로 제공받아야 한다. 다른 조사자료에 맞추어 표준화 기준을 새로 계산하면 학습 환경과 동일한 입력이 아니다. 조사하지 않은 종을 관측 개체수 0으로 대체하지 않는다.

## 4. 모형 출력

| 반환 키 | 의미 |
|---|---|
| `composition` | 1년 뒤 예측 상대풍부도. 초기 관측 종에 조건부이며 총합은 1이다. |
| `baseline_composition` | 입력 개체수를 정규화한 기준 군집 조성. |
| `lambda` | 기준 환경의 보수 행렬(171×171). 행 $i$, 열 $j$는 종 $j$의 상대풍부도가 종 $i$의 모형 적합도 계산에 쓰이는 계수이다. |
| `Q` | 기준 군집 조성의 평균 적합도 $z^\top\Lambda z$. 종점 조성에서 계산한 값은 아니다. |
| `movement_BC` | 기준과 예측 조성 사이의 Bray–Curtis 비유사도(0~1). |
| `instability_proxy_1y` | `movement_BC`와 동일한 조성 이동량 기술통계. 평형의 안정성 또는 회복력을 뜻하지 않는다. |
| `candidate_growth` | 후보 종별 가상 도입 이후 1년 로그 상대풍부도 변화량. |
| `candidate_resistance` | 후보 종별 로그 변화량의 음수. 양수이면 도입한 후보 종의 상대풍부도가 감소한다. |
| `resistance_fraction` | 지정 후보 중 로그 변화량이 0 이하인 비율. 후보가 없으면 `None`. |

### 후보 종의 가상 도입

```python
result = predict(counts, environment, candidate_indices=[2, 3])
print(result["candidate_growth"])
print(result["candidate_resistance"])
```

후보 종은 기준 개체수가 0인 서로 다른 0-based 인덱스여야 한다. 각 후보를 독립적으로 초기 상대풍부도 $\epsilon=10^{-4}$로 도입하고, 나머지 종을 $1-\epsilon$배 하여 합을 1로 맞춘다. 동일한 환경과 기준 총개체수 조건에서 1년 적분한 후보 종의 상대풍부도를 $\hat z_c$라고 하면,

$$
G_c=\log\left(\frac{\hat z_c+10^{-12}}{\epsilon+10^{-12}}\right),
\qquad R_c=-G_c.
$$

이 값들은 희소 후보 종의 모형 내 상대풍부도 변화 방향을 기술하는 지표이며, 실제 정착 확률 또는 실측 침입저항성을 의미하지 않는다. 후보군을 정의하고 서로 다른 후보군의 비율을 직접 비교할 때에는 주의가 필요하다.

## 5. 적용 범위와 한계

- 이 모형은 현재 관측 종 사이의 조성 변화를 예측한다. 초기 미관측 종의 자연 유입 또는 미검출 문제를 직접 설명하지 않는다.
- 보수 행렬과 군집 평균 적합도는 학습 모형의 내부량이다. 현장에서 직접 측정한 종간 상호작용이나 인과적 효과가 아니다.
- 시간 배율과 보수 행렬의 크기는 서로 보상될 수 있으며, 독립적으로 식별된 생태학적 시간 척도로 해석하지 않는다.
- 예측된 조성 이동량은 평형 안정성이나 교란 후 회복력을 직접 평가하는 지표가 아니다. 가상 후보 도입 역시 독립적으로 검증된 침입확률 모형이 아니다.
- 별도로 보류한 독립 시험 자료에 대한 성능 평가는 아직 수행하지 않았다.

공개 가중치는 추론에 필요한 학습 텐서와 모형 설정을 포함한다. 원 조사자료, 지점별 관측·예측 및 학습 표준화 메타데이터는 배포하지 않는다.
