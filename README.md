# 환경 및 계통거리 의존 담수어류 군집 동역학 모형

**Environment- and phylogeny-dependent replicator dynamics for freshwater fish communities**

현재 어류 군집, 현재 수질 및 미래 수질의 예측 변화량으로 1년 후 조건부 종 조성을 추정한다. 계통거리 기반 보수행렬 성분, 평균 적합도, 군집 변화량, 희소 후보 종의 가상 도입 성장점수를 산출하고 환경 및 군집 구성에 대한 시나리오를 비교할 수 있다.

## 모형 정의

현재 환경 $E_t\in\mathbb R^{15}$와 예측 환경변화량 $\widehat{\Delta E_t}\in\mathbb R^{15}$을 각각 학습 기준으로 표준화한 $e\in\mathbb R^{30}$를 사용한다. 예측 미래 수질은 $\hat E_{t+1}=E_t+\widehat{\Delta E_t}$이다. 수질 예측은 학습 지점의 자료로 적합한 변수별 Ridge/지속성 혼합 예측기를 적용하며, 현재 관측과 동일 지점·동일 회차의 이전 관측만 사용한다. 수질 변화량을 직접 지정하거나 미래 환경을 가정할 수도 있다. 미래 실측값은 사후 평가용이며 실제 예측에는 쓰지 않는다.

최종 계통거리 자료의 distance_Myr 열만 사용한다. 171종 간 모든 14,535개 무순서 종쌍을 대칭행렬 $D$로 구성한 후, 각 행의 대각을 제외한 거리 평균을 제거하고 최대 절대값으로 정규화한다. 참고문헌 비교용 마스크 열은 사용하지 않는다.

$$
H_{ij}=\frac{D_{ij}-\bar D_i}{\max_{k\ne l}|D_{kl}-\bar D_k|}\ (i\ne j),\qquad H_{ii}=0.
$$

신경망이 생성하는 저랭크 보수행렬 $A(e)=\operatorname{clip}_{[-2,2]}(UV^\top)$의 대각은 0으로 설정한다. Frobenius 직교화와 환경 의존적 계수를 적용한다.

$$
A^\perp=A-\frac{\langle A,H\rangle_F}{\langle H,H\rangle_F}H,\qquad
\beta(e)=2\tanh((w^\top e+b)/2),\qquad
\Lambda(e)=A^\perp(e)+\beta(e)H.
$$

최종 보수행렬에는 원소별 clipping을 재적용하지 않아 직교 분해를 보존한다. 따라서 최종 보수계수의 범위가 ±2를 초과할 수 있다. $H$의 행 평균 중심화 및 정규화에 따른 조건부 해석이며, $\beta$는 관측 자료로부터 추정된 모형의 계통거리 방향 계수이지 직접 측정한 인과 효과가 아니다.

현재 종별 개체수 $n_i$, 총개체수 $N_t=\sum_i n_i$, 상대풍부도 $z_i=n_i/N_t$에 대해

$$
f_i=(\Lambda z)_i,\quad Q=z^\top\Lambda z,\quad
\frac{dz_i}{dt}=3\mu_t z_i[f_i-Q],\quad
\mu_t=\operatorname{clip}(\log(1+N_t)/\mu_{ref},0.25,2).
$$

1년을 15 Euler substep으로 적분하며 상대풍부도는 음수 제한 및 합 1 정규화를 적용한다. 초기 관측되지 않은 종은 별도 도입이 없으면 0을 유지한다. 조건부 후속 조성 $y^R$는 기준 시점 관측종에 대해 재정규화한다.

$$
d_{obs}=\tfrac12\|y^R-z\|_1,\qquad d_{pred}=\tfrac12\|\hat z-z\|_1,
$$

$$
\mathcal L=D_{KL}(y^R\|\hat z)+0.25(d_{obs}-d_{pred})^2+0.001\operatorname{mean}_{ij}(\Lambda_{ij}^2).
$$

## 설치

```bash
python -m pip install -r requirements.txt
```

## 실제 자료의 사용

배포 가중치와 일치하는 **전처리 메타데이터(환경·종 순서, 평균/표준편차, 시간척도), 정규화 계통거리 행렬, 수질 예측기**를 별도로 제공받아야 한다. 각 파일의 체크섬을 확인한다. 원 관측 데이터와 원 계통거리 표는 이 저장소에 포함하지 않는다. 수질 예측기 joblib 파일은 신뢰할 수 있는 원본만 사용한다.

```python
from inference import Predictor

p = Predictor("preprocessing.json", "phylogenetic_basis.npy",
              "model_weights.npz", "water_models_train_only.joblib")
# counts: 실제 조사된 171개 종의 개체수, current: 현재 15개 수질값
# previous: 동일 지점/동일 회차의 직전 관측(없으면 None), gap_years: 경과 연수
result = p.predict(counts, current, round_number=1,
                   previous=previous, gap_years=gap_years,
                   candidate_indices=[candidate_index])
print(result["predicted_environment_change"])   # 15개, 원 단위
print(result["predicted_future_environment"])   # 15개, 원 단위
print(result["beta"], result["Q"], result["movement_BC"])
```

입력은 순서가 정확한 배열 또는 전 종/변수명을 포함한 딕셔너리이다. 미조사 종을 관측 개체수 0으로 간주하지 않는다. 미래 환경 예측 자동 모드에서 직전 관측이 없으면 학습 당시의 결측값 처리 방식을 적용한다.

## 시나리오 비교

```python
baseline = dict(counts=counts, current=current, round_number=1,
                previous=previous, gap_years=gap_years,
                candidate_indices=[candidate_index])
# hypothetical_future는 15개의 가상 미래 수질값, alternative_counts는 171개 개체수
results = p.run_scenarios(baseline, {
    "future_environment": {"future_override": hypothetical_future},
    "community_recomposition": {"counts": alternative_counts},
    "no_environment_change": {"predicted_delta": [0.0]*15},
})
```

각 시나리오에는 동일한 모형 가중치를 사용하고 기준 결과와 차이를 반환한다. 가상 미래값을 자동 예측의 검증 성능으로 해석하지 않는다. 후보 종은 해당 시나리오 기준에 없는 종이어야 한다. 후보 도입은 각각 독립적으로 시행하므로 후보 간 공동 도입 효과를 뜻하지 않는다. 희소 도입 후 로그 상대풍부도 증가량의 음수를 모형 기반 저항성 대리지표로 제공한다.

| 반환값 | 해석 |
|---|---|
| current_environment | 현재 수질 15개 |
| predicted_environment_change | 예측 또는 가정 변화량 15개 (원 단위) |
| predicted_future_environment | 예측 또는 가정 미래 수질 15개 (원 단위) |
| input_mode | 자동 예측 / 직접 변화량 / 가상 미래의 구분 |
| composition | 1년 후 조건부 종 조성 |
| lambda_matrix, lambda_ann_residual, lambda_phylogenetic | 총 보수행렬 및 성분 |
| beta | 환경 의존적 계통거리 효과 계수 |
| Q, Q_ann, Q_phylo | 입력 시점 평균 적합도 및 각 성분 |
| movement_BC | 예측 군집 조성 이동량 |
| candidate_growth, resistance_fraction | 후보 가상 도입 결과 및 대리지표 |

명령줄 JSON 실행:

```bash
python scenario.py --metadata preprocessing.json --basis phylogenetic_basis.npy \
  --water-model water_models_train_only.joblib --input scenario_input.json --output scenario_result.json
python test_model.py --metadata preprocessing.json --basis phylogenetic_basis.npy \
  --weights model_weights.npz --water-model water_models_train_only.joblib
```

## 저장소 갱신 안내

이 코드는 환경·계통거리 의존 모형의 독립적인 추론 구현이다. 이전 15개 환경입력 전용 가중치 또는 전처리 파일과 혼용하면 안 된다. 저장소를 갱신할 때에는 예전 모형의 가중치와 구형 추론 코드가 실수로 사용되지 않도록 제거하고, 배포된 파일 세트를 일관되게 사용한다. 실험군 비교 자료와 평가 쌍별 결과는 별도 연구 산출물로 관리한다.
