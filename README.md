# Freshwater Invasion Model — 최종 추론 모형 (Freshwater_06)

담수어류 171종의 초기 상대풍부도 및 환경변수 15개를 입력으로 받는 환경 의존 복제자 방정식의 최종 선정 모형이다. 이 저장소는 **최종 추론 코드와 기준 체크포인트 하나**만 제공한다. 과거 실험, 탐색용 가중치 및 학습 기록은 별도 연구 저장소에서 관리한다.

- 시간 배율 gamma=3, 이동량 손실 alpha=0.25, 전체 보수 행렬 L2 beta=0.001.
- 환경 인코더 15→64→128→256, GELU, LayerNorm, Dropout 0.2, spectral-normalized U/V (rank 16 before masking/clipping), diagonal 0, clipping [-2,2].
- 15 Euler substeps. Each step = clip(log1p(initial abundance)/4.330733340286331, 0.25, 2)/5; clamp nonnegative and renormalize after each step.
- 가중치는 비교 실험에서 사용한 사전 고정 시드 20261223 (best epoch 22) 기준 체크포인트이다. 가장 높은 검증 성능의 seed를 추가 탐색하여 선택하지 않았다. 세 시드 앙상블이 아니다.

## 실행

```bash
python -m pip install -r requirements.txt
python inference.py
python -m unittest test_model
```

가상 개체수 및 표준화 공간의 환경 입력으로 모형의 순전파와 정합성을 점검한다. 독립 Test 평가는 아니다.

```python
from inference import predict
out = predict([3, 2] + [0]*169, [0]*15)
print(out["composition"], out["movement_BC"])
```

실제 자료는 반드시 학습 당시의 정확한 종/환경변수 순서와 **Freshwater_06의 학습 표준화 기준**으로 처리한다. 원단위 자료를 사용하려면 별도 제공받은 비공개 전처리 JSON으로 `preprocessing.prepare_counts_input` 또는 `predict_counts_scenario`를 호출한다. 그 JSON은 공개 저장소에 없으며, 다른 자료에 맞춰 새롭게 표준화하면 동일한 모델 입력이 아니다. 미기재 종을 0으로 처리하는 것은 조사했으나 관측되지 않은 경우에만 타당하다.

## 반환값

| 키 | 의미 |
|---|---|
| composition | 1년 뒤 조건부 예측 조성(171종, 합=1). 초기 0인 종은 0을 유지한다. |
| baseline_composition | 기준 조성 |
| lambda | 기준 환경의 171×171 보수 행렬 |
| Q | 초기 조성에 대한 군집 평균 적합도 zᵀΛz |
| movement_BC | 현재 조성과 예측 조성의 Bray–Curtis 비유사도 |
| instability_proxy_1y | movement_BC와 동일한 기술통계, 안정성/회복력 지표 아님 |
| candidate_growth, candidate_resistance | 선택적 희소 후보 시나리오의 1년 모형 로그 성장과 그 음수 |
| resistance_fraction | 지정 후보 중 로그 성장 ≤0 비율, 미지정시 None |

후보 종은 초기 0인 상이한 0-based 인덱스로 지정한다. 각 종을 개별적으로 초기 비율 0.0001로 도입한 뒤 동일 환경 및 총개체수의 모형 적분을 시행한다. 이 기능은 탐색적 시나리오 추론이며 최종 학습은 기존 관측 종 조건부 군집 변화 예측을 목표로 했다. 실측 침입 확률·정착률 또는 독립 검증된 침입저항성이 아니다.

## 검증 범위 및 한계

세 시드 검증 평균 조건부 이동량 MAE는 gamma=1의 0.285267에서 gamma=3의 0.244934로 감소했다(14.14%). 동일 검증 분할로 모형을 선택했으며 독립 Test 평가는 수행하지 않았다. 실제 평균 변화량의 약 45.3% 수준을 예측하므로 여전히 과소 예측이 있다. 환경 고정 상태의 1년 예측이며, 새 관측 종은 자동으로 발생하지 않는다. 시간 배율과 보수 행렬 규모는 독립적인 생태학적 계수로 식별하지 못할 수 있다.

공개 가중치에는 추론 텐서와 모델 설정만 포함한다. 원자료, 지점별 관측·예측, 종 순서, 학습 표준화 수치 및 다른 시드 가중치는 비공개로 유지한다.
