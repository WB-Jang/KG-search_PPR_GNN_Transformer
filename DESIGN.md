# Multi-Law KG 통합 + HGT 기반 Cross-Law 노드 탐색 시스템

## 1. 프로젝트 목표

시드 노드(특정 법령의 특정 조항)가 주어졌을 때, **구조적·의미적으로 연결된 타 법령의 노드**를 탐색하여 LLM의 첫 번째 컨텍스트로 제공한다. 이 넓은 cross-law 컨텍스트가 후속 하위 질문들의 답변 방향을 유도하는 것이 핵심 목적이다.

### 이전 접근법과의 차이

| 항목 | 이전 (KG-search-GNN-Transformer) | 현재 |
|---|---|---|
| 대상 법령 | 자본시장법 단일 | 9개 법령 통합 |
| Cross-law 엣지 | 없음 | FSC Q&A 기반 생성 |
| Law 정보 | 없음 | `law_id`, `law_type` property 추가 |
| 불안정 원인 | `text_emb=None` → 랜덤 초기화 | BGE-m3 사전 계산 필수 |
| 모델 | PairwiseGraphTransformer | NodeEncoder + EdgeEncoder + GT (재활용) + law_id 임베딩 추가 |

---

## 2. 데이터 현황

### 법령 KG 인벤토리 (2026-05-24 기준)

| law_id | 법령명 | 노드 수 | 트리플릿 수 | 타법령 인용 조항 |
|---|---|---|---|---|
| 자본시장법 | 자본시장과 금융투자업에 관한 법률 | 3,058 | 5,542 | 252 |
| 자본시장법시행령 | 자본시장과 금융투자업에 관한 법률 시행령 | 3,789 | 6,754 | 395 |
| 금융투자업규정 | 금융투자업규정 | 1,381 | 2,939 | 193 |
| 보험업법 | 보험업법 | 1,080 | 1,811 | 133 |
| 신용정보법 | 신용정보의 이용 및 보호에 관한 법률 | 450 | 952 | 78 |
| 여신전문금융업법 | 여신전문금융업법 | 433 | 863 | 50 |
| 전자금융거래법 | 전자금융거래법 | 479 | 920 | 51 |
| 지배구조법 | 금융회사의 지배구조에 관한 법률 | 253 | 509 | 43 |
| 지배구조법시행령 | 금융회사의 지배구조에 관한 법률 시행령 | 269 | 521 | 74 |
| **합계** | | **11,192** | **20,811** | **1,269** |

### FSC 5축 데이터 (`fsc_combined_5axis_v2.csv`)

- 전체 4,430건 중 2,066건(46.6%)에 2개 이상 법령 명시
- 주요 컬럼: `연관키워드집합` (키워드 | 구분), `법령집합` (법령 | 구분), `cat_법령수`
- Cross-law 학습 시그널의 1차 소스

---

## 3. 데이터 Property 보강

### 노드 추가 컬럼

| 컬럼 | 타입 | 예시 | 설명 |
|---|---|---|---|
| `law_id` | str | `자본시장법` | 법령 식별자 → NodeEncoder 임베딩 |
| `law_type` | str | `법률` / `시행령` / `고시` | 법령 위계 → NodeEncoder 임베딩 |
| `node_id` | str | `자본시장법::제3조` | 전역 고유 ID (충돌 방지) |
| `cross_law_ref_count` | int | 3 | full_text의 「...법/령」 인용 횟수 |
| `referenced_law_ids` | str | `신탁법\|상법` | 인용된 타 법령 목록 (파이프 구분) |
| `law_position_ratio` | float | 0.25 | 조 번호 기반 법령 내 상대 위치 |
| `in_degree` *(Step 4)* | int | 12 | 그래프 내 인트라 참조받는 수 |
| `fsc_mention_count` *(Step 3)* | int | 7 | FSC 키워드 매핑 빈도 |

> `in_degree`와 `fsc_mention_count`는 그래프 구성/FSC 매핑 완료 후 계산.

### 트리플릿 추가 컬럼

| 컬럼 | 타입 | 예시 |
|---|---|---|
| `law_id` | str | `자본시장법` |
| `src_node_id` | str | `자본시장법::제3조` |

### Cross-law 트리플릿 (신규 파일: `triplets_cross_law.csv`)

| 컬럼 | 설명 |
|---|---|
| `src_node_id` | `{law_id}::{article_number}` (소스) |
| `dst_node_id` | `{law_id}::{article_number}` (대상, 다른 법령) |
| `relation` | `FSC연관` 또는 `직접인용` |
| `relation_category` | `CROSS_LAW` (신규 카테고리) |
| `confidence` | FSC 동시출현 횟수 정규화 (0.0~1.0) |
| `edge_scope` | `SIBLING` (법률↔시행령) / `CROSS` (다른 법체계) |
| `law_pair_id` | 법령 쌍 정수 ID (최대 36종) |
| `citation_type` | `FSC_QA` / `DIRECT_CITE` / `SIBLING_DELEGATE` |

---

## 4. 엣지 Property 설계

### `edge_scope` (categorical) — HGT edge type 역할

| 값 | 설명 | 예시 |
|---|---|---|
| `INTRA` | 같은 법령 내 엣지 | 자본시장법 ↔ 자본시장법 |
| `SIBLING` | 법률↔시행령 위임 관계 | 자본시장법 ↔ 자본시장법시행령 |
| `CROSS` | 서로 다른 법체계 | 자본시장법 ↔ 보험업법 |

**근거**: HGT §3.2 — "edge type-specific attention weight `W_{φ(e)}`". SIBLING(위임)과 CROSS(유사개념)는 다른 attention 패턴이 필요.

### `law_pair_id` (int, cross-law 전용)

9개 법령 → 최대 C(9,2)=36가지 고유 법령 쌍. EdgeEncoder에 16-dim 임베딩으로 추가.

---

## 5. 모델 아키텍처

### NodeEncoder 수정 (기존 + law 정보)

```
기존: text_emb(1024) + structural_index + entity_type + concept + legal_force → 256d
추가: law_id embedding(16d) + law_type embedding(8d) → Linear(256+24, 256) → 256d 유지
```

### EdgeEncoder 수정 (기존 + CROSS_LAW)

```
relation_category_vocab: ACTION / LOGICAL / STRUCTURE / SANCTION → + CROSS_LAW (5종)
cross-law edges: law_pair_id embedding(16d) 추가
```

### PairwiseGraphTransformer (기존 재활용)

구조 변경 없음. node_in_dim = 256, edge_in_dim = 128.

### HGT 참조 (Hu et al., WWW 2020)

| HGT 원논문 §3.2 | 우리 설계 |
|---|---|
| 노드 타입별 K/Q/V projection | `law_id` embedding → 타입 정보 제공 |
| 엣지 타입별 attention bias `W_{φ(e)}` | `edge_scope` + `law_pair_id` embedding |
| Degree normalization `D(τ)^{-1/2}` | `in_degree` feature |
| Relative Temporal Encoding | `delta_days` (기존 유지) |

> Full HGT (486 weight matrices) 대신 Simplified HGT 사용 이유: 12,000 노드 규모에서 과적합 위험. 성능 부족 시 law별 K/Q/V projection 분리로 전환.

---

## 6. 학습 계획

### 학습 타겟

```
Intra-law:  target = noisy_OR(geometric_mean(path_confidences))   ← 기존 방식
Cross-law:  target = co_occurrence_count / max(co_occurrence_count)  ← FSC 기반
```

### Combined Loss

```
L = MSE(pred_intra, target_intra) + λ × MSE(pred_cross, target_cross)
    λ = 1.0 초기값, 튜닝 범위: 0.5 ~ 2.0
```

### 음성 샘플

```
Intra-law: 무작위 쌍, target=0  (1:3 비율)
Cross-law: 다른 법령에서 FSC 미등장 쌍, target=0  (1:3 비율)
```

---

## 7. 추론 파이프라인

```
오프라인: 전체 노드 임베딩 사전 계산 → cached_embs.pt
온라인:   시드 노드 → cosine_similarity(all_embs) → Top-K
          시드와 Top-K 사이의 엣지(트리플릿) → LLM 컨텍스트
```

Memgraph 불필요 (12,000 노드 수준에서 전체 cosine similarity 실시간 계산 가능).

---

## 8. 구현 순서

```
Step 1: scripts/enrich_properties.py
  → verify: nodes_enriched.csv 9개 생성, law_id/cross_law_ref_count 컬럼 확인

Step 2: scripts/embed_all_laws.py
  → verify: text_embeddings.pt 9개 생성, shape=(N, 1024) ✅ 완료 (총 6,112 노드)

Step 3: scripts/build_cross_law_edges.py
  → verify: triplets_cross_law.csv 생성, 최소 500개 이상 cross-law 엣지

Step 4: src/data/graph_builder.py  (통합 그래프 구성)
  → verify: 전체 노드 11,192+, 엣지 20,811+ (intra) + cross-law

Step 5: src/training/train_multilaw.py
  → verify: val_loss 수렴, cross-law Top-K에 타 법령 노드 포함

Step 6: 정성적 검증
  → "준법감시인" seed → Top-15에 지배구조법 관련 노드 포함 여부
  → "금융투자상품" seed → 보험업법 관련 노드 포함 여부
```

---

## 9. 파일 구조

```
KG-search_PPR_GNN_Transformer/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── DESIGN.md                       ← 이 파일
│
├── data/
│   ├── fsc_combined_5axis_v2.csv
│   ├── 자본시장과_금융투자업에_관한_법률_법률__*/
│   │   ├── nodes_*.csv             (원본)
│   │   ├── nodes_enriched.csv      (Step 1 생성)
│   │   ├── triplets_*.csv          (원본)
│   │   ├── triplets_enriched.csv   (Step 1 생성)
│   │   └── text_embeddings.pt      (Step 2 생성)
│   ├── ... (나머지 8개 법령 동일 구조)
│   └── triplets_cross_law.csv      (Step 3 생성, 통합 파일)
│
├── src/
│   ├── data/
│   │   ├── graph_builder.py        (Step 4)
│   │   ├── fsc_keyword_mapper.py   (Step 3)
│   │   ├── cross_law_edge_builder.py (Step 3)
│   │   └── preprocessing.py        (기존 코드 적응)
│   ├── models/
│   │   ├── node_encoder.py         (기존 재활용 + law_id 추가)
│   │   ├── edge_encoder.py         (기존 재활용 + CROSS_LAW 추가)
│   │   └── graph_transformer.py    (기존 재활용)
│   ├── training/
│   │   └── train_multilaw.py       (Step 5)
│   └── inference/
│       └── pipeline.py
│
└── scripts/
    ├── enrich_properties.py        (Step 1)
    ├── embed_all_laws.py           (Step 2)
    └── build_cross_law_edges.py    (Step 3)
```

---

## 10. 핵심 파라미터

| 파라미터 | 초기값 | 설명 |
|---|---|---|
| FSC 매핑 유사도 임계값 | 0.60 | 키워드→노드 cosine similarity 최소값 |
| Cross-law λ | 1.0 | cross-law loss 가중치 |
| Top-K | 15 | 최종 반환 노드 수 |
| BGE-m3 text_dim | 1024 | dense output 차원 (XLM-RoBERTa-large 기반, 실측값) |
| law_id embed_dim | 16 | NodeEncoder law 임베딩 차원 |
| law_type embed_dim | 8 | NodeEncoder law_type 임베딩 차원 |
| hidden_dim | 256 | GT hidden dimension |
| num_layers | 3 | GT 레이어 수 |
| num_heads | 4 | GT attention head 수 |
| negative_ratio | 3 | 양성:음성 = 1:3 |
| lr | 1e-3 | AdamW learning rate |
| patience | 10 | Early stopping patience |
