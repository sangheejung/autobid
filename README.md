# Auto-Bidding in Large Scale Auction

### NeurIPS 2024 Competition Track, 2024. 9 - 10.
Sponsored by Alibaba


- eda_sh.ipynb - Slot 별 승리 입찰가 및 비율, 전환율 분포 등 입찰 데이터 분석
- auction_exp.ipynb -  M-ORTB 알고리즘 실험, Gurobi 최적화
- 1234, cpapv - EDA 정보 plot



- bigtechsnu
    - baseline from https://github.com/alimama-tech/NeurIPS_Auto_Bidding_General_Track_Baseline/tree/main
    - bidding_train_env - 알고리즘, 경매 환경 등
        - strategy: 각종 시도 알고리즘 (Online-IQL, M-ORTB 등)

- sh_gru & alphabeta.ipynb - 대안 모델: RNN 기반 입찰 & 최적화 기반 입찰 계수 알고리즘