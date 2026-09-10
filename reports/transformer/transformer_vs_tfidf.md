# Transformer vs TF-IDF (Dev only)

## overall

| model | accuracy | macro_f1 | weighted_f1 | negative_f1 | neutral_f1 | positive_f1 | best_epoch | seconds | peak_GiB |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF v2 | 0.813526 | 0.750458 | 0.814787 | 0.765734 | 0.580750 | 0.904890 | N/A | not measured | N/A |
| klue_bert | 0.854892 | 0.807376 | 0.856852 | 0.846287 | 0.649435 | 0.926407 | 3 | 100.733816 | 3.058544 |
| koelectra | 0.851609 | 0.807635 | 0.855570 | 0.848896 | 0.651017 | 0.922992 | 1 | 149.177415 | 3.568849 |

Dev 추천: koelectra. [상세 결과](overall_transformer_report.md)

## aspect

| model | accuracy | macro_f1 | weighted_f1 | negative_f1 | neutral_f1 | positive_f1 | best_epoch | seconds | peak_GiB |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF v2 | 0.877685 | 0.708290 | 0.877256 | 0.811470 | 0.368330 | 0.945070 | N/A | not measured | N/A |
| klue_bert | 0.910994 | 0.728417 | 0.905120 | 0.868734 | 0.351738 | 0.964778 | 2 | 366.733756 | 2.108370 |
| koelectra | 0.916090 | 0.729790 | 0.910187 | 0.876685 | 0.342857 | 0.969827 | 3 | 460.747785 | 2.143717 |

Dev 추천: koelectra. [상세 결과](aspect_transformer_report.md)

Test는 구조·ID 확인만 수행. 가중치/원문 표본은 Git 제외. GPU 한 장, 기본 CrossEntropyLoss, seed 42. 단일 seed이며 통계적 유의성 검증은 수행하지 않았다.
