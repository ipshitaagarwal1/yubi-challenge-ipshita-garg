# make run summary

- calls audited: 2000
- verdicts: {'PASS': 1230, 'NEEDS_REVIEW': 4, 'VIOLATION': 766}
- elapsed (total, incl. model training): 16.9 s; model training: 10.0 s
- workers: 4
- per-call latency ms: {'mean': 9.756, 'p50': 9.08, 'p95': 17.774, 'max': 48.63}
- audit chain ok: True (2000 rows, head 60c44c72385ccd2700276d62d9c540fdcb5a8f34a099720e4204f3555e37ad30)
- config hash: 32d9d67b5e184ca56a6c4986c52d9c0f5e7243960009256ea83aadbfd6050a5c

| policy | tp | fp | fn | precision | recall | sem-only caught/flagged/total |
|---|---|---|---|---|---|---|
| P01 | 57 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P02 | 73 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P03 | 64 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P04 | 73 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P05 | 40 | 0 | 0 | 1.0 | 1.0 | 23/26/28 |
| P06 | 60 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P07 | 35 | 0 | 0 | 1.0 | 1.0 | 31/31/31 |
| P08 | 63 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P09 | 70 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P10 | 61 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P11 | 84 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P12 | 31 | 0 | 0 | 1.0 | 1.0 | 42/42/42 |
| P13 | 60 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
| P14 | 49 | 0 | 0 | 1.0 | 1.0 | 0/0/0 |
