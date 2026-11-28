# DASE7506 Mini-Project 3 — SQL Repair Agent

**Luo Xinqiu · 3036707989**

[Download the frozen V18 submission](DASE7506_MP3_V18_Luo_Xinqiu_3036707989.zip)

V18 repairs a proposed SQL query using the question, schema, repair hints, and feedback from checking candidate queries. It focuses on two decisions that affect the meaning of a result: which entity a projected column refers to, and what each row represents after aggregation. Each task allows up to eight charged tool calls.

## Evaluation

| Split | Correct | Accuracy | Mean tool calls |
| --- | ---: | ---: | ---: |
| Validation | 103/120 | 85.83% | 6.8417 |
| Official test | 197/240 | 82.08% | 6.6625 |

The official scorer counts a repair as correct when it passes all three evaluation instances for the task.
