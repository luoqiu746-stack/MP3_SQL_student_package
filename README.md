# DASE7506 Mini-Project 3 — SQL Repair Agent

**Luo Xinqiu · 3036707989**

[Download the frozen V18 submission](https://raw.githubusercontent.com/luoqiu746-stack/MP3_SQL_student_package/1b1fd0b0b53cc2b712621c779d20db6a4ba6921b/DASE7506_MP3_V18_Luo_Xinqiu_3036707989.zip)

V18 repairs a proposed SQL query using the question, schema, repair hints, and feedback from checking candidate queries. It focuses on two decisions that affect the meaning of a result: which entity a projected column refers to, and what each row represents after aggregation. Each task allows up to eight charged tool calls.

## Evaluation

| Split | Correct | Accuracy | Mean tool calls |
| --- | ---: | ---: | ---: |
| Validation | 103/120 | 85.83% | 6.8417 |
| Official test | 197/240 | 82.08% | 6.6625 |

The official scorer counts a repair as correct when it passes all three evaluation instances for the task.

## Repository contents

- [Code and frozen weights](code/submission/) · [V18 agent](code/submission/repair_v16/agent_v18.py)
- [Official score](evidence/test-score.json) · [Predictions and checksums](evidence/)
- [Reproduction guide](guide/REPRODUCE.md) — run the commands from the extracted submission ZIP.
- [Project report (PDF)](report/DASE7506_MP3_Luo_Xinqiu_3036707989.pdf)

Submission ZIP SHA-256: `87796a836856e134871d3d6b95384c8a560536b4b1392eee8459a39a9ae1592f`
