# V18 official evaluation
From the extracted ZIP on a machine with Docker and the official course package:
```bash
export MP3_COURSE="/absolute/path/to/MP3_SQL_student_package"
shasum -a 256 -c evaluation-lock.sha256
shasum -a 256 -c frozen.sha256
docker build -t mp3-sql:latest .
bash run.sh test > outputs/test.log
python3 research/receipt.py
```
Run in a working copy. The supplied complete test predictions and score are from the local V18 run, 197/240. The frozen weights are included. No adapter is required.
