# Local model recovery and demonstration
The three full model directories were backed up to the author's laptop. Archive SHA-256: `9452843af1b180bbd03aad61c5b665237993d9c237a536842a338fcf52a01e6d`.

From the extracted repository root in WSL:
```bash
sha256sum ~/projects/chronos-trained-models.tar.gz
tar -xzf ~/projects/chronos-trained-models.tar.gz -C .
find runs -name model.safetensors
python review_results.py
python project.py inspect
python demo.py --model runs/mixed/model
```
Activate the existing compatible environment before inference. The demo defaults to downloading a tourism series; for an offline run pass `--csv` with a one-column numeric history. Rehearse before the presentation. Full official evaluation is already complete; no rerun is necessary. Model files are excluded from Git via `.gitignore`.
