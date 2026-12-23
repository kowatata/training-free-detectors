# Training-free text detector integration

The repository keeps the original projects in `GLTR/`, `DetectLLM/`, and `PHD/` and exposes one JSONL interface through `run_detector.py`.

```bash
python run_detector.py --method gltr --input examples/input.jsonl --output outputs/gltr.jsonl
python run_detector.py --method detectllm --input examples/input.jsonl --output outputs/detectllm.jsonl
python run_detector.py --method phd --input examples/input.jsonl --output outputs/phd.jsonl
```

GLTR must already be running at the URL in `detector/config.json`. DetectLLM and PHD are run in their own repository environments. Change model names, cache paths, and device in `detector/config.json`, or pass `--model` for the selected method.

All scores are method-specific raw scores. They are not calibrated probabilities and must not be averaged before an evaluation set is used to calibrate thresholds.
