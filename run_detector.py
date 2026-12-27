import argparse
import json
from pathlib import Path

from detector.methods import DetectLLMDetector, GLTRDetector, PHDDetector
from detector.methods.causal import CausalDetector, OPTIONAL_REFERENCE, PAIRED, SCORES
from RAIDAR import score_rewrites

ROOT = Path(__file__).resolve().parent
EXISTING = {"gltr": GLTRDetector, "detectllm": DetectLLMDetector, "phd": PHDDetector}


def make_detector(method, model=None, reference_model=None, device="cpu", max_length=512):
    if method in SCORES:
        return CausalDetector(method, model or "gpt2", reference_model, device, max_length)
    cfg = json.loads((ROOT / "detector/config.json").read_text(encoding="utf-8"))
    options = cfg[method].copy()
    if model:
        options["model"] = model
    return EXISTING[method](**options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=[*EXISTING, *SCORES, "raidar"], required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--reference-model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--rewrite", action="append", help="RAIDAR 的改写文本，可重复指定")
    args = parser.parse_args()
    if args.method in PAIRED and not (args.model and args.reference_model):
        parser.error("请指定 --model 和 --reference-model")
    if args.reference_model and args.method not in PAIRED | OPTIONAL_REFERENCE:
        parser.error("此方法不使用 --reference-model")
    if args.max_length < 2:
        parser.error("--max-length 至少为 2")
    if args.rewrite and (args.method != "raidar" or args.input):
        parser.error("--rewrite 仅适用于 raidar 的 --text 模式")
    if args.input:
        rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()]
    else:
        rows = [{"id": "text-1", "text": args.text, "rewrites": args.rewrite}]
    if args.method != "raidar":
        detector = make_detector(args.method, args.model, args.reference_model,
                                 args.device, args.max_length)
    results = []
    for row in rows:
        try:
            if args.method == "raidar":
                prediction = score_rewrites(row["text"], row.get("rewrites"))
            else:
                prediction = detector.detect(row["text"])
            result = prediction.to_dict()
        except Exception as exc:
            result = {"method": args.method, "error": str(exc)}
        result["id"] = row.get("id") if isinstance(row, dict) else None
        results.append(result)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
