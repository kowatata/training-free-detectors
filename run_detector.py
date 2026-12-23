import argparse,json
from pathlib import Path
from detector.methods import GLTRDetector,DetectLLMDetector,PHDDetector
ROOT=Path(__file__).resolve().parent
def make_detector(method,model=None):
    cfg=json.loads((ROOT/"detector/config.json").read_text()); opts=cfg[method].copy()
    if model: opts["model"]=model
    return {"gltr":GLTRDetector,"detectllm":DetectLLMDetector,"phd":PHDDetector}[method](**opts)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--method",choices=["gltr","detectllm","phd"],required=True); p.add_argument("--text"); p.add_argument("--input",type=Path); p.add_argument("--output",type=Path); p.add_argument("--model"); a=p.parse_args()
    if bool(a.text)==bool(a.input): p.error("use exactly one of --text or --input")
    d=make_detector(a.method,a.model); rows=[{"id":"text-1","text":a.text}] if a.text else [json.loads(x) for x in a.input.read_text().splitlines() if x.strip()]; out=[]
    for row in rows:
        try: r=d.detect(row["text"]).to_dict(); r["id"]=row.get("id")
        except Exception as e: r={"id":row.get("id"),"method":a.method,"error":str(e)}
        out.append(r)
    data="\n".join(json.dumps(x,ensure_ascii=False) for x in out)+"\n"
    if a.output: a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(data)
    else: print(data,end="")
if __name__=="__main__": main()
