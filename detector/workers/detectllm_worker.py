import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "DetectLLM"))
from types import SimpleNamespace
from transformers import AutoModelForCausalLM, AutoTokenizer
from baselines.loss import get_ll
from baselines.rank import get_rank
r=json.loads(sys.argv[1])
tok=AutoTokenizer.from_pretrained(r["model"],cache_dir=r["cache_dir"])
model=AutoModelForCausalLM.from_pretrained(r["model"],cache_dir=r["cache_dir"])
model.to(r["device"]); model.eval()
args=SimpleNamespace(DEVICE=r["device"]); cfg={"base_model":model,"base_tokenizer":tok}
ll=get_ll(r["text"],args,cfg); rank=get_rank(r["text"],args,cfg,log=True)
print(json.dumps({"score":-ll/rank,"log_likelihood":ll,"mean_log_rank":rank}))
