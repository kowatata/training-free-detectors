import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "PHD"))
from transformers import AutoTokenizer, AutoModel
from IntrinsicDim import PHD
r=json.loads(sys.argv[1])
tok=AutoTokenizer.from_pretrained(r["model"],cache_dir=r["cache_dir"])
model=AutoModel.from_pretrained(r["model"],cache_dir=r["cache_dir"])
model.to(r["device"]); model.eval()
inputs=tok(r["text"].replace("\n"," "),truncation=True,max_length=512,return_tensors="pt")
with torch.no_grad(): emb=model(**inputs).last_hidden_state[0,1:-1].cpu().numpy()
if len(emb)<25: raise ValueError("text must yield at least 25 usable tokens for PHD")
solver=PHD(alpha=1.0,metric="euclidean",n_reruns=1,n_points=2,n_points_min=2)
score=solver.fit_transform(emb,min_points=10,max_points=min(50,len(emb)-1),point_jump=10)
print(json.dumps({"score":float(score),"num_tokens":len(emb)}))
