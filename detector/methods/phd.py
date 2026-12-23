import json, subprocess
from pathlib import Path
from ..base import DetectionResult, DetectorError

class PHDDetector:
    name = "phd"
    def __init__(self, model="roberta-base", cache_dir="PHD/model_cache", device="cpu", **_):
        root=Path(__file__).resolve().parents[2]; self.root=root; self.model=model; self.device=device
        self.cache_dir=str((root/cache_dir).resolve()) if not Path(cache_dir).is_absolute() else cache_dir
        self.python=str(root/"PHD/PHD/bin/python")
    def detect(self,text):
        if not text.strip(): raise DetectorError("text must not be empty")
        request=json.dumps({"text":text,"model":self.model,"cache_dir":self.cache_dir,"device":self.device})
        try:
            out=subprocess.check_output([self.python,str(self.root/"detector/workers/phd_worker.py"),request],cwd=str(self.root/"PHD"),stderr=subprocess.STDOUT,text=True)
            payload=json.loads(out.strip().splitlines()[-1])
        except Exception as exc: raise DetectorError("PHD worker failed: %s" % exc) from exc
        return DetectionResult(self.name,self.model,float(payload["score"]),"phd_dimension",False,payload)
