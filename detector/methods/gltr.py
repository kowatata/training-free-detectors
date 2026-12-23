import json
import urllib.request
from ..base import DetectionResult, DetectorError

class GLTRDetector:
    name = "gltr"
    def __init__(self, url="http://127.0.0.1:5001", project="gpt-2-small", timeout=120, **_):
        self.url, self.project, self.timeout = url.rstrip("/"), project, timeout
    def detect(self, text):
        if not text.strip(): raise DetectorError("text must not be empty")
        body = json.dumps({"project": self.project, "text": text}).encode()
        req = urllib.request.Request(self.url + "/api/analyze", body, {"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response: payload = json.load(response)
        except Exception as exc: raise DetectorError("GLTR API is unavailable: %s" % exc) from exc
        result = payload.get("result", payload)
        ranks = [float(x[0]) for x in result.get("real_topk", [])]
        if not ranks: raise DetectorError("GLTR returned no token ranks")
        return DetectionResult(self.name, self.project, sum(ranks)/len(ranks), "mean_token_rank", False, {"num_tokens":len(ranks), "raw":result})
