"""按需获取作者发布的固定版本，保存在独立目录，不执行下载的代码。"""

import argparse
import hashlib
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "originals"
GIT_SOURCES = {
    "DNA-DetectLLM": ("https://github.com/Xiaoweizhu57/DNA-DetectLLM",
                       "b387375bae0a62cba16c786c612670691e6847e7"),
    "Lastde": ("https://github.com/TrustMedia-zju/Lastde_Detector",
                "ead6939e0e9382f9ce5aa1b33b936ee6c4e0605d"),
    "NTS": ("https://github.com/Shixuan-Ma/NTS",
             "0ddf18ef50f352c9c996d9fe68c9895da34914ca"),
    "RAIDAR": ("https://github.com/cvlab-columbia/RaidarLLMDetect",
                "6bd9752078d480ba4ed6b87d82c205942ec1e867"),
    "TCD": ("https://github.com/RecursionM/TCD",
             "8650a0fbcd9d838407c2d3c9d1736777f880c735"),
}
IRM_URL = "https://proceedings.neurips.cc/paper_files/paper/2025/file/f50258b34f1c5080e43281e05050034e-Supplemental-Conference.zip"
IRM_SHA256 = "831062de6a10566594c072f43ea8b770dfdf73d1b1193dc32c3a4c76fb56c8fa"


def fetch(name):
    dest = ROOT / ("IRM.zip" if name == "IRM" else name)
    if dest.exists():
        print(f"已存在，保留原文件 {dest}")
        return
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        target = Path(tmp) / dest.name
        if name == "IRM":
            urllib.request.urlretrieve(IRM_URL, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != IRM_SHA256:
                raise ValueError("IRM 补充材料校验失败")
        else:
            url, commit = GIT_SOURCES[name]
            subprocess.run(["git", "init", "-q", str(target)], check=True)
            git = ["git", "-C", str(target)]
            subprocess.run(git + ["remote", "add", "origin", url], check=True)
            subprocess.run(git + ["fetch", "--depth=1", "origin", commit], check=True)
            subprocess.run(git + ["checkout", "--detach", commit], check=True)
        target.rename(dest)
    print(f"已保存到 {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = [*GIT_SOURCES, "IRM"]
    parser.add_argument("methods", nargs="+", choices=[*choices, "all"])
    args = parser.parse_args()
    for method in choices if "all" in args.methods else args.methods:
        fetch(method)
