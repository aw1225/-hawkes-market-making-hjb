"""Audit a prospective/staged publication tree and all available local Git blobs.

Findings contain paths/line numbers/pattern names, never matched secret values.
No remote API, credential store, destructive action or publication is used.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"research_automation/output"
PATTERNS={
    "private_key":re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "github_token":re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    "aws_access_key":re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "quoted_credential":re.compile(
        r"""(?im)\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|password)\s*[:=]\s*["']([^"'\r\n]{8,})["']"""),
}
def git(*args,check=True):
    p=subprocess.run(["git","-c","safe.directory="+ROOT.as_posix(),*args],
                     cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if check and p.returncode:
        raise RuntimeError("Git check failed: "+args[0])
    return p

def scan(data,location):
    if b"\0" in data[:4096]:
        return []
    try:
        text=data.decode("utf-8")
    except UnicodeDecodeError:
        return []
    findings=[]
    for name,pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            findings.append({"location":location,"line":text.count("\n",0,match.start())+1,
                             "pattern":name})
    return findings

def bad_path(name):
    parts=Path(name).parts
    lower=name.lower()
    return (lower.startswith(("data/",".venv/","releases/","files/","portfolio/"))
            or "__pycache__" in parts
            or lower.endswith((".zip",".gz",".7z",".rar",".pem",".key",".p12",".pfx",".pyc"))
            or any(p.startswith(".env") for p in parts)
            or "lobster_samplefile" in lower
            or "displayed_signed.csv" in lower or "hidden_unsigned.csv" in lower)

def main(staged):
    expected=(ROOT/"PORTFOLIO_FILES.txt").read_text(encoding="utf-8").splitlines()
    if len(expected)!=len(set(expected)):
        raise RuntimeError("duplicate manifest entries")
    in_git=git("rev-parse","--git-dir",check=False).returncode==0
    if staged:
        if not in_git:
            raise RuntimeError("no Git repository")
        names=git("ls-files","--stage","-z").stdout.decode().split("\0")
        parsed=[(x.split("\t",1)[1],x.split()[0]) for x in names if x]
        file_names=[n for n,_ in parsed]
        symlinks=[n for n,mode in parsed if mode not in ("100644","100755")]
    else:
        file_names=expected
        symlinks=[]
    findings=[]
    forbidden=[n for n in file_names if bad_path(n)]
    large=[]
    file_hashes={}
    for n in file_names:
        data=git("show",":"+n).stdout if staged else (ROOT/n).read_bytes()
        file_hashes[n]=hashlib.sha256(data).hexdigest()
        if len(data)>10*1024*1024:
            large.append({"path":n,"bytes":len(data)})
        findings.extend(scan(data,n))
    history={"repository_exists":in_git,"commits":0,"all_blob_objects_scanned":0,
             "forbidden_historical_paths":[],"secret_patterns":[]}
    if in_git:
        history["commits"]=int(git("rev-list","--all","--reflog","--count").stdout or b"0")
        historical=git("rev-list","--objects","--all","--reflog").stdout.decode().splitlines()
        history["forbidden_historical_paths"]=[
            line.split(" ",1)[1] for line in historical
            if " " in line and bad_path(line.split(" ",1)[1])]
        objects=git("cat-file","--batch-all-objects",
                    "--batch-check=%(objectname) %(objecttype) %(objectsize)").stdout.decode().splitlines()
        for line in objects:
            oid,kind,size=line.split()
            if kind=="blob":
                history["all_blob_objects_scanned"]+=1
                data=git("cat-file","blob",oid).stdout
                history["secret_patterns"].extend(scan(data,"git-blob:"+oid))
    result={"scope":"staged" if staged else "prospective",
            "file_count":len(file_names),"expected_count":len(expected),
            "unexpected_files":sorted(set(file_names)-set(expected)),
            "missing_files":sorted(set(expected)-set(file_names)),
            "forbidden_paths":forbidden,"unsupported_index_modes":symlinks,
            "files_over_10MiB":large,"credential_pattern_findings":findings,
            "history":history,"file_sha256":file_hashes,
            "scan_limit":"Pattern scan and filename/size policy; not a proof that every possible secret is absent."}
    result["passed"]=not any([result["unexpected_files"],result["missing_files"],forbidden,
                               symlinks,large,findings,history["forbidden_historical_paths"],
                               history["secret_patterns"]])
    path=OUT/("05_STAGED_SAFETY_AUDIT.json" if staged else "05_PROSPECTIVE_SAFETY_AUDIT.json")
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="file_sha256"},indent=2))
    if not result["passed"]:
        raise SystemExit(1)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--staged",action="store_true")
    args=parser.parse_args()
    main(args.staged)
