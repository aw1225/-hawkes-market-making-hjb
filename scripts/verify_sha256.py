"""Verify SHA256SUMS.txt in the extracted release (stdlib only)."""
from pathlib import Path
import hashlib,sys
root=Path(__file__).resolve().parents[1]
lines=(root/'SHA256SUMS.txt').read_text().splitlines()
for line in lines:
    expected,path=line.split('  ',1)
    f=root/path
    if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=expected:
        raise SystemExit(f'FAILED sha256: {path}')
print(f'Integrity OK: {len(lines)} files checked')
