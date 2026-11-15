"""Reproduce Phase 7 from the three official LOBSTER sample ZIPs, without bundling raw data.

python experiments/07_run_from_zips.py --zips /path/AAPL.zip /path/MSFT.zip /path/AMZN.zip

Only derived aggregate results are written; raw CSVs are extracted to a
TemporaryDirectory and deleted at completion.
"""
from __future__ import annotations
import argparse, hashlib, json, re, shutil, tempfile, zipfile, sys
from pathlib import Path
from importlib.machinery import SourceFileLoader

from hawkes_mm.empirical_phase7 import sha256


def run(zips, *, output_dir='results/phase7', reps=700):
    root=Path(output_dir)
    root.mkdir(parents=True,exist_ok=True)
    provenance=[]
    with tempfile.TemporaryDirectory(prefix='lobster_phase7_') as temp:
        dest=Path(temp)
        seen=set()
        for zname in zips:
            zname=Path(zname)
            with zipfile.ZipFile(zname) as zh:
                err=zh.testzip()
                if err: raise ValueError(f'CRC failure inside {zname}: {err}')
                contents=zh.namelist()
                if len(contents)!=3: raise ValueError(f'{zname} should have exactly two paired CSVs and the README')
                m=[x for x in contents if x.endswith('_message_10.csv')]
                b=[x for x in contents if x.endswith('_orderbook_10.csv')]
                readme=[x for x in contents if x.endswith('LOBSTER_SampleFiles_ReadMe.txt')]
                if len(m)!=1 or len(b)!=1 or len(readme)!=1:
                    raise ValueError('Malformed official sample archive')
                match=re.fullmatch(r'([A-Z]+)_2012-06-21_34200000_57600000_message_10\.csv',m[0])
                if not match or b[0] != m[0].replace('_message_', '_orderbook_'):
                    raise ValueError('Unexpected session date or mismatched pairing')
                sym=match.group(1)
                if sym not in ('AAPL','MSFT','AMZN') or sym in seen:
                    raise ValueError('Unsupported/duplicated ticker')
                seen.add(sym)
                out=dest/sym;out.mkdir(parents=True)
                for member in (m[0],b[0]):
                    if Path(member).name!=member: raise ValueError('Unexpected nested paths')
                    with zh.open(member) as fin,(out/member).open('wb') as fout:
                        shutil.copyfileobj(fin,fout)
                provenance.append({'ticker':sym,'archive_name':zname.name,
                    'archive_bytes':zname.stat().st_size,'archive_sha256':sha256(zname),
                    'readme_sha256':hashlib.sha256(zh.read(readme[0])).hexdigest(),
                    'raw_files_not_redistributed':True})
        if seen != {'AAPL','MSFT','AMZN'}:
            raise ValueError('Expected all three AAPL, MSFT and AMZN archives')
        from importlib.util import spec_from_file_location, module_from_spec
        script=Path(__file__).with_name('07_lobster_empirical.py')
        spec=spec_from_file_location('phase7_lobster_empirical',str(script))
        module=module_from_spec(spec)
        spec.loader.exec_module(module)
        results=module.run(dest,root,reps=reps)
        (root/'phase7_provenance_manifest.json').write_text(json.dumps({'source_url':
                'https://php.lobsterdata.com/info/DataSamples.php',
                'scope':'NASDAQ Historical TotalView-ITCH LOBSTER sample, 21 June 2012, regular session',
                'zip_archives':provenance,'raw_rows_included_in_release':False},indent=2)+'\n')
        return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--zips',nargs=3,required=True)
    ap.add_argument('--output-dir',default='results/phase7')
    ap.add_argument('--bootstrap-reps',type=int,default=700)
    a=ap.parse_args()
    run(a.zips,output_dir=a.output_dir,reps=a.bootstrap_reps)
