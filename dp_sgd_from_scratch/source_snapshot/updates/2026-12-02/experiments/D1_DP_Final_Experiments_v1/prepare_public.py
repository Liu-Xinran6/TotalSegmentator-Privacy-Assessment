"""Prepare a separate, scan-disjoint public-data simulation; no private data exported."""
import argparse, csv, hashlib, io, json, os, re, tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from prepare_scaling import process_one, Reject, PREPROCESS_SHA
from train_liver import frozen_partitions
from scaling_protocol import expanded_partitions, sha
from liver_protocol import ensure_reference, liver_label_id

PUBLIC_SEED = 'D1-public-liver-transfer-v1'

def select_order(rows, full, excluded):
    ids = [r['image_id'] for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != full or not all(re.fullmatch(r's[0-9]+', i) for i in ids):
        raise ValueError('Archive/metadata mismatch')
    if not set(excluded) <= full:
        raise ValueError('Missing excluded scan')
    return sorted((r['image_id'] for r in rows if r['split']=='train' and r['image_id'] not in excluded),
                  key=lambda i: hashlib.sha256((PUBLIC_SEED+':'+i).encode()).hexdigest())

def main():
    import sys
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True); ap.add_argument('--scale',type=Path,required=True)
    a=ap.parse_args(); os.umask(0o077); root=a.root.resolve(); scale=a.scale.resolve()
    code=root/'dataset_scaling_v1/code'
    if sha(code/'preprocess.py')!=PREPROCESS_SHA or sha(code/'common.py')!=sha(root/'bundle/code/common.py'):
        raise ValueError('Preprocessing code changed')
    sys.path.insert(0,str(code))
    from preprocess import process_subject
    from common import ORGANS, MIN_ORGAN_VOXELS, TARGET_SPACING_MM
    if TARGET_SPACING_MM!=8 or len(ORGANS)!=10: raise ValueError('Unexpected preprocessing')
    original,val,test=frozen_partitions(root)
    members,val,_,hashes=expanded_partitions(root,scale,original,val,test)
    _,ref_hash=ensure_reference(root,hashes)
    excluded=set(members+val+test)
    out=scale/'preprocessed/public_liver_transfer_v1'
    if out.exists(): raise FileExistsError('Public workspace exists: refuse overwrite')
    out.parent.mkdir(parents=True,exist_ok=True)
    archive=scale/'downloads/Totalsegmentator_dataset_v201.zip'
    if archive.stat().st_size!=23581218285: raise ValueError('Archive size mismatch')
    mask_names=sorted({src for _,sources in ORGANS.values() for src in sources})
    liver=liver_label_id(ORGANS)
    # Work in a new private staging directory; never modify original data.
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='public_liver_stage_') as stage:
        temp=Path(stage); dest=temp/'ready'; dest.mkdir(); raw=temp/'raw'; raw.mkdir()
        accepted=[]; rejected=0; digests={}
        with ZipFile(archive) as z:
            names=set(z.namelist()); full={n.split('/')[0] for n in names if n.endswith('/ct.nii.gz') and n.count('/')==1}
            rows=list(csv.DictReader(io.StringIO(z.read('meta.csv').decode('utf-8-sig')),delimiter=';'))
            if len(full)!=1228: raise ValueError('Unexpected archive count')
            for sid in select_order(rows,full,excluded):
                try:
                    arrays=process_one(z,names,sid,mask_names,raw,process_subject,MIN_ORGAN_VOXELS)
                    # Public-only eligibility; match liver task, not a private-data statistic.
                    if int(np.count_nonzero(arrays['label']==liver))<MIN_ORGAN_VOXELS: raise Reject('no usable liver')
                except Reject:
                    rejected+=1; continue
                path=dest/(sid+'.npz'); np.savez_compressed(path,ct=arrays['ct'],label=arrays['label'])
                accepted.append(sid); digests[sid]=sha(path)
                if len(accepted)%12==0: print('Public accepted:',len(accepted),flush=True)
                if len(accepted)==108: break
        if len(accepted)!=108 or len(set(accepted))!=108 or set(accepted)&excluded: raise ValueError('Insufficient disjoint public scans')
        protocol=dict(scope='public_dataset_simulation_scan_disjoint_not_patient_verified', seed=PUBLIC_SEED,
                      train=accepted[:96], validation=accepted[96:], sha256=digests,
                      parent_reference_sha256=ref_hash, liver_id=liver, rejected=rejected)
        (dest/'protocol.json').write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
        dest.rename(out)
    print('PUBLIC PREPARATION PASS: 96 train, 12 validation; zero scan ID overlap with N200/val10/MIA41',flush=True)

if __name__=='__main__': main()
