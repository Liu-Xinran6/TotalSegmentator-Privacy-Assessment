"""Internal scan-level extension. Run alongside unchanged preprocess.py and common.py."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

SEED = 'D1-scaling-20261118-v1'
PREPROCESS_SHA = 'f4db0267355fdee3879c2873f7346d071d66b886757788d8681c0a4d3fdfb5d1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_id(s):
    return isinstance(s, str) and re.fullmatch(r's[0-9]+', s) is not None


def groups(root):
    source = root / 'bundle/splits/split_1.json'
    p = json.loads((root / 'protocol_split1_600ep_v1/protocol.json').read_text())
    s = json.loads(source.read_text())
    a = json.loads((root / 'protocol_split1_600ep_v1/mia_splits/split_1.json').read_text())
    if sha(source) != p['source_sha256']:
        raise ValueError('Source split hash mismatch')
    m,v,t = s['members'],p['validation_ids'],p['mia_test_nonmember_ids']
    if [len(g) for g in (m,v,t)] != [51,10,41] or len(set(m+v+t)) != 102 or not all(map(safe_id,m+v+t)):
        raise ValueError('Invalid frozen partitions')
    if set(v+t) != set(s['non_members']) or set(a['members']) != set(m) or set(a['non_members']) != set(t):
        raise ValueError('Frozen MIA partition mismatch')
    return m,v,t


def candidate_order(rows, original, full):
    ids = [r['image_id'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != full or not all(map(safe_id,ids)) or not set(original) <= full:
        raise ValueError('Metadata/ZIP ID mismatch')
    return sorted((r['image_id'] for r in rows if r['split']=='train' and r['image_id'] not in original),
                  key=lambda i: hashlib.sha256((SEED+':'+i).encode()).hexdigest())


def atomic_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2)+'\n')
    os.replace(temp,path)


def freeze(path,obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError('Existing frozen record differs; refuse overwrite')
    else:
        atomic_json(path,obj)


def make_split(m,v,t,accepted,n):
    train=m+accepted[:n-51]
    if len(train)!=n or len(set(train+v+t))!=n+51:
        raise ValueError('Expanded partition invalid')
    return dict(scope='internal_scan_level_only',members=train,validation_ids=v,mia_test_nonmember_ids=t,
                n_train=n,selection_seed=SEED)


class Reject(Exception):
    pass


def process_one(z,names,sid,mask_names,rawdir,process_subject,threshold):
    import numpy as np
    import nibabel as nib
    paths=['ct.nii.gz']+[f'segmentations/{m}.nii.gz' for m in mask_names]
    if any(f'{sid}/{p}' not in names for p in paths):
        raise Reject('missing_required_mask')
    with tempfile.TemporaryDirectory(dir=rawdir,prefix='scan_') as tmp:
        folder=Path(tmp)
        (folder/'segmentations').mkdir()
        for p in paths:
            with z.open(f'{sid}/{p}') as src, (folder/p).open('wb') as dst:
                shutil.copyfileobj(src,dst)
        ct=nib.as_closest_canonical(nib.load(folder/'ct.nii.gz'))
        if len(ct.shape)!=3 or not np.isfinite(ct.affine).all() or not np.all(np.array(ct.header.get_zooms()[:3])>0):
            raise Reject('invalid_ct_geometry')
        for m in mask_names:
            mask=nib.as_closest_canonical(nib.load(folder/'segmentations'/f'{m}.nii.gz'))
            if ct.shape!=mask.shape or not np.allclose(ct.affine,mask.affine,atol=1e-3,rtol=0):
                raise Reject('mask_geometry_mismatch')
        arrays,info=process_subject(folder)
    a,l,s,sp=(arrays[k] for k in ('ct','label','soft','spacing'))
    if a.ndim!=3 or a.shape!=l.shape or s.shape!=(10,)+a.shape or sp.shape!=(3,) or l.dtype.kind not in 'ui' or l.max()>10 or l.min()<0 or not all(np.isfinite(x).all() for x in (a,s,sp)) or np.any(sp<=0) or np.any(s<0) or np.any(s>1):
        raise Reject('invalid_preprocessed_arrays')
    if not info['eligible'] or max(int((l==i).sum()) for i in range(1,11))<threshold:
        raise Reject('ineligible_organ_volume')
    return arrays


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scale',type=Path,required=True)
    p.add_argument('--target',type=int,choices=[200,500],required=True)
    args=p.parse_args()
    os.umask(0o077)
    root=args.root.resolve(); scale=args.scale.resolve()
    workspace=root/'dataset_scaling_v1'; code=workspace/'code'
    import sys
    sys.path.insert(0,str(code))
    if sha(code/'preprocess.py')!=PREPROCESS_SHA or sha(code/'common.py')!=sha(root/'bundle/code/common.py'):
        raise ValueError('Original preprocessing code mismatch')
    from preprocess import process_subject
    from common import ORGANS, MIN_ORGAN_VOXELS, TARGET_SPACING_MM, HU_CLIP
    if len(ORGANS)!=10 or MIN_ORGAN_VOXELS!=30 or TARGET_SPACING_MM!=8 or tuple(HU_CLIP)!=(-1024.,2000.):
        raise ValueError('Unexpected preprocessing constants')
    import numpy as np
    m,v,t=groups(root)
    proto=workspace/'protocols'; raw=scale/'raw'; out=scale/'preprocessed'/'scaling_v1'
    out.mkdir(parents=True,exist_ok=True)
    archive=scale/'downloads/Totalsegmentator_dataset_v201.zip'
    if archive.stat().st_size!=23581218285:
        raise ValueError('Unexpected archive size; verify MD5 separately before run')
    mask_names=sorted({src for _,sources in ORGANS.values() for src in sources})
    with ZipFile(archive) as z:
        names=set(z.namelist()); full={n.split('/')[0] for n in names if n.endswith('/ct.nii.gz') and n.count('/')==1}
        rows=list(csv.DictReader(io.StringIO(z.read('meta.csv').decode('utf-8-sig')),delimiter=';'))
        order=candidate_order(rows,set(m+v+t),full)
        if len(full)!=1228 or len(order)!=984:
            raise ValueError('Unexpected dataset counts')
        freeze(proto/'candidate_order_v1.json',dict(seed=SEED,ordered_ids=order,preprocess_sha256=PREPROCESS_SHA,common_sha256=sha(code/'common.py'),archive_md5_expected='fe250e5718e0a3b5df4c4ea9d58a62fe'))
        # Journal is private and identifies scans. Only one job may run at a time.
        journal=out/'journal.json'; state=json.loads(journal.read_text()) if journal.exists() else []
        if [r['id'] for r in state]!=order[:len(state)]:
            raise ValueError('Journal not a prefix of frozen candidate ordering')
        accepted=[]
        for r in state:
            if r['status']=='accepted':
                path=out/(r['id']+'.npz')
                if sha(path)!=r['sha256']:
                    raise ValueError('Previously accepted NPZ missing or changed')
                accepted.append(r['id'])
            elif r['status']!='rejected':
                raise ValueError('Invalid journal state')
        # Recover only an unjournaled output from interruption; redo it deterministically.
        print(f'Official training candidates: {len(order)}; original exclusions: 102',flush=True)
        print(f'Target: {args.target}; previously accepted: {len(accepted)}',flush=True)
        for sid in order[len(state):]:
            if len(accepted)>=args.target-51: break
            path=out/(sid+'.npz')
            try:
                arrays=process_one(z,names,sid,mask_names,raw,process_subject,MIN_ORGAN_VOXELS)
            except Reject as e:
                state.append(dict(id=sid,status='rejected',reason=str(e)))
            else:
                tmp=path.with_suffix('.tmp')
                with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
                os.replace(tmp,path)
                state.append(dict(id=sid,status='accepted',sha256=sha(path)))
                accepted.append(sid)
            atomic_json(journal,state)
            if len(state)%10==0 or len(accepted)==args.target-51:
                print(f'Examined: {len(state)}; accepted: {len(accepted)}; rejected: {len(state)-len(accepted)}',flush=True)
        if len(accepted)<args.target-51: raise RuntimeError('Insufficient compatible candidates')
        for n in (200,500):
            if n>args.target: continue
            split=make_split(m,v,t,accepted,n)
            freeze(proto/f'split_n{n}_v1.json',split)
        print('=== Expanded partition audit ===',flush=True)
        print(f'Train: {args.target} (51 original + {args.target-51} additional)',flush=True)
        print('Validation: 10; reserved MIA nonmembers: 41',flush=True)
        print('Scan ID overlap: 0; official test/val additions: 0',flush=True)
        print('SCALING DATA PREPARATION: PASS (scan-level only)',flush=True)

if __name__=='__main__':
    main()
