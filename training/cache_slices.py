import os, csv, glob
import nibabel as nib, numpy as np
from skimage.transform import resize

DATA_ROOT = "/workspace/Data"
SPLIT_CSV = "/workspace/Data/subject_site_index.csv"
CACHE_DIR = "/workspace/fine_tuning/cache"
LIMIT = int(os.environ.get("LIMIT", "0"))

def preprocess_slice(sl):
    nz = sl[sl > 0]
    if nz.size == 0: return None
    lo, hi = np.percentile(nz, 0.5), np.percentile(nz, 99.5)
    sl = np.clip(sl, lo, hi)
    sl = (sl - sl.min()) / np.clip(sl.max()-sl.min(), 1e-8, None) * 255.0
    sl = np.stack([sl]*3, axis=-1)
    sl = resize(sl, (1024,1024,3), order=3, preserve_range=True, anti_aliasing=True)
    sl = sl/255.0
    return sl.astype(np.float32)

def get_box_from_mask(ms, orig_shape, box_size=1024, padding=5):
    ys, xs = np.where(ms > 0)
    if len(xs) == 0: return None
    H, W = orig_shape
    x0,x1 = max(0,xs.min()-padding), min(W,xs.max()+padding)
    y0,y1 = max(0,ys.min()-padding), min(H,ys.max()+padding)
    sx,sy = box_size/W, box_size/H
    return np.array([x0*sx,y0*sy,x1*sx,y1*sy], dtype=np.float32)

def find_paths(sub, site):
    anat=os.path.join(DATA_ROOT,site,sub,"ses-1","anat")
    t1=glob.glob(f"{anat}/*_desc-brainnorm_T1w.nii.gz")
    mk=glob.glob(f"{anat}/*_label-lesion_desc-T1lesion_mask.nii.gz")
    return (t1[0],mk[0]) if (t1 and mk) else (None,None)

def cache_split(which):
    outdir=os.path.join(CACHE_DIR, which)
    os.makedirs(outdir, exist_ok=True)
    rows=[]
    with open(SPLIT_CSV) as f:
        for r in csv.DictReader(f):
            if r["split"]==which: rows.append((r["subject"],r["site"]))
    if LIMIT: rows=rows[:LIMIT]
    manifest=[]
    n=0
    for si,(sub,site) in enumerate(rows):
        t1p,mkp=find_paths(sub,site)
        if t1p is None: continue
        try:
            t1i,mki=nib.load(t1p),nib.load(mkp)
            if not np.allclose(t1i.affine,mki.affine): continue
            t1=t1i.get_fdata(); mk=mki.get_fdata()
        except Exception: continue
        zs=np.where(mk.sum(axis=(0,1))>0)[0]
        for z in zs:
            pre=preprocess_slice(t1[:,:,z].T)
            if pre is None: continue
            mkT=mk[:,:,z].T
            box=get_box_from_mask(mkT, mkT.shape)
            if box is None: continue
            gt=resize(mkT.astype(np.float32),(256,256),order=0,preserve_range=True,anti_aliasing=False)
            gt=(gt>0.5).astype(np.float32)
            fname=f"{sub}_z{int(z)}.npz"
            np.savez_compressed(os.path.join(outdir,fname), img=pre, box=box, gt=gt)
            manifest.append(fname); n+=1
        if (si+1)%20==0: print(f"  {which}: {si+1}/{len(rows)} subjects, {n} slices", flush=True)
    with open(os.path.join(outdir,"manifest.txt"),"w") as f:
        f.write("\n".join(manifest))
    print(f"{which} DONE: {n} slices cached -> {outdir}", flush=True)

print("Caching train...", flush=True); cache_split("train")
print("Caching val...", flush=True);   cache_split("val")
print("ALL DONE", flush=True)
