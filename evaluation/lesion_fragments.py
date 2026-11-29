import glob, numpy as np, nibabel as nib, csv
from scipy.ndimage import label, distance_transform_edt

subs = sorted(glob.glob('/workspace/Data/R*/sub-r*/ses-1/anat/*label-lesion*mask.nii.gz'))
st = np.ones((3,3,3), int)   # 26-connectivity

rows=[]
for n,p in enumerate(subs):
    sid = p.split('/')[4]; site = p.split('/')[3]
    r = {'subject':sid,'site':site}
    try: m = nib.load(p).get_fdata() > 0
    except Exception: r['status']='ERR'; rows.append(r); continue
    if m.sum()==0: r['status']='EMPTY'; rows.append(r); continue

    lab, ncc = label(m, structure=st)
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(-sizes)
    r['total_voxels']=int(m.sum())
    r['n_components']=int(ncc)
    r['largest']=int(sizes[order[0]])
    r['largest_frac']=round(float(sizes[order[0]]/m.sum()),4)
    r['n_ge_10']=int((sizes>=10).sum())
    r['n_ge_100']=int((sizes>=100).sum())
    r['second']=int(sizes[order[1]]) if ncc>1 else 0

    # distance from the largest component to the nearest other component
    if ncc > 1:
        big = lab == (order[0]+1)
        d = distance_transform_edt(~big)
        r['gap_mm'] = round(float(d[m & ~big].min()), 1)
        r['gap_mm_2nd'] = round(float(d[lab==(order[1]+1)].min()), 1)
    else:
        r['gap_mm']=0.0; r['gap_mm_2nd']=0.0
    r['status']='OK'
    rows.append(r)
    if (n+1)%200==0: print(n+1, flush=True)

hdr=['subject','site','total_voxels','n_components','largest','largest_frac','second','n_ge_10','n_ge_100','gap_mm','gap_mm_2nd','status']
with open('/workspace/lesion_fragments.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=hdr); w.writeheader()
    for r in rows: w.writerow({k:r.get(k,'') for k in hdr})

ok=[r for r in rows if r.get('status')=='OK']
import statistics as s
print('subjects OK:', len(ok))
for k in ['n_components','n_ge_100','largest_frac','gap_mm_2nd']:
    v=sorted(r[k] for r in ok)
    print(f'{k:14s} min {v[0]}  p25 {v[len(v)//4]}  median {v[len(v)//2]}  p75 {v[3*len(v)//4]}  max {v[-1]}')
print('with >1 component of >=100 vox:', sum(1 for r in ok if r['n_ge_100']>1))
