import os, numpy as np

CACHE_IN  = os.environ.get("CACHE_IN",  "/workspace/fine_tuning/cache")
CACHE_OUT = os.environ.get("CACHE_OUT", "/workspace/fine_tuning/cache_sam")
LIMIT     = int(os.environ.get("LIMIT", "0"))   # smoke test: only N slices per split

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD  = np.array([58.395, 57.12, 57.375], dtype=np.float32)

def renorm_split(which):
    indir  = os.path.join(CACHE_IN,  which)
    outdir = os.path.join(CACHE_OUT, which)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(indir, "manifest.txt")) as f:
        files = [l.strip() for l in f if l.strip()]
    if LIMIT: files = files[:LIMIT]
    n = 0
    for fn in files:
        d = np.load(os.path.join(indir, fn))
        img01 = d["img"].astype(np.float32)          # (1024,1024,3), [0,1], MedSAM-norm
        sam = ((img01 * 255.0) - MEAN) / STD          # ImageNet norm, matches frozen SAM sweep
        sam = sam.astype(np.float16)                  # compress image only
        np.savez_compressed(os.path.join(outdir, fn),
                            img=sam, box=d["box"], gt=d["gt"])  # box, gt untouched
        n += 1
        if n == 1:
            print(f"  {which} sample: img dtype={sam.dtype} shape={sam.shape} "
                  f"min={sam.min():.3f} max={sam.max():.3f} mean={sam.mean():.3f}", flush=True)
        if n % 2000 == 0:
            print(f"  {which}: {n}/{len(files)}", flush=True)
    with open(os.path.join(outdir, "manifest.txt"), "w") as f:
        f.write("\n".join(files))
    print(f"{which} DONE: {n} slices -> {outdir}", flush=True)

for split in ("train", "val"):
    print(f"Re-normalizing {split}...", flush=True)
    renorm_split(split)
print("ALL DONE", flush=True)
