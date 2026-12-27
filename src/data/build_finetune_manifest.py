import os, glob, json, random

TRAIN_MANIFEST = "/kaggle/working/pcov-kws-manifests/train_manifest.json"
AUG_DIR        = "/kaggle/working/target_kws_augmented"
OUT_DIR        = "/kaggle/working/pcov-kws-manifests"
FT_TRAIN_OUT   = os.path.join(OUT_DIR, "finetune_train_manifest.json")
FT_VAL_OUT     = os.path.join(OUT_DIR, "finetune_val_manifest.json")
HOLDOUT_OUT    = os.path.join(OUT_DIR, "real_holdout_manifest.json")
NEGGATE_OUT    = os.path.join(OUT_DIR, "neg_gate_manifest.json")   # ← NEW

N_SYNTH_WW_ANCHOR = 300     # ← capped low (was 400). Protects KPI-1, lets real dominate
N_SILENCE         = 300
N_UNKNOWN         = 2500    # ← was 600. Flood negatives
N_HARDNEG         = 1500    # ← was 400
N_VAL_PER_CLASS   = 200
N_NEG_GATE        = 300     # negatives held out for the selection gate
LABELS = {0:"WakeWord",1:"Silence",2:"Unknown",3:"HardNeg"}
random.seed(1337)

def sample(pool, n, name):
    if len(pool) <= n:
        print(f"  ⚠️ {name}: want {n}, have {len(pool)} — using all"); return list(pool)
    return random.sample(pool, n)

def collect_real(split):
    out = []
    for spk in sorted(os.listdir(AUG_DIR)):
        d = os.path.join(AUG_DIR, spk, split)
        for f in sorted(glob.glob(os.path.join(d,"*.wav"))):
            out.append({"path": f, "kws_label": 0, "spk_label": -1})
    return out

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(TRAIN_MANIFEST) as f: big = json.load(f)
    buckets = {0:[],1:[],2:[],3:[]}
    for it in big:
        if it["kws_label"] in buckets: buckets[it["kws_label"]].append(it)
    print("Big manifest:", {LABELS[k]: len(v) for k,v in buckets.items()})

    real_train = collect_real("train")
    real_heldout = collect_real("heldout")
    print(f"Real train: {len(real_train)} | Real heldout: {len(real_heldout)}")

    synth_ww = sample(buckets[0], N_SYNTH_WW_ANCHOR, "synth WW anchor")
    silence  = sample(buckets[1], N_SILENCE, "Silence")
    unknown  = sample(buckets[2], N_UNKNOWN, "Unknown")
    hardneg  = sample(buckets[3], N_HARDNEG, "HardNeg")

    ft_train = real_train + synth_ww + silence + unknown + hardneg
    random.shuffle(ft_train)
    used = {(it["path"], it.get("chunk_idx")) for it in ft_train}

    # val slice (synthetic, KPI regression visibility)
    ft_val = []
    for lbl in [0,1,2,3]:
        avail = [it for it in buckets[lbl] if (it["path"],it.get("chunk_idx")) not in used]
        ft_val += sample(avail, N_VAL_PER_CLASS, f"val {LABELS[lbl]}")
    random.shuffle(ft_val)
    used |= {(it["path"], it.get("chunk_idx")) for it in ft_val}

    # NEW: dedicated negative gate set (Unknown + HardNeg the model must REJECT)
    neg_gate = []
    for lbl in [2,3]:
        avail = [it for it in buckets[lbl] if (it["path"],it.get("chunk_idx")) not in used]
        neg_gate += sample(avail, N_NEG_GATE//2, f"neg_gate {LABELS[lbl]}")
    random.shuffle(neg_gate)

    for path, data, name in [
        (FT_TRAIN_OUT, ft_train, "finetune_train"),
        (FT_VAL_OUT, ft_val, "finetune_val"),
        (HOLDOUT_OUT, real_heldout, "real_holdout (real WW must FIRE)"),
        (NEGGATE_OUT, neg_gate, "neg_gate (must REJECT)"),
    ]:
        with open(path,"w") as f: json.dump(data,f)
        print(f"✅ {name}: {len(data)} → {path}")

    comp = {0:0,1:0,2:0,3:0}
    for it in ft_train: comp[it["kws_label"]] += 1
    print("\n" + "="*50 + "\nFINE-TUNE TRAIN COMPOSITION\n" + "="*50)
    for k in [0,1,2,3]: print(f"  {LABELS[k]:>9}: {comp[k]}")
    print(f"\n  WakeWord total: {comp[0]} (real = {len(real_train)} = "
          f"{100*len(real_train)/max(comp[0],1):.0f}%)")
    print(f"  TOTAL: {len(ft_train)}")

if __name__ == "__main__":
    main()
