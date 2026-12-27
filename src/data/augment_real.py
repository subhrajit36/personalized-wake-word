import os, glob, random
import numpy as np, librosa, soundfile as sf
from tqdm import tqdm

INPUT_ROOT = "/kaggle/input/datasets/tigermilktaken/target-kws/target_kws"   # one sub-folder of wavs per speaker
OUTPUT_DIR = "/kaggle/working/target_kws_augmented"
SR = 16000
TARGET_LEN = SR * 1
HELDOUT_PER_SPK = 7
AUG_PER_CLIP = 25                 # ← was 2. 150 clips × 26 ≈ ~3900 WakeWord
PITCH_RANGE = (-3.0, 3.0)
SPEED_RANGE = (0.90, 1.10)
GAIN_RANGE  = (0.6, 1.0)          # volume jitter (peak target)
SILENCE_TOP_DB = 40
random.seed(1337); np.random.seed(1337)

def load_align_1s(path):
    y, sr = librosa.load(path, sr=SR, mono=True)
    if y.size == 0: return None
    orig = len(y)
    yt, _ = librosa.effects.trim(y, top_db=SILENCE_TOP_DB)
    if yt.size == 0: yt = y
    if len(yt) < TARGET_LEN <= orig: yt = y     # over-trim guard
    if len(yt) > TARGET_LEN:
        hop = SR // 100; best_s, best_e = 0, -1.0
        for s in range(0, len(yt) - TARGET_LEN + 1, hop):
            e = float(np.sum(yt[s:s+TARGET_LEN]**2))
            if e > best_e: best_e, best_s = e, s
        yt = yt[best_s:best_s+TARGET_LEN]
    return yt.astype(np.float32)

def augment(y):
    out = librosa.effects.time_stretch(y.copy(), rate=random.uniform(*SPEED_RANGE))
    out = librosa.effects.pitch_shift(out, sr=SR, n_steps=random.uniform(*PITCH_RANGE))
    if len(out) > TARGET_LEN:
        out = out[:TARGET_LEN]
    if len(out) < TARGET_LEN:                              # ← ADD
        out = np.pad(out, (0, TARGET_LEN - len(out)))      # ← ADD
    peak = np.max(np.abs(out)) + 1e-6
    out = out / peak * random.uniform(*GAIN_RANGE)
    return out.astype(np.float32)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary = {}
    for in_dir in sorted(d for d in glob.glob(os.path.join(INPUT_ROOT, "*")) if os.path.isdir(d)):
        spk = os.path.basename(in_dir)
        files = sorted(glob.glob(os.path.join(in_dir, "*.wav")))
        if not files:
            print(f"⚠️ No wavs for {spk} in {in_dir}"); continue
        random.Random(42).shuffle(files)
        heldout, trainf = files[:HELDOUT_PER_SPK], files[HELDOUT_PER_SPK:]
        ot = os.path.join(OUTPUT_DIR, spk, "train")
        oh = os.path.join(OUTPUT_DIR, spk, "heldout")
        os.makedirs(ot, exist_ok=True); os.makedirs(oh, exist_ok=True)

        nh = 0
        for f in heldout:
            y = load_align_1s(f)
            if y is None: continue
            base = os.path.splitext(os.path.basename(f))[0]
            sf.write(os.path.join(oh, f"{base}.wav"), y, SR); nh += 1

        nt = 0
        for f in tqdm(trainf, desc=f"Augmenting {spk}", leave=False):
            y = load_align_1s(f)
            if y is None: continue
            base = os.path.splitext(os.path.basename(f))[0]
            sf.write(os.path.join(ot, f"{base}_orig.wav"), y, SR); nt += 1
            for i in range(AUG_PER_CLIP):
                try:
                    ya = augment(y)
                    if ya is None or ya.size == 0: continue
                    sf.write(os.path.join(ot, f"{base}_aug{i}.wav"), ya, SR); nt += 1
                except Exception as e:
                    print(f"  skip {base}_{i}: {e}")
        summary[spk] = (len(files), nh, nt)

    print("\n" + "="*55 + "\nAUGMENTATION SUMMARY\n" + "="*55)
    tt = th = 0
    for spk,(i,h,t) in summary.items():
        print(f"{spk:>10} | in:{i:>3} | heldout:{h:>2} | train(orig+aug):{t:>5}")
        tt += t; th += h
    print("-"*55); print(f"TOTAL train: {tt} | TOTAL heldout: {th}")

if __name__ == "__main__":
    main()
