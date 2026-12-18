# -*- coding: utf-8 -*-
"""
Skrip evaluasi untuk artikel MusicGen-Small fine-tuned (jalankan di Google Colab T4).

Prasyarat: lingkungan yang sama dengan Sel 1 server (Drive ter-mount, jembatan xformers->SDPA,
audiocraft terpasang, bobot ringan best_fp16.pt atau checkpoint.th tersedia).

Isi:
  A. Validation cross-entropy: pretrained vs fine-tuned (pada valid.jsonl yang sama)
  B. CLAP score (kepatuhan teks-genre): pretrained vs fine-tuned, seed identik
  C. Benchmark RTF + VRAM puncak: durasi 15/30/60/120 s, extend_stride 8 vs 15, FP32 vs FP16
  D. Akurasi estimasi BPM (algoritma ala browser) vs librosa -> MAE

Semua hasil disimpan ke CSV di OUT_DIR. Salin angkanya ke Tabel 4-7 pada artikel.
Catatan: API internal audiocraft dapat berbeda antarversi; jika bagian A gagal, cek
`MusicGen.lm.compute_predictions` pada versi audiocraft yang terpasang.
"""
import os, sys, json, time, gc, random, subprocess
import numpy as np, pandas as pd, torch, torch.nn.functional as F, librosa, soundfile as sf

sys.path.insert(0, "/content/audiocraft")
from audiocraft.models import MusicGen

# ----------------------------- KONFIGURASI -----------------------------
CKPT_SLIM = "/content/drive/MyDrive/MusicGen_Checkpoints/xps/cbf0661b/best_fp16.pt"
CKPT_FULL = "/content/drive/MyDrive/MusicGen_Checkpoints/xps/cbf0661b/checkpoint.th"
VALID_JSONL = "/content/audiocraft/egs/custom_music/valid.jsonl"
OUT_DIR = "/content/drive/MyDrive/MusicGen_Eval"
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = "cuda"
SEED = 42
N_VALID_CLIPS = 200            # subset validasi (kecilkan jika lambat)
PROMPTS = {                    # 6 genre x 5 seed = 30 sampel per model
    "slow": "slow tempo emotional ballad, soft acoustic piano, warm strings",
    "chinese": "traditional chinese instrumental, guzheng, erhu, dizi, melodic",
    "japan": "japanese instrumental, koto, shamisen, shakuhachi, calm",
    "rock": "energetic rock instrumental, distorted electric guitar, driving drums",
    "lofi": "lo-fi chill hip hop instrumental, warm electric piano, mellow beat",
    "jazz": "smooth jazz instrumental, saxophone melody, walking bass, brushed drums",
}
SEEDS = [1, 2, 3, 4, 5]
GEN_DUR = 15


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_finetuned_weights():
    """Kembalikan state_dict mentah (kunci asli checkpoint, float32). Pemetaan kunci dilakukan di get_model."""
    if os.path.exists(CKPT_SLIM):
        sd = torch.load(CKPT_SLIM, map_location="cpu", weights_only=True)
    else:
        pkg = torch.load(CKPT_FULL, map_location="cpu", weights_only=False)
        sd = pkg["best_state"]["model"] if "best_state" in pkg else pkg["model"]
    return {k: (v.float() if torch.is_floating_point(v) else v) for k, v in sd.items()}


def remap_keys(raw, ref_keys):
    """Petakan kunci checkpoint ke kunci model: coba apa adanya, lalu tanpa awalan 'model.'/'lm.'."""
    ref, out = set(ref_keys), {}
    for k, v in raw.items():
        for cand in (k, k[6:] if k.startswith("model.") else None, k[3:] if k.startswith("lm.") else None):
            if cand is not None and cand in ref:
                out[cand] = v
                break
    return out


def get_model(finetuned: bool):
    m = MusicGen.get_pretrained("facebook/musicgen-small", device=DEVICE)
    if finetuned:
        sd = remap_keys(load_finetuned_weights(), m.lm.state_dict().keys())
        res = m.lm.load_state_dict(sd, strict=False)
        print(f"[fine-tuned] dimuat={len(sd)} missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
        assert len(res.missing_keys) == 0, f"Masih ada kunci hilang: {res.missing_keys[:5]}"
    return m


# ----------------------------- A. VALIDATION CE -----------------------------
DATASET_DIRS = ["/content/dataset_ready",
                "/content/drive/MyDrive/dataset_ready_backup"]


def read_manifest(path, n):
    """Pakai valid.jsonl jika ada; jika tidak (sesi Colab baru), bangun ulang dari dataset di Drive."""
    if os.path.exists(path):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    else:
        print("valid.jsonl tidak ada -> dibangun ulang dari dataset di Drive")
        src = next((d for d in DATASET_DIRS if os.path.isdir(d)
                    and any(f.endswith(".wav") for f in os.listdir(d))), None)
        assert src, "Folder dataset tidak ditemukan (dataset_ready / dataset_ready_backup)"
        wavs = sorted(f for f in os.listdir(src) if f.endswith(".wav"))
        print(f"sumber: {src} | {len(wavs)} klip")
        entries = []
        for fn in wavs:
            tp = os.path.join(src, os.path.splitext(fn)[0] + ".txt")
            desc = open(tp, encoding="utf-8").read().strip() if os.path.exists(tp) \
                   else "instrumental music, melodic, high quality"
            entries.append({"path": os.path.join(src, fn), "description": desc})
        random.seed(42); random.shuffle(entries)
        rows = entries[int(len(entries) * 0.9):]       # 10% terakhir = validasi
    random.Random(SEED).shuffle(rows)
    return rows[:n]


@torch.no_grad()
def valid_ce(model, rows, bs=4):
    from audiocraft.modules.conditioners import ConditioningAttributes
    model.lm.eval()
    tot, cnt = 0.0, 0
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        wavs = []
        for r in batch:
            y, _ = librosa.load(r["path"], sr=32000, mono=True, duration=10.0)
            y = np.pad(y, (0, max(0, 320000 - len(y))))[:320000]
            wavs.append(torch.from_numpy(y)[None])
        wav = torch.stack(wavs).to(DEVICE)                       # [B,1,T]
        codes, _ = model.compression_model.encode(wav)           # [B,K,S]
        attrs = [ConditioningAttributes(text={"description": r["description"]}) for r in batch]
        tok = model.lm.condition_provider.tokenize(attrs)
        cond = model.lm.condition_provider(tok)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.lm.compute_predictions(codes, [], condition_tensors=cond)
        logits, mask = out.logits, out.mask                      # [B,K,S,card], [B,K,S]
        ce = 0.0
        for k in range(codes.shape[1]):
            ce += F.cross_entropy(logits[:, k][mask[:, k]].float(), codes[:, k][mask[:, k]])
        ce /= codes.shape[1]
        tot += ce.item() * len(batch); cnt += len(batch)
    return tot / cnt


def run_A():
    rows = read_manifest(VALID_JSONL, N_VALID_CLIPS)
    res = []
    for name, ft in [("pretrained", False), ("fine-tuned", True)]:
        m = get_model(ft)
        ce = valid_ce(m, rows)
        res.append({"model": name, "n_clips": len(rows), "valid_ce": ce, "ppl": float(np.exp(ce))})
        print(res[-1]); del m; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(res).to_csv(f"{OUT_DIR}/A_valid_ce.csv", index=False)


# ----------------------------- B. CLAP SCORE -----------------------------
def _feat(x):
    """Kompatibel lintas versi transformers: tensor langsung atau ModelOutput."""
    if torch.is_tensor(x):
        return x
    return x.pooler_output if getattr(x, "pooler_output", None) is not None else x[0]


def run_B():
    from transformers import ClapModel, ClapProcessor
    clap = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(DEVICE).eval()
    proc = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
    rows = []
    for name, ft in [("pretrained", False), ("fine-tuned", True)]:
        m = get_model(ft)
        m.set_generation_params(use_sampling=True, top_k=150, temperature=0.9, cfg_coef=4.5, duration=GEN_DUR)
        for genre, prompt in PROMPTS.items():
            for s in SEEDS:
                seed_all(s)
                with torch.inference_mode():
                    wav = m.generate([prompt], progress=False)[0, 0].cpu().numpy()
                y48 = librosa.resample(wav, orig_sr=32000, target_sr=48000)
                with torch.no_grad():
                    ai = proc(audio=y48, sampling_rate=48000, return_tensors="pt").to(DEVICE)
                    ti = proc(text=[prompt], return_tensors="pt", padding=True).to(DEVICE)
                    ae = F.normalize(_feat(clap.get_audio_features(**ai)), dim=-1)
                    te = F.normalize(_feat(clap.get_text_features(**ti)), dim=-1)
                rows.append({"model": name, "genre": genre, "seed": s, "clap": float((ae * te).sum())})
        del m; gc.collect(); torch.cuda.empty_cache()
    df = pd.DataFrame(rows); df.to_csv(f"{OUT_DIR}/B_clap_raw.csv", index=False)
    summ = df.groupby(["model", "genre"]).clap.agg(["mean", "std"]).round(4)
    summ.to_csv(f"{OUT_DIR}/B_clap_summary.csv"); print(summ)
    print(df.groupby("model").clap.agg(["mean", "std"]).round(4))
    # (Opsional) FAD: pip install frechet_audio_distance, lalu bandingkan folder hasil generate vs klip valid.


# ----------------------------- C. BENCHMARK RTF / VRAM -----------------------------
def run_C(repeats=3):
    m = get_model(True)
    rows = []
    m.set_generation_params(duration=5); m.generate(["warm up"], progress=False)  # pemanasan
    for dur in (15, 30, 60, 120):
        for stride in (8, 15):
            for prec in ("fp32", "fp16"):
                for r in range(repeats):
                    m.set_generation_params(use_sampling=True, top_k=150, temperature=0.9,
                                            cfg_coef=4.5, duration=dur, extend_stride=stride)
                    seed_all(42); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize(); t0 = time.time()
                    with torch.inference_mode():
                        if prec == "fp16":
                            with torch.autocast("cuda", dtype=torch.float16):
                                m.generate(["slow tempo emotional ballad, soft piano"], progress=False)
                        else:
                            m.generate(["slow tempo emotional ballad, soft piano"], progress=False)
                    torch.cuda.synchronize(); t = time.time() - t0
                    rows.append({"durasi_s": dur, "extend_stride": stride, "presisi": prec, "ulangan": r + 1,
                                 "waktu_render_s": t, "RTF": t / dur,
                                 "vram_puncak_GB": torch.cuda.max_memory_allocated() / 1024**3})
                    print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(f"{OUT_DIR}/C_benchmark_raw.csv", index=False)
    summ = df.groupby(["durasi_s", "extend_stride", "presisi"])[["waktu_render_s", "RTF", "vram_puncak_GB"]].agg(["mean", "std"]).round(3)
    summ.to_csv(f"{OUT_DIR}/C_benchmark_summary.csv"); print(summ)
    del m; gc.collect(); torch.cuda.empty_cache()


# ----------------------------- D. BPM: ALGORITMA BROWSER vs LIBROSA -----------------------------
def bpm_browser_like(y, sr=32000, frame_ms=50, thr_ratio=0.18, min_gap=0.35):
    """Replika logika di music_studio-v2.html: RMS 50 ms -> puncak kenaikan energi -> median selisih."""
    n = int(sr * frame_ms / 1000)
    rms = np.array([np.sqrt(np.mean(y[i:i + n] ** 2)) for i in range(0, len(y) - n, n)])
    d = np.diff(rms, prepend=rms[0])
    thr = max(rms.max() * 0.10, 1e-6)
    peaks, last = [], -1e9
    for i in range(1, len(d) - 1):
        t = i * frame_ms / 1000
        if d[i] > thr * 0.3 and d[i] >= d[i - 1] and d[i] >= d[i + 1] and t - last >= min_gap:
            peaks.append(t); last = t
    if len(peaks) < 3:
        return float("nan")
    bpm = 60.0 / float(np.median(np.diff(peaks)))
    while bpm < 70: bpm *= 2          # lipat oktaf ke rentang wajar
    while bpm > 180: bpm /= 2
    return bpm


def run_D(folder=None):
    """folder: kumpulan .wav (mis. hasil generate atau klip validasi). Default: 40 klip validasi 10 s."""
    files = sorted(__import__("glob").glob(f"{folder}/*.wav"))[:40] if folder else \
            [r["path"] for r in read_manifest(VALID_JSONL, 40)]
    rows = []
    for f in files:
        y, sr = librosa.load(f, sr=32000, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        ref = float(np.atleast_1d(tempo)[0])
        est = bpm_browser_like(y, sr)
        # toleransi oktaf: pilih kelipatan {0.5,1,2} terdekat ke referensi
        cand = [est * k for k in (0.5, 1, 2)]
        est_adj = min(cand, key=lambda c: abs(c - ref)) if not np.isnan(est) else est
        rows.append({"file": os.path.basename(f), "bpm_librosa": ref, "bpm_browser_like": est,
                     "abs_err": abs(est - ref), "abs_err_octave_adj": abs(est_adj - ref)})
    df = pd.DataFrame(rows).dropna(); df.to_csv(f"{OUT_DIR}/D_bpm.csv", index=False)
    print("MAE mentah (BPM):", df.abs_err.mean().round(2), "| MAE koreksi oktaf:", df.abs_err_octave_adj.mean().round(2),
          "| n =", len(df))
    print("Catatan: ini replika Python dari algoritma browser; untuk klaim final, ekspor BPM dari HTML dan bandingkan.")


if __name__ == "__main__":
    run_A()   # ~10-20 menit
    run_B()   # ~30-40 menit (60 sampel 15 s)
    run_C()   # ~60+ menit (48 run); kurangi repeats / durasi jika perlu
    run_D()   # ~2 menit
    print("Selesai. CSV di:", OUT_DIR)
