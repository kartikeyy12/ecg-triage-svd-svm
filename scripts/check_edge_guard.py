"""Show what the edge guard changes on every SIMULATED session in data/sim (baseline flags before/after)."""
import joblib

from ecg.analysis import analyse_recording
from ecg.config import ROOT, load_config
from ecg.edge import apply_edge_guard, distance_to_unusable_s
from ecg.recording import load_session

cfg = load_config()
bundle = joblib.load(ROOT / "models" / "ecg_pipeline.joblib")
guard = cfg["baseline"]["edge_guard_s"]
for d in sorted((ROOT / "data" / "sim").glob("*_sim")):
    rec = load_session(str(d), fs=cfg["fs_hz"])
    a = analyse_recording(rec, bundle, cfg)
    b = a["beats"]
    before = b.copy()
    apply_edge_guard(a, rec.fs, guard)
    y = a["table"].fe.y
    gone = before[before["flag_base"].eq(True) & ~a["beats"]["flag_base"].eq(True)]
    print(f"{d.name}: baseline flags {int(before['flag_base'].eq(True).sum())} -> {int(a['beats']['flag_base'].eq(True).sum())}, "
          f"any flag {int(before['flag'].eq(True).sum())} -> {int(a['beats']['flag'].eq(True).sum())}")
    for _, r in gone.iterrows():
        dist = distance_to_unusable_s(y, [int(r["sample"])], rec.fs)[0]
        print(f"    suppressed: t={r['time_s']:.2f}s base_dev={r['base_dev']:.1f} svm_class={r['svm_class']} "
              f"p_abn={r['p_abnormal']} distance to unusable={dist:.2f}s")
