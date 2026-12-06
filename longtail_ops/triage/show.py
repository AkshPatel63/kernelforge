"""Print a compact table from a triage results JSON. python3 triage/show.py triage/results/<file>.json"""
import json, sys
for r in json.load(open(sys.argv[1])):
    cfg = {k: v for k, v in r.get("cfg", {}).items() if not k.startswith("_")}
    print(f"\n## {r.get('case')} {cfg}  ({r.get('cfg', {}).get('_gpu')}, {r.get('wall_s')}s)")
    if "error" in r:
        print("  ERROR", r["error"]); print(r.get("tb", "")[-800:]); continue
    for k in r:
        if k.endswith("_import") or k == "approx_gflop":
            print(f"  note {k}: {r[k]}")
    for name, m in r["impls"].items():
        if "error" in m:
            print(f"  {name:<24} ERROR {m['error'][:200]}"); continue
        print(f"  {name:<24} direct {m.get('direct_us', float('nan')):>10.1f} us | graph {m.get('graph_us', float('nan')):>9.1f} us"
              f" | relL2 {m['rel_l2_vs_ref']:.1e} | {m.get('pct_of_bw_roofline', '-')}% BW | first {m['first_call_s']}s"
              + (f" | graph_err {m['graph_error'][:80]}" if 'graph_error' in m else ""))
