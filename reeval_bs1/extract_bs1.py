"""Compact extract of batch-1 SQA/MME and MMBench-EN dev results for offline rescoring (runs on fatq)."""
import ast, glob, json, os, sys

ROOT = "/var/scratch/skalra/flexllava"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def as_obj(v):
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except Exception:
            return v
    return v


summary = []
for tree in ("eval_logs_bs1", "eval_logs_mmbench"):
    for res in sorted(glob.glob(f"{ROOT}/{tree}/*/*/*/results.json")):
        run_dir = os.path.dirname(res)
        ckpt, budget = res.split("/")[-4], res.split("/")[-3]
        r = json.load(open(res))
        summary.append({"tree": tree, "ckpt": ckpt, "budget": budget, "dir": run_dir,
                        "results": r.get("results"), "n_samples": r.get("n-samples")})
        if tree == "eval_logs_bs1":
            d = json.load(open(f"{run_dir}/scienceqa_img.json"))
            with open(f"{OUT}/sqa__{ckpt}__{budget}.jsonl", "w") as f:
                for s in d["logs"]:
                    f.write(json.dumps({"doc_id": s.get("doc_id"), "exact_match": s.get("exact_match"),
                                        "target": s.get("target"), "resp": str(s.get("filtered_resps"))[:200]}) + "\n")
        if tree == "eval_logs_mmbench":
            d = json.load(open(f"{run_dir}/mmbench_en_dev.json"))
            rows = []
            for s in d["logs"]:
                g = as_obj(s.get("gpt_eval_score"))
                if not isinstance(g, dict):
                    g = {"raw": str(g)[:500]}
                g = {k: v for k, v in g.items() if k != "hint" and not (isinstance(v, str) and len(v) > 2000)}
                g["resps"] = str(s.get("resps"))[:500]
                g["doc_id"] = s.get("doc_id")
                rows.append(g)
            with open(f"{OUT}/mmb__{ckpt}__{budget}.jsonl", "w") as f:
                for g in rows:
                    f.write(json.dumps(g, default=str) + "\n")
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=str)
print(len(summary), "results.json files")
