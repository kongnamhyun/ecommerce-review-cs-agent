"""Independent replay of stored extraction/pipeline predictions; no model execution."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
PUBLIC=ROOT/"reports/aspect_extraction_audit"
PRIVATE=ROOT/"data/derived/aspect_extraction_audit"

def load(path):
    with Path(path).open(encoding="utf-8") as f:return [json.loads(x) for x in f if x.strip()]

def prf(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
    return {"precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0.,"tp":tp,"fp":fp,"fn":fn,"support":tp+fn}

def maximum(gold,pred,compatible):
    graph=[[j for j,g in enumerate(gold) if compatible(g,p)] for p in pred]; used={}
    def visit(i,seen):
        for j in graph[i]:
            if j in seen:continue
            seen.add(j)
            if j not in used or visit(used[j],seen):used[j]=i;return True
        return False
    return sum(visit(i,set()) for i in range(len(pred)))

def main():
    diagnostic=load(PRIVATE/"all_annotation_diagnostics_private.jsonl")
    unresolved={x["review_id"] for x in diagnostic if x["split"]=="dev" and x["start"] is None}
    gold=defaultdict(list); impossible=set()
    for x in diagnostic:
        if x["split"]=="dev" and x["review_id"] not in unresolved and x["start"] is not None:
            gold[x["review_id"]].append({k:x[k] for k in ("aspect","start","end","sentiment")})
            if not x["constrained_candidate"]: impossible.add((x["review_id"],x["aspect"],x["start"],x["end"]))
    base={x["review_id"]:x["predictions"] for x in load(ROOT/"models/aspect_extraction/dev_predictions.jsonl")}
    exact=[0,0,0]; impossible_exact=0
    for rid,g in gold.items():
        p=base[rid]
        match=maximum(g,p,lambda a,b:(a["aspect"],a["start"],a["end"])==(b["aspect"],b["start"],b["end"]))
        exact[0]+=match;exact[1]+=len(p)-match;exact[2]+=len(g)-match
        impossible_exact+=sum((rid,x["aspect"],x["start"],x["end"]) in impossible for x in g if any((x["aspect"],x["start"],x["end"])==(y["aspect"],y["start"],y["end"]) for y in p))
    result={"extraction_exact":prf(*exact),"dev_gold_annotations":sum(map(len,gold.values())),"token_or_span_unrepresentable_gold":len(impossible),"exact_matches_to_unrepresentable_gold":impossible_exact,"unrepresentable_gold_are_included_as_fn_when_not_predicted":len(impossible)-impossible_exact}
    stored=json.loads((ROOT/"reports/aspect_extraction/pipeline_metrics.json").read_text())
    for condition in ("unweighted","mild"):
        rows=load(ROOT/f"models/aspect_extraction/pipeline_predictions_{condition}.jsonl")
        pred={x["review_id"]:x["predictions"] for x in rows}
        counts=[0,0,0]; dup=0
        for rid,g in gold.items():
            p=pred[rid]; keys=[(x["aspect"],x["start"],x["end"]) for x in p];dup+=len(keys)-len(set(keys))
            m=maximum(g,p,lambda a,b:(a["aspect"],a["start"],a["end"],a["sentiment"])==(b["aspect"],b["start"],b["end"],b["sentiment"]))
            counts[0]+=m;counts[1]+=len(p)-m;counts[2]+=len(g)-m
        replay=prf(*counts); expected=stored["conditions"][condition]["metrics"]["exact_micro"]
        result[condition]={"rows":len(rows),"unique_ids":len(pred),"duplicate_predicted_tuples":dup,"replayed":replay,"matches_stored":replay==expected,"stored":expected,"extraction_fp_and_fn_included":True}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    temp=PUBLIC/"pipeline_replay.json.tmp"; temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");temp.replace(PUBLIC/"pipeline_replay.json")
    print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":main()
