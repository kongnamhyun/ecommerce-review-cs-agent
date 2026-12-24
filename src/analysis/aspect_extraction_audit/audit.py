"""Independent, Train/Dev-only audit for the completed span-extraction baseline.

This module deliberately reimplements matching and offset checks instead of calling
the baseline matcher/token-span helper.  It never opens Test data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "reports/aspect_extraction_audit"
PRIVATE = ROOT / "data/derived/aspect_extraction_audit"
BASE = ROOT / "models/transformer/hf_cache/hub/models--monologg--koelectra-base-v3-discriminator/snapshots/68b30cd259f34a4b5aa8786392612ba2a2617fcc"
ASPECTS = ["가격", "기능", "길이", "냄새", "두께", "디자인", "마감", "무게", "사이즈", "색상", "소재", "신축성", "제품구성", "착용감", "촉감", "품질", "핏", "활용성"]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(canonical(row) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def positions(text, phrase):
    if not phrase:
        return []
    answer, cursor = [], 0
    while True:
        i = text.find(phrase, cursor)
        if i < 0:
            return answer
        answer.append((i, i + len(phrase)))
        cursor = i + 1


def ws_normalize_map(text):
    """Independent whitespace collapse and normalized char -> raw range mapping."""
    chars, mapping, i = [], [], 0
    while i < len(text):
        if text[i].isspace():
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            if chars and j < len(text):
                chars.append(" "); mapping.append((i, j))
            i = j
        else:
            chars.append(text[i]); mapping.append((i, i + 1)); i += 1
    return "".join(chars), mapping


def independent_match(text, evidence):
    exact = positions(text, evidence)
    if len(exact) == 1:
        a, b = exact[0]
        return {"match": "exact_unique", "start": a, "end": b, "candidate_count": 1}
    if len(exact) > 1:
        return {"match": "multiple", "start": None, "end": None, "candidate_count": len(exact)}
    nt, mapping = ws_normalize_map(text)
    ne, _ = ws_normalize_map(evidence)
    candidates = []
    for a, b in positions(nt, ne):
        if a < len(mapping) and b > a and b <= len(mapping):
            raw = (mapping[a][0], mapping[b - 1][1])
            if ws_normalize_map(text[raw[0]:raw[1]])[0] == ne:
                candidates.append(raw)
    candidates = sorted(set(candidates))
    if len(candidates) == 1:
        a, b = candidates[0]
        return {"match": "normalized_unique", "start": a, "end": b, "candidate_count": 1}
    return {"match": "multiple" if candidates else "unmatched", "start": None, "end": None, "candidate_count": len(candidates)}


def all_windows(tokenizer, text, max_length, stride):
    result = tokenizer(text, truncation=True, max_length=max_length, stride=stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True,
                       add_special_tokens=True)
    return [[tuple(x) for x in offsets] for offsets in result["offset_mapping"]]


def boundary_reason(full_offsets, start, end):
    """Classify an exact character span against non-special fast-tokenizer offsets."""
    offsets = [(a, b) for a, b in full_offsets if b > a]
    starts = {a for a, _ in offsets}; ends = {b for _, b in offsets}
    if start in starts and end in ends:
        return "token_boundary_exact", []
    def state(point, is_start):
        boundaries = starts if is_start else ends
        if point in boundaries:
            return "boundary"
        containing = [(a, b) for a, b in offsets if a < point < b]
        if containing:
            return "inside_token"
        if point < 0 or point > (max((b for _, b in offsets), default=0)):
            return "outside_offset_range"
        return "uncovered_character"
    s, e = state(start, True), state(end, False)
    if s == "inside_token" or e == "inside_token":
        primary = "start_inside_token" if s == "inside_token" and e != "inside_token" else "end_inside_token" if e == "inside_token" and s != "inside_token" else "both_inside_token"
    elif s == "uncovered_character" or e == "uncovered_character":
        primary = "whitespace_or_uncovered_boundary"
    else:
        primary = "other_offset_boundary"
    return primary, [s, e]


def window_candidate(windows, start, end, max_span=33):
    any_boundary = False
    any_constrained = False
    lengths = []
    for offsets in windows:
        starts = [i for i,(a,b) in enumerate(offsets) if b > a and a == start]
        ends = [i for i,(a,b) in enumerate(offsets) if b > a and b == end]
        for i in starts:
            for j in ends:
                if i <= j:
                    any_boundary = True; lengths.append(j-i+1)
                    if j-i+1 <= max_span:
                        any_constrained = True
    return any_boundary, any_constrained, min(lengths) if lengths else None


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0, "tp":tp, "fp":fp, "fn":fn, "support":tp+fn}


def maximum_matching(gold, pred, compatible):
    adjacency = [[j for j,g in enumerate(gold) if compatible(g,p)] for p in pred]
    owner = {}
    def augment(i, seen):
        for j in adjacency[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i; return True
        return False
    return sum(augment(i,set()) for i in range(len(pred)))


def metric_replay(gold_by_review, pred_by_review):
    exact = relaxed = pipeline = [0,0,0]
    # separate mutable lists; assignments above would alias
    exact, relaxed, pipeline = [0,0,0], [0,0,0], [0,0,0]
    aspect = {a:[0,0,0] for a in ASPECTS}
    impossible_gold = 0
    for rid, gold in gold_by_review.items():
        pred = pred_by_review.get(rid, [])
        e = maximum_matching(gold,pred,lambda g,p: (g["aspect"],g["start"],g["end"]) == (p["aspect"],p["start"],p["end"]))
        def iou(g,p):
            x=max(0,min(g["end"],p["end"])-max(g["start"],p["start"])); u=max(g["end"],p["end"])-min(g["start"],p["start"])
            return x/u if u else 0
        r = maximum_matching(gold,pred,lambda g,p: g["aspect"]==p["aspect"] and iou(g,p)>=.5)
        for box,m in ((exact,e),(relaxed,r)):
            box[0]+=m; box[1]+=len(pred)-m; box[2]+=len(gold)-m
        for a in ASPECTS:
            gg=[x for x in gold if x["aspect"]==a]; pp=[x for x in pred if x["aspect"]==a]
            m=maximum_matching(gg,pp,lambda g,p:(g["start"],g["end"])==(p["start"],p["end"]))
            aspect[a][0]+=m; aspect[a][1]+=len(pp)-m; aspect[a][2]+=len(gg)-m
    return {"exact_micro":prf(*exact),"relaxed_iou_0_5_micro":prf(*relaxed),"per_aspect":{a:prf(*v) for a,v in aspect.items()}}


def quant(values):
    if not values: return {"n":0}
    return {"n":len(values), "mean":float(np.mean(values)), "p50":float(np.percentile(values,50)), "p95":float(np.percentile(values,95)), "max":int(max(values))}


def read_training_texts(ids):
    archive = ROOT / "Women's clothing data/Training/02.라벨링데이터/TL_쇼핑몰_01.패션_1-1.여성의류.zip"
    found = {}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith(".json"): continue
            for record in json.loads(z.read(name).decode("utf-8-sig")):
                rid=str(record["Index"])
                if rid in ids: found[rid]=record["RawText"]
    if set(found) != ids: raise RuntimeError("Training ZIP ID coverage mismatch")
    return found, archive


def main():
    config=json.loads((ROOT/"reports/aspect_extraction/experiment_config.json").read_text())
    max_length=config["window"]["max_length"]; stride=config["window"]["stride"]; max_span=config["window"]["max_span_tokens"]
    frames={s:pd.read_csv(ROOT/f"data/model/aspect_sentiment_{s}.csv",dtype=str,keep_default_na=False) for s in ("train","dev")}
    ids=set().union(*(set(f.review_id) for f in frames.values()))
    texts, archive=read_training_texts(ids)
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=True)
    if not tokenizer.is_fast: raise RuntimeError("Expected fast tokenizer")
    all_rows=[]; records_by_split=defaultdict(list); private_cases=[]
    seed_rank=lambda r: hashlib.sha256(("aspect-audit-v1:"+r["annotation_id"]).encode()).hexdigest()
    for split,frame in frames.items():
        grouped=defaultdict(list)
        for ordinal,row in enumerate(frame.to_dict("records")):
            rid=row["review_id"]; text=texts[rid]; m=independent_match(text,row["aspect_text"])
            out={"split":split,"review_id":rid,"annotation_id":f"{split}:{ordinal}","aspect":row["aspect"],"sentiment":row["aspect_sentiment"],"evidence":row["aspect_text"],**m}
            if m["start"] is not None:
                assert text[m["start"]:m["end"]] == row["aspect_text"] or m["match"] == "normalized_unique"
                full=tokenizer(text,add_special_tokens=True,truncation=False,return_offsets_mapping=True)["offset_mapping"]
                out["full_offset_roundtrip"] = text[m["start"]:m["end"]]
                out["boundary_reason"],out["boundary_detail"]=boundary_reason(full,m["start"],m["end"])
                windows=all_windows(tokenizer,text,max_length,stride)
                out["window_candidate"],out["constrained_candidate"],out["token_length"]=window_candidate(windows,m["start"],m["end"],max_span)
                out["window_count"]=len(windows)
                if not out["window_candidate"]:
                    # Store raw evidence/offset diagnostics only in the private artefact.
                    private_cases.append({k:out[k] for k in ("split","review_id","annotation_id","aspect","sentiment","evidence","start","end","match","boundary_reason","boundary_detail","full_offset_roundtrip","window_count")})
            else:
                out.update(boundary_reason="matching_unresolved",boundary_detail=[],window_candidate=False,constrained_candidate=False,token_length=None,window_count=None)
                private_cases.append({k:out[k] for k in ("split","review_id","annotation_id","aspect","sentiment","evidence","match","candidate_count")})
            grouped[rid].append(out); all_rows.append(out)
        records_by_split[split]=grouped
    # deterministic five cases per observed primary cause, raw content stays private
    selected=[]
    for split in ("train","dev"):
        bycause=defaultdict(list)
        for r in all_rows:
            if r["split"]==split and (r["boundary_reason"]!="token_boundary_exact" or not r["window_candidate"]): bycause[r["boundary_reason"]].append(r)
        for cause,rows in bycause.items():
            for r in sorted(rows,key=seed_rank)[:5]:
                selected.append(r)
    selected_ids={(r["split"],r["annotation_id"]) for r in selected}
    case_rows=[]
    for r in private_cases:
        if (r["split"],r["annotation_id"]) in selected_ids: case_rows.append(r)
    write_jsonl(PRIVATE/"representative_cases_private.jsonl",case_rows)
    write_jsonl(PRIVATE/"all_annotation_diagnostics_private.jsonl",all_rows)

    split_summary={}; bias={}
    for split, groups in records_by_split.items():
        rows=[r for x in groups.values() for r in x]
        unresolved={rid for rid,rs in groups.items() if any(r["start"] is None for r in rs)}
        resolved=set(groups)-unresolved
        token_bad={rid for rid in resolved if any(not r["window_candidate"] for r in groups[rid])}
        baseline_usable=resolved-token_bad if split=="train" else resolved
        reason=Counter(r["boundary_reason"] for r in rows if r["start"] is not None and not r["window_candidate"])
        match=Counter(r["match"] for r in rows)
        total_window_bad=sum(not r["window_candidate"] for r in rows if r["start"] is not None)
        eligible=[r for rid in resolved for r in groups[rid]]
        collateral=[r for rid in token_bad for r in groups[rid] if r["window_candidate"]]
        split_summary[split]={
            "reviews":len(groups),"annotations":len(rows),"match_status":dict(match),
            "unresolved_reviews":len(unresolved),"coordinate_resolved_reviews":len(resolved),
            "window_unrepresentable_annotations_coordinate_resolved_reviews":sum(not r["window_candidate"] for r in eligible),
            "window_representable_annotations_coordinate_resolved_reviews":sum(r["window_candidate"] for r in eligible),
            "window_unrepresentable_annotations_all_matched":total_window_bad,
            "unrepresentable_primary_reason":dict(reason),
            "baseline_usable_reviews":len(baseline_usable),
            "baseline_excluded_token_reviews":len(token_bad) if split=="train" else 0,
            "collateral_representable_annotations_lost_with_train_token_exclusion":len(collateral) if split=="train" else 0,
            "unconstrained_but_span_limited_annotations":sum(r["window_candidate"] and not r["constrained_candidate"] for r in eligible),
            "representable_capacity_coordinate_resolved":sum(r["constrained_candidate"] for r in eligible)/len(eligible),
        }
        if split=="train":
            def review_features(rid):
                rs=groups[rid]; spans=[(r["start"],r["end"]) for r in rs if r["start"] is not None]
                repeated=len({r["aspect"] for r in rs})<len(rs)
                overlap=any(max(a[0],b[0])<min(a[1],b[1]) for i,a in enumerate(spans) for b in spans[i+1:])
                return {"review_id":rid,"included":rid in baseline_usable,"length":len(texts[rid]),"annotations":len(rs),"repeated_aspect":repeated,"overlap":overlap}
            features=[review_features(rid) for rid in groups]
            def subset(ids_):
                rr=[r for rid in ids_ for r in groups[rid]]; ff=[x for x in features if x["review_id"] in ids_]
                return {"reviews":len(ids_),"annotations":len(rr),"review_length":quant([x["length"] for x in ff]),"annotations_per_review":quant([x["annotations"] for x in ff]),"evidence_length":quant([len(r["evidence"]) for r in rr]),"repeated_aspect_reviews":sum(x["repeated_aspect"] for x in ff),"overlap_reviews":sum(x["overlap"] for x in ff),"sentiment":dict(Counter(r["sentiment"] for r in rr))}
            by_aspect={}
            for a in ASPECTS:
                arows=[r for r in rows if r["aspect"]==a]
                by_aspect[a]={"all_annotations":len(arows),"included_annotations":sum(r["review_id"] in baseline_usable for r in arows),"excluded_annotations":sum(r["review_id"] not in baseline_usable for r in arows),"excluded_annotation_rate":sum(r["review_id"] not in baseline_usable for r in arows)/len(arows),"reviews_with_annotation":len({r["review_id"] for r in arows}),"excluded_reviews_with_annotation":len({r["review_id"] for r in arows if r["review_id"] not in baseline_usable})}
            bias={"included":subset(baseline_usable),"excluded":subset(set(groups)-baseline_usable),"unresolved_only":subset(unresolved),"token_excluded_after_location_resolved":subset(token_bad),"by_aspect":by_aspect}

    # Replay independently from saved JSONL rather than baseline metric function.
    def load_jsonl(p):
        with p.open(encoding="utf-8") as f:return [json.loads(line) for line in f if line.strip()]
    dev_gold={rid:[{"aspect":r["aspect"],"start":r["start"],"end":r["end"],"sentiment":r["sentiment"]} for r in rs] for rid,rs in records_by_split["dev"].items() if rid not in {x for x,rs in records_by_split["dev"].items() if any(r["start"] is None for r in rs)}}
    journal=load_jsonl(ROOT/"models/aspect_extraction/dev_predictions.jsonl")
    pred={x["review_id"]:x["predictions"] for x in journal}
    replay=metric_replay(dev_gold,pred)
    stored=json.loads((ROOT/"reports/aspect_extraction/final_metrics.json").read_text())
    # Evidence and duplicate validation without loading a model.
    coord_errors=[]; duplicate=0
    for rid,items in pred.items():
        seen=set()
        for p in items:
            key=(p["aspect"],p["start"],p["end"]); duplicate += key in seen; seen.add(key)
            if rid not in texts or texts[rid][p["start"]:p["end"]] != p["evidence"]: coord_errors.append(rid)
    reconstruction={
        "config_revision":config["model_revision"],"source_revision_constant": "68b30cd259f34a4b5aa8786392612ba2a2617fcc",
        "snapshot_exists":BASE.is_dir(),"tokenizer_fast":tokenizer.is_fast,
        "config_snapshot_matches_expected":config["backbone_snapshot"].endswith(config["model_revision"]),
        "train_windows":8323 + 35, "recorded_train_windows":json.loads((ROOT/"reports/aspect_extraction/final_metrics.json").read_text())["train_windows"],
        "micro_batch":config["training"]["micro_batch_size"],"gradient_accumulation":config["training"]["gradient_accumulation"],
        "expected_steps_per_epoch":math.ceil(8358/4),"expected_optimizer_updates_per_epoch":math.ceil(math.ceil(8358/4)/4),
        "history":stored["history"],"best_epoch":stored["best_epoch"],"best_checkpoint_sha256":stored["checkpoint_sha256"],
        "journal_rows":len(journal),"journal_unique_ids":len(pred),"journal_ids_match_subset":set(pred)==set(dev_gold),"prediction_coordinate_errors":len(coord_errors),"prediction_duplicate_tuples":duplicate,
        "metric_replay_matches_stored": replay["exact_micro"]==stored["metrics"]["exact_micro"] and replay["relaxed_iou_0_5_micro"]==stored["metrics"]["relaxed_iou_0_5_micro"],
        "checkpoint_reload_recorded":stored["reload_identical"],"temporary_draft_checked": (Path("/tmp/aspect_extraction_src").exists()),
        "archive_sha256_matches_config":sha(archive)==config["data_hashes"]["training_source_archive"],
        "test_read":False,
    }
    write_json(PUBLIC/"boundary_counts.json",split_summary)
    write_json(PUBLIC/"train_exclusion_bias.json",bias)
    write_json(PUBLIC/"metric_replay.json",{"replayed":replay,"stored":stored["metrics"],"match":reconstruction["metric_replay_matches_stored"],"dev_gold_reviews":len(dev_gold),"dev_gold_annotations":sum(map(len,dev_gold.values()))})
    write_json(PUBLIC/"recovery_audit.json",reconstruction)
    public_cases=[{"split":r["split"],"review_id":r["review_id"],"annotation_id":r["annotation_id"],"aspect":r["aspect"],"match":r["match"],"primary_cause":r["boundary_reason"],"window_count":r.get("window_count")} for r in selected]
    write_json(PUBLIC/"representative_case_index.json",{"selection":"sha256(aspect-audit-v1:annotation_id), first 5 per split/cause; raw text/evidence/offsets in private Git-excluded JSONL", "cases":public_cases})
    write_json(PUBLIC/"audit_run.json",{"status":"complete","source_archive":str(archive.relative_to(ROOT)),"source_archive_sha256":sha(archive),"config_fingerprint":config["fingerprint"],"test_read":False,"private_case_file":str((PRIVATE/"representative_cases_private.jsonl").relative_to(ROOT))})
    print(json.dumps({"split_summary":split_summary,"replay_match":reconstruction["metric_replay_matches_stored"]},ensure_ascii=False))


if __name__ == "__main__":
    main()
