"""Read-only data/protection checks; writes aggregate audit only, never Test reads."""
import json
from collections import Counter
from .common import (ROOT, PRIVATE, PUBLIC, DERIVED, ASPECTS, read_jsonl, sha256_file,
                     load_tokenizer, token_span_for_annotation, tokenize_windows, write_json)

def main():
    config=json.loads((PUBLIC / "experiment_config.json").read_text())
    before=json.loads((PRIVATE / "preservation_before.json").read_text())
    deltas={}
    for name,expected in before.items():
        if "test" in name.lower() and not name.startswith("src/") and name != "models/llm_absa/qwen25_7b_zero_shot/operator_attestation.json":
            raise RuntimeError("Refusing Test-content hash")
        path=ROOT / name
        stat=path.stat()
        actual=[stat.st_size,stat.st_mtime_ns,sha256_file(path)]
        if actual!=expected: deltas[name]={"before":expected,"after":actual}
    unrelated=[p for p in deltas if not p.startswith("src/models/aspect_extraction/")]
    assert not unrelated, unrelated
    tokenizer=load_tokenizer()
    summary={"original_manifest_sha256":sha256_file(PRIVATE / "preservation_before.json"),
             "original_manifest_entries":len(before), "authorized_task_source_deltas":deltas,
             "unrelated_protected_changes":unrelated,"splits":{},"test_files_read":False}
    ids={}
    for split in ("train","dev"):
        usable=read_jsonl(DERIVED / f"{split}.jsonl")
        excluded=read_jsonl(DERIVED / f"{split}_excluded.jsonl")
        rows=usable+excluded
        ids[split]={r["review_id"] for r in rows}
        assert len(ids[split])==len(rows)
        assert sha256_file(DERIVED / f"{split}.jsonl")==config["data_hashes"][f"derived_{split}"]
        reasons=Counter()
        exclusion=Counter(r["exclusion_reason"] for r in excluded)
        ann_ids=set()
        duplicate_gold=0
        for r in rows:
            full=[tokenizer(r["review_text"],truncation=False,return_offsets_mapping=True)]
            windows=tokenize_windows(tokenizer,r["review_text"],config["window"]["max_length"],config["window"]["stride"])
            seen=set()
            for a in r["annotations"]:
                assert a["annotation_id"] not in ann_ids
                ann_ids.add(a["annotation_id"])
                if a["start"] is None:
                    reasons["location_"+a["status"]]+=1
                    continue
                assert 0 <= a["start"] < a["end"] <= len(r["review_text"])
                assert r["review_text"][a["start"]:a["end"]]==a["evidence"]
                key=(a["aspect"],a["start"],a["end"])
                duplicate_gold+=key in seen
                seen.add(key)
                if not token_span_for_annotation(full,a["start"],a["end"]):
                    reasons["token_boundary_mismatch"]+=1
                elif not token_span_for_annotation(windows,a["start"],a["end"]):
                    reasons["window_unrepresentable"]+=1
                elif not token_span_for_annotation(windows,a["start"],a["end"],config["window"]["max_span_tokens"]):
                    reasons["span_length_limit"]+=1
                else: reasons["representable"]+=1
        summary["splits"][split]={"total_reviews":len(rows),"usable_reviews":len(usable),
            "excluded_reviews":len(excluded),"annotations":len(ann_ids),
            "annotation_reason_counts_all_reviews":dict(reasons),"review_exclusion_reasons":dict(exclusion),
            "duplicate_gold_tuple_occurrences_preserved":duplicate_gold}
    assert not ids["train"] & ids["dev"]
    summary["train_dev_id_overlap"]=0
    write_json(PUBLIC / "data_integrity.json",summary)
    print(json.dumps({"protected_unrelated_changes":unrelated,"splits":summary["splits"]},ensure_ascii=False))

if __name__=="__main__": main()
