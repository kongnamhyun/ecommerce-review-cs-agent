"""Local-only tensor, tokenizer and resume regression checks (no dataset text)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from .common import (SpanExtractor, load_tokenizer, make_span_mask,
    multilabel_categorical_crossentropy, token_span_for_annotation,
    tokenize_windows, maximum_bipartite_matches, extraction_metrics)
from .train import WindowDataset

class RuntimeTests(unittest.TestCase):
    def test_mask(self):
        mask = make_span_mask([(0,0),(0,2),(2,4),(0,0)], [1,1,1,0], 1)
        self.assertEqual(mask.nonzero().tolist(), [[1,1],[2,2]])

    def test_boundary_not_expanded(self):
        windows = [{"offset_mapping": [(0,0),(0,3),(3,5),(0,0)]}]
        self.assertEqual(token_span_for_annotation(windows,1,5), [])

    def test_augmenting_path(self):
        self.assertEqual(maximum_bipartite_matches([0,1], [0,1], lambda g,p: p==0 or g==0),2)

    def test_local_window_global_offsets(self):
        tokenizer = load_tokenizer()
        text = "디자인은 예쁘고 소매는 길어요. " * 20
        windows = tokenize_windows(tokenizer,text,32,8)
        self.assertGreater(len(windows),1)
        self.assertGreater(windows[-1]["offset_mapping"][1][0],0)
        for window in windows:
            for start,end in window["offset_mapping"]:
                self.assertTrue(0 <= start <= end <= len(text))

    def test_head_gradient_and_mask(self):
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(hidden_size=8)
                self.emb = nn.Embedding(20,8)
            def forward(self,input_ids,**kwargs):
                return SimpleNamespace(last_hidden_state=self.emb(input_ids))
        with patch("src.models.aspect_extraction.common.AutoModel.from_pretrained",return_value=Encoder()):
            model = SpanExtractor("unused",18,8,0)
        mask = make_span_mask([(0,0),(0,1),(1,2),(0,0)],[1,1,1,0],2)[None]
        logits = model(torch.tensor([[1,2,3,0]]),torch.tensor([[1,1,1,0]]),span_mask=mask)
        self.assertEqual(tuple(logits.shape),(1,18,4,4))
        self.assertTrue((logits.masked_select(~mask[:,None].expand_as(logits))<0).all())
        labels = torch.zeros_like(logits,dtype=torch.bool)
        labels[0,0,1,2]=True
        loss = multilabel_categorical_crossentropy(labels,logits,mask)
        loss.backward()
        self.assertTrue(torch.isfinite(model.projection.weight.grad).all())

    def test_unrepresentable_gold_retained(self):
        tokenizer=load_tokenizer()
        review={"review_id":"synthetic","split":"dev","review_text":"예쁜 디자인", "annotations":[
            {"annotation_id":"s:0","aspect":"디자인","start":0,"end":0}]}
        data=WindowDataset([review],tokenizer,{"window":{"max_length":32,"stride":8,"max_span_tokens":8}})
        self.assertEqual(data.records[0]["targets"],[])
        result=extraction_metrics({"synthetic":review["annotations"]},{})
        self.assertEqual(result["exact_micro"]["fn"],1)

if __name__ == "__main__":
    unittest.main()
