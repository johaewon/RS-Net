# RS-Net

### Context-aware relation scoring for dynamic scene graph generation

**Hae-Won Jo and Yeong-Jun Cho** · *Pattern Recognition* 177 (2026), 113352

[Paper](https://doi.org/10.1016/j.patcog.2026.113352) · [Model](lib/transformer_filter_20.py) · [Training](scripts/train.py) · [Evaluation](scripts/evaluate.py)

RS-Net estimates whether an object pair forms a meaningful relation by combining spatial context within each frame with temporal context across the video. Its relation scores refine scene graph triplet ranking.

This repository shares selected research code from the original experiments to make the method and its integration easier to inspect. It is a compact code reference, not a complete reproduction package. Datasets, model weights, the detector stack, and the original experiment environment are not included.

![RS-Net architecture](static/images/main_fig.jpg)

## Method

1. A **spatial context encoder** summarizes the relations in each frame with a learnable frame token.
2. A **temporal context encoder** aggregates frame context into a video context representation.
3. A **relation scoring decoder** predicts two-class relation relevance scores. Video context also enriches the predicate representation in the integrated model.

The positive relation probability is combined with subject, object, and predicate confidence when ranking triplets:

```text
triplet score = subject score × object score × predicate score × relation score
```

The paper evaluates RS-Net with STTran, STKET, and DSGDetr on Action Genome. The selected code here shows the STTran integration.

## Code guide

| File | Purpose |
| --- | --- |
| [`lib/transformer_filter_20.py`](lib/transformer_filter_20.py) | Spatial and temporal context encoding for relation scoring |
| [`lib/sttran_20.py`](lib/sttran_20.py) | STTran integration, relation classifier, and predicate heads |
| [`lib/transformer.py`](lib/transformer.py) | Baseline spatial-temporal Transformer |
| [`lib/filter_by_class_iou.py`](lib/filter_by_class_iou.py) | Object pair matching and relation targets |
| [`scripts/train.py`](scripts/train.py) | Original-style training flow and losses |
| [`scripts/evaluate.py`](scripts/evaluate.py) | Original-style inference and evaluator setup |
| `lib/evaluation_*.py` | Triplet ranking, recall, and relation filtering evaluation |
| [`lib/config.py`](lib/config.py), [`lib/AdamW.py`](lib/AdamW.py) | Experiment arguments and optimizer |

The historical `_20` filenames are retained to identify the selected experiment variant. See [source notes](SOURCE_NOTES.md) for provenance and omitted dependencies. Training and evaluation scripts depend on the original STTran/Action Genome setup; they are provided for reading and adaptation rather than direct execution from this checkout.

## Results

### Qualitative examples

![Qualitative scene graph examples](static/images/quality.jpg)

### Quantitative results from the paper

![Quantitative results, table 1](static/images/Tab1_quantity.png)
![Quantitative results, table 2](static/images/Tab2_quantity.png)

## Acknowledgements

The selected integration builds on [STTran](https://github.com/yrcong/STTran). Upstream copyright notices are preserved in [third-party notices](THIRD_PARTY_NOTICES.md). STKET and DSGDetr experiment folders are not bundled here.

## Citation

```bibtex
@article{jo2026rsnet,
  title   = {RS-Net: Context-aware relation scoring for dynamic scene graph generation},
  author  = {Jo, Hae-Won and Cho, Yeong-Jun},
  journal = {Pattern Recognition},
  volume  = {177},
  pages   = {113352},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.113352}
}
```
