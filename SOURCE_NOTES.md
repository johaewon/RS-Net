# Source notes

This is a selected snapshot of the original RS-Net experiments. It illustrates the context encoders, relation scoring, STTran integration, and training/evaluation flow. It is not a claim that this subset reproduces every experiment or the final paper hyperparameters.

## Selected sources

| Public path | Original experiment path |
| --- | --- |
| `lib/sttran_20.py` | `STTran88_lib/lib/sttran_20.py` |
| `lib/transformer_filter_20.py` | `STTran88_lib/lib/transformer_filter_20.py` |
| `lib/transformer.py` | `STTran88_lib/lib/transformer.py` |
| `lib/filter_by_class_iou.py` | `STTran88_lib/lib/filter_by_class_iou.py` |
| `lib/config.py` | `STTran88_lib/lib/config.py` |
| `lib/AdamW.py` | `STTran88_lib/lib/AdamW.py` |
| `lib/evaluation_recall.py` | `STTran88_lib/lib/evaluation_recall.py` |
| `lib/evaluation_recall_add_mr.py` | `STTran88_lib/lib/evaluation_recall_add_mr.py` |
| `lib/evaluation_filter.py` | `STTran88_lib/lib/evaluation_filter.py` |
| `scripts/train.py` | `STTran88_script/script/train2.py` |
| `scripts/evaluate.py` | `STTran88_script/script/test.py` |

The `_20` model and context encoder are kept together as a matching experiment variant. Original class names and file-level attribution are retained.

## Release edits

- Removed experiment tracking login/setup and account-specific tracking calls.
- Replaced machine-specific paths with generic local paths. Dataset configuration uses `AG_DATA_PATH` or `data/action_genome`.
- Changed the default output directory to `outputs/`; recall log files are written inside the supplied output directory.
- Removed unused historical imports and stale experiment logging examples.
- Added short descriptions to the integration and entry scripts. The research computations are retained.

## External experiment setup

The scripts expect the original Action Genome loader (`dataloader.action_genome`), detector wrapper (`lib.object_detector`), word-vector helpers, bounding-box helpers, and compiled operations from the STTran/Faster R-CNN environment. These modules are intentionally omitted from this compact snapshot:

```text
lib.word_vectors
lib.fpn.box_utils
lib.fpn.box_intersections_cpu.bbox
lib.draw_rectangles.draw_rectangles
lib.ults.pytorch_misc
fasterRCNN.lib.model.roi_layers
```

The main Python dependencies represented in these sources include PyTorch, torchvision, NumPy, pandas, OpenCV, and tqdm. No tested installation specification or pretrained checkpoint is supplied, so a one-command training recipe is not provided.

Python syntax is checked for the selected files. Full training and benchmark evaluation require the external setup and have not been validated in this release.
