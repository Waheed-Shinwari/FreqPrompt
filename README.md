# FreqPrompt
**Parameter-Efficient Compression-Robust Deepfake Detection via Frequency-Conditioned
Prompt Tuning** — Waheed Ullah, Dr. Hashir Moheed Kiani, SEECS, NUST.

FreqPrompt freezes a CLIP ViT-B/32 backbone and trains only a tiny frequency branch
(HPF‑DCT → SE‑CNN → MLP hypernetwork, **225,456 params**) that generates dynamic
prompt offsets ΔP for the CLIP text encoder. Result: **63.92%** pristine accuracy on
FaceForensics++ C23, degrading only **6.66 points** under severe JPEG Q=10.

| Metric | Value |
|---|---|
| Trainable parameters | 225,456 |
| Pristine accuracy (TTA) | 63.92% |
| JPEG Q=10 accuracy | 57.26% (Δ −6.66) |
| FLOPs / Latency (T4) | 6.97 GMACs / ~20 ms |

## Data & weights
All large files live on **Hugging Face**, not in this repo (GitHub's 100 MB limit):
🔗 https://huggingface.co/datasets/waheed01/FreqPrompt-Dat
(`ff_augmented_train.zip`, `ff_test_h264_crf28.zip`, `celebdf_crops_test.zip`,
`ff_test_per_method.zip`, `freqprompt_best_20261110_2030.pth`)

## Requirements
```bash
pip install -r requirements.txt
```
(OpenAI CLIP is installed inside the notebook via `git+https://github.com/openai/CLIP.git`.)

## How to run — open `FreqPrompt.ipynb` in Google Colab
**Runtime → Change runtime type → T4 GPU** for everything except the DCT-diagram cell.

### Path 1 — Reproduce the paper's results (inference only, ~10 min)
Run cells **in order**, **skipping the training cell**:
1. **HF download** — pulls test sets + trained weights (≈2 GB, cached).
2. **Phase 1** — imports, seed=42, loads frozen CLIP.
3. **Phase 2** — builds the 6 test DataLoaders.
4. **Phase 3** — instantiates FreqPrompt.
5. **Load weights** — loads `/content/freqprompt_best.pth`.
6. **Efficiency profiling** — prints FLOPs / latency / size (Table II).
7. **Phase 5** — ROC + degradation + Wilcoxon (Table I, Fig. 2).
8. **Threshold analysis** — F1 / optimal threshold (Table III).
9. **Phase 7** — per-manipulation breakdown (Fig. 3).
10. **Pareto** — Fig. 4.
11. **DCT diagrams** — CPU-only; regenerates Fig. A/B (no GPU needed).

### Path 2 — Full reproduction from scratch (~4–6 h, needs GPU)
Run **all** cells including the **training cell** (Phase 4). This re-trains from the
downloaded `ff_augmented/train` set (146,636 samples) and overwrites the best checkpoint.
The HF-download cell already provides the augmented training data, so no Kaggle
credentials are required.

## Notes on the comparison table
XceptionNet (99.26→81.00) and F3Net (99.95→90.43) are quoted from their original
papers under **H.264 C0→C40**; FreqPrompt is measured under **JPEG Q=10**. The codecs
and quality levels differ, so the *Drop* column contextualizes parameter efficiency,
not a like-for-like robustness ranking.

## Citation
```bibtex
@misc{waheed2026freqprompt,
  title  = {FreqPrompt: Parameter-Efficient Compression-Robust Deepfake Detection
            via Frequency-Conditioned Prompt Tuning},
  author = {Shinwari, Waheed and Kiani, Hashir Moheed},
  year   = {2026},
  howpublished = {\url{https://github.com/waheed01/FreqPrompt}}
}
```
