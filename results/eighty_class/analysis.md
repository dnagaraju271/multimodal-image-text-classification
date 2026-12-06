# Held-out analysis (official val2017)

## Caption robustness (macro-F1 / mAP)

| Condition | Image-only | Text-only | Multimodal |
|---|---:|---:|---:|
| original | 0.539 / 0.647 | 0.599 / 0.739 | 0.593 / 0.733 |
| class_words_removed | 0.539 / 0.647 | 0.424 / 0.466 | 0.506 / 0.608 |
| no_caption | 0.539 / 0.647 | 0.021 / 0.037 | 0.389 / 0.484 |

## Paired bootstrap (2000 resamples, 95% CI of the difference)

| Comparison | Metric | Difference | 95% CI | Resamples > 0 |
|---|---|---:|---|---:|
| multimodal_vs_text_only | macro_f1 | -0.0058 | [-0.0101, -0.0016] | 0.5% |
| multimodal_vs_text_only | micro_f1 | +0.0149 | [+0.0112, +0.0185] | 100.0% |
| multimodal_vs_text_only | mean_average_precision | -0.0061 | [-0.0126, +0.0004] | 3.8% |
| multimodal_vs_text_only | exact_match_accuracy | +0.0416 | [+0.0336, +0.0500] | 100.0% |
| multimodal_vs_image_only | macro_f1 | +0.0546 | [+0.0489, +0.0605] | 100.0% |
| multimodal_vs_image_only | micro_f1 | +0.0202 | [+0.0156, +0.0248] | 100.0% |
| multimodal_vs_image_only | mean_average_precision | +0.0859 | [+0.0771, +0.0934] | 100.0% |
| multimodal_vs_image_only | exact_match_accuracy | +0.0458 | [+0.0362, +0.0554] | 100.0% |
| text_only_vs_image_only | macro_f1 | +0.0604 | [+0.0541, +0.0667] | 100.0% |
| text_only_vs_image_only | micro_f1 | +0.0053 | [-0.0002, +0.0106] | 97.2% |
| text_only_vs_image_only | mean_average_precision | +0.0920 | [+0.0820, +0.0998] | 100.0% |
| text_only_vs_image_only | exact_match_accuracy | +0.0042 | [-0.0062, +0.0146] | 78.5% |
