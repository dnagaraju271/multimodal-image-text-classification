# Held-out analysis (official val2017)

## Caption robustness (macro-F1 / mAP)

| Condition | Image-only | Text-only | Multimodal |
|---|---:|---:|---:|
| original | 0.686 / 0.794 | 0.796 / 0.878 | 0.796 / 0.883 |
| class_words_removed | 0.686 / 0.794 | 0.357 / 0.480 | 0.701 / 0.783 |
| no_caption | 0.686 / 0.794 | 0.030 / 0.098 | 0.690 / 0.764 |

## Paired bootstrap (2000 resamples, 95% CI of the difference)

| Comparison | Metric | Difference | 95% CI | Resamples > 0 |
|---|---|---:|---|---:|
| multimodal_vs_text_only | macro_f1 | +0.0004 | [-0.0148, +0.0155] | 51.6% |
| multimodal_vs_text_only | micro_f1 | +0.0121 | [-0.0039, +0.0285] | 92.8% |
| multimodal_vs_text_only | mean_average_precision | +0.0045 | [-0.0053, +0.0141] | 80.8% |
| multimodal_vs_text_only | exact_match_accuracy | +0.0240 | [+0.0024, +0.0456] | 98.8% |
| multimodal_vs_image_only | macro_f1 | +0.1098 | [+0.0919, +0.1272] | 100.0% |
| multimodal_vs_image_only | micro_f1 | +0.1030 | [+0.0854, +0.1197] | 100.0% |
| multimodal_vs_image_only | mean_average_precision | +0.0886 | [+0.0720, +0.1047] | 100.0% |
| multimodal_vs_image_only | exact_match_accuracy | +0.1328 | [+0.1112, +0.1560] | 100.0% |
| text_only_vs_image_only | macro_f1 | +0.1094 | [+0.0880, +0.1309] | 100.0% |
| text_only_vs_image_only | micro_f1 | +0.0909 | [+0.0685, +0.1125] | 100.0% |
| text_only_vs_image_only | mean_average_precision | +0.0840 | [+0.0629, +0.1045] | 100.0% |
| text_only_vs_image_only | exact_match_accuracy | +0.1088 | [+0.0808, +0.1368] | 100.0% |
