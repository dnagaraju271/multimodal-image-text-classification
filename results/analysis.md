# Held-out analysis (official val2017)

## Caption robustness (macro-F1 / mAP)

| Condition | Image-only | Text-only | Multimodal |
|---|---:|---:|---:|
| original | 0.750 / 0.854 | 0.856 / 0.929 | 0.858 / 0.931 |
| class_words_removed | 0.750 / 0.854 | 0.524 / 0.619 | 0.728 / 0.844 |
| no_caption | 0.750 / 0.854 | 0.047 / 0.164 | 0.735 / 0.829 |

## Paired bootstrap (2000 resamples, 95% CI of the difference)

| Comparison | Metric | Difference | 95% CI | Resamples > 0 |
|---|---|---:|---|---:|
| multimodal_vs_text_only | macro_f1 | +0.0020 | [-0.0098, +0.0141] | 63.9% |
| multimodal_vs_text_only | micro_f1 | +0.0019 | [-0.0109, +0.0152] | 61.6% |
| multimodal_vs_text_only | mean_average_precision | +0.0019 | [-0.0042, +0.0082] | 73.8% |
| multimodal_vs_text_only | exact_match_accuracy | +0.0027 | [-0.0200, +0.0253] | 55.4% |
| multimodal_vs_image_only | macro_f1 | +0.1086 | [+0.0904, +0.1281] | 100.0% |
| multimodal_vs_image_only | micro_f1 | +0.1033 | [+0.0854, +0.1225] | 100.0% |
| multimodal_vs_image_only | mean_average_precision | +0.0770 | [+0.0612, +0.0929] | 100.0% |
| multimodal_vs_image_only | exact_match_accuracy | +0.1867 | [+0.1547, +0.2187] | 100.0% |
| text_only_vs_image_only | macro_f1 | +0.1066 | [+0.0851, +0.1289] | 100.0% |
| text_only_vs_image_only | micro_f1 | +0.1014 | [+0.0797, +0.1241] | 100.0% |
| text_only_vs_image_only | mean_average_precision | +0.0750 | [+0.0568, +0.0935] | 100.0% |
| text_only_vs_image_only | exact_match_accuracy | +0.1840 | [+0.1467, +0.2200] | 100.0% |
