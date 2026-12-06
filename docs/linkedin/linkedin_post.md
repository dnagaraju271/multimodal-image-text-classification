Can a computer recognise what is in a photo better if it also reads the caption? I built three deep learning models to find out, then tested them on photos from a dataset they had never seen.

The task: find seven object classes (bicycle, bird, bus, cat, dog, horse, motorcycle) in COCO photos, where one photo can contain several. I compared three models:
• Image: EfficientNetB0
• Text: a bidirectional GRU with Word2Vec embeddings
• Fusion: both combined, trained in two stages (each branch first, then the fusion head), which stopped the image branch from overfitting

Results on 750 held-out COCO images (macro-F1):
• Image 0.750
• Text 0.856
• Fusion 0.858

What I found most interesting:
• When captions stop naming the object, the text model drops to 0.524 and fusion keeps 0.728, because the image branch carries it.
• A misleading caption can still fool fusion, so the demo always shows the image prediction on its own.

Real-world test: on 1,958 photos from PASCAL VOC 2007, a different dataset, the image model scored 0.855 macro-F1 and 0.960 mAP.

One limitation the test exposed: on photos that contain none of the seven classes, the model still assigns a label 95% of the time. Every training image contained at least one class, so it never learned to say "none". Retraining with such photos is my next step.

You can try it yourself with your own photo. It runs entirely in your browser with ONNX Runtime Web: nothing to install, and your photo never leaves your device.

Try it: https://dnagaraju271.github.io/projects/multimodal-classification/live/
Code, report and results: https://github.com/dnagaraju271/multimodal-image-text-classification

#MachineLearning #DeepLearning #ComputerVision #NLP #TensorFlow #MultimodalAI
