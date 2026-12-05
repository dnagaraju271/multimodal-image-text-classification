"""Export the trained models for in-browser inference (no server needed).

The image-only and fusion models share an identical EfficientNetB0 encoder, so
the browser runs that encoder once per image with ONNX Runtime Web. Everything
after it (dense layers, batch normalisation, word embedding, bidirectional GRU)
is small and runs as plain JavaScript from the exported weights.

Outputs (in --out, default web_model/):
    encoder.onnx    pixels [N,224,224,3] in 0..255 -> pooled features [N,1280]
    heads.bin       float32 weights of every layer after the encoder
    heads.json      tensor names, shapes and byte offsets into heads.bin
    vocab.json      the text vocabulary (index 0 = padding, 1 = unknown)
    reference.json  inputs and expected outputs used to test the JavaScript

Usage:
    python -m scripts.export_browser [--models models] [--out web_model]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import CLASSES, IMAGE_SIZE, SEQUENCE_LENGTH


def collect_heads(models):
    image, text, fusion = models["image_only"], models["text_only"], models["multimodal"]
    tensors = {}

    def dense(prefix, layer):
        kernel, bias = layer.get_weights()
        tensors[f"{prefix}.kernel"], tensors[f"{prefix}.bias"] = kernel, bias

    def text_branch(prefix, model):
        tensors[f"{prefix}.embedding"] = model.get_layer("word_embedding").get_weights()[0]
        fk, frk, fb, bk, brk, bb = model.get_layer("bidirectional_gru").get_weights()
        for direction, (k, rk, b) in (("forward", (fk, frk, fb)), ("backward", (bk, brk, bb))):
            tensors[f"{prefix}.gru_{direction}.kernel"] = k
            tensors[f"{prefix}.gru_{direction}.recurrent"] = rk
            tensors[f"{prefix}.gru_{direction}.bias"] = b
        dense(f"{prefix}.text_projection", model.get_layer("text_projection"))

    dense("image.image_projection", image.get_layer("image_projection"))
    dense("image.class_logits", image.get_layer("class_logits"))
    text_branch("text", text)
    dense("text.class_logits", text.get_layer("class_logits"))
    text_branch("fusion", fusion)
    dense("fusion.image_projection", fusion.get_layer("image_projection"))
    names = [l.name for l in fusion.layers if l.name.startswith("fusion_dense_")]
    for name in names:
        dense(f"fusion.{name}", fusion.get_layer(name))
    bn = fusion.get_layer("fusion_batchnorm")
    gamma, beta, mean, var = bn.get_weights()
    tensors["fusion.batchnorm.scale"] = gamma / np.sqrt(var + bn.epsilon)
    tensors["fusion.batchnorm.shift"] = beta - mean * gamma / np.sqrt(var + bn.epsilon)
    dense("fusion.class_logits", fusion.get_layer("class_logits"))
    return tensors, names


def embed_captured_constants(path, encoder):
    """tf2onnx exposes the Normalization layer's mean and variance as graph inputs;
    turn them into initializers so the browser only feeds pixels."""
    import onnx
    from onnx import numpy_helper

    norm = encoder.get_layer("normalization")
    values = {"normalization/Sub/y": np.asarray(norm.mean, dtype="float32"),
              "normalization/Sqrt/x": np.asarray(norm.variance, dtype="float32")}
    model = onnx.load(str(path))
    for graph_input in list(model.graph.input):
        if graph_input.name == "pixels":
            continue
        match = [key for key in values if key in graph_input.name]
        if not match:
            raise SystemExit(f"Unexpected extra ONNX input: {graph_input.name}")
        value = values[match[0]].reshape([d.dim_value for d in graph_input.type.tensor_type.shape.dim])
        model.graph.initializer.append(numpy_helper.from_array(value, name=graph_input.name))
        model.graph.input.remove(graph_input)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def check_gru(model):
    cell = model.get_layer("bidirectional_gru").forward_layer.cell
    assert cell.reset_after, "export assumes reset_after=True GRU cells"
    assert cell.activation.__name__ == "tanh" and cell.recurrent_activation.__name__ == "sigmoid"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="models")
    parser.add_argument("--out", default="web_model")
    parser.add_argument("--reference-images", nargs="*", default=[], help="JPEGs to store as JS test cases")
    args = parser.parse_args()
    src, out = Path(args.models), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = {k: tf.keras.models.load_model(src / f"{k}.keras", compile=False)
              for k in ("image_only", "text_only", "multimodal")}
    check_gru(models["text_only"]), check_gru(models["multimodal"])

    encoder_a = models["image_only"].get_layer("image_encoder")
    encoder_b = models["multimodal"].get_layer("image_encoder")
    if not all(np.array_equal(a, b) for a, b in zip(encoder_a.get_weights(), encoder_b.get_weights())):
        raise SystemExit("The image-only and fusion encoders differ; this export expects them to be shared.")

    # 1. Encoder -> ONNX
    import tf2onnx
    spec = (tf.TensorSpec([None, *IMAGE_SIZE, 3], tf.float32, name="pixels"),)

    @tf.function(input_signature=spec)
    def encode(pixels):
        return {"features": encoder_a(pixels, training=False)}

    tf2onnx.convert.from_function(encode, input_signature=spec, opset=17, output_path=str(out / "encoder.onnx"))
    embed_captured_constants(out / "encoder.onnx", encoder_a)

    # 2. Heads -> one float32 blob + manifest
    tensors, fusion_layers = collect_heads(models)
    manifest, offset = {"classes": CLASSES, "sequence_length": SEQUENCE_LENGTH,
                        "fusion_layers": fusion_layers, "tensors": {}}, 0
    with open(out / "heads.bin", "wb") as handle:
        for name, value in tensors.items():
            data = np.ascontiguousarray(value, dtype="<f4")
            handle.write(data.tobytes())
            manifest["tensors"][name] = {"shape": list(data.shape), "offset": offset}
            offset += data.nbytes
    (out / "heads.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    vocabulary = json.loads((src / "text_vocabulary.json").read_text(encoding="utf-8"))
    (out / "vocab.json").write_text(json.dumps(["", "[UNK]"] + vocabulary), encoding="utf-8")

    # 3. Reference cases for testing the JavaScript port
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=None, output_mode="int", output_sequence_length=SEQUENCE_LENGTH,
        standardize="lower_and_strip_punctuation", vocabulary=vocabulary)
    captions = ["A man riding a motorcycle down a city street.",
                "A dog sits in the basket of a bicycle, leaning against bleachers!",
                "Two birds perched on a wire; a red double-decker bus passes below."]
    cases = []
    for index, path in enumerate(args.reference_images):
        raw = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        pixels = tf.cast(tf.image.resize(raw, IMAGE_SIZE, antialias=True), tf.float32)[None]
        tokens = vectorizer(tf.constant([captions[index % len(captions)]]))
        case = {"image": Path(path).name, "caption": captions[index % len(captions)],
                "decoded_shape": list(raw.shape), "tokens": tokens.numpy()[0].tolist(),
                "pixels_sample": pixels.numpy()[0, ::37, ::41, :].round(4).tolist(),
                "features": encoder_a(pixels, training=False).numpy()[0].tolist()}
        for kind, model in models.items():
            x = pixels if kind == "image_only" else tokens if kind == "text_only" else {"image": pixels, "text": tokens}
            case[kind] = tf.math.sigmoid(model(x, training=False)).numpy()[0].tolist()
        cases.append(case)
    (out / "reference.json").write_text(json.dumps(cases), encoding="utf-8")
    sizes = {p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in sorted(out.iterdir())}
    print("Exported:", sizes)


if __name__ == "__main__":
    main()
