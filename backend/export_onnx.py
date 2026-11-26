"""Export RGB .keras models to ONNX format for fast onnxruntime inference."""

import argparse
import gc
import os
import tempfile
import time
from typing import Optional

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["JOBLIB_TEMP_FOLDER"] = "/tmp"

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx
import tf_keras
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from inference import (
    ENSEMBLE_MODELS,
    IMG_SIZE,
    MICROSCOPIC_ENSEMBLE_MODELS,
    MICROSCOPIC_MODEL_FILES,
    MICROSCOPIC_MODELS_DIR,
    MODELS_DIR,
    LayerScale,
    get_optimized_model_path,
)

ONNX_MODELS_DIR = os.path.join(MODELS_DIR, "onnx")
MICROSCOPIC_ONNX_DIR = os.path.join(MICROSCOPIC_MODELS_DIR, "onnx")


def _erfc_handler(ctx, node, name, args):
    """Map TF Erfc(x) -> 1.0 - Erf(x) matching input dtype (float16 or float32)."""
    from onnx import TensorProto
    in_dtype = ctx.get_dtype(node.input[0])
    np_dtype = np.float16 if in_dtype == TensorProto.FLOAT16 else np.float32
    erf_node = ctx.make_node("Erf", [node.input[0]], name=f"{name}_erf")
    one = ctx.make_const(f"{name}_one", np.array(1.0, dtype=np_dtype))
    ctx.remove_node(node.name)
    ctx.make_node("Sub", [one.output[0], erf_node.output[0]], outputs=node.output, name=name)


def _inline_partitioned_conv2d(graph_def) -> int:
    """Inlines single-op PartitionedCall/StatefulPartitionedCall wrappers around Conv2D."""
    fn_map = {fn.signature.name: fn for fn in graph_def.library.function}
    inlined = 0
    for i, node in enumerate(graph_def.node):
        if node.op not in ("PartitionedCall", "StatefulPartitionedCall"):
            continue
        fn = fn_map.get(node.attr["f"].func.name)
        if not fn:
            continue
        conv_nodes = [n for n in fn.node_def if n.op == "Conv2D"]
        if len(conv_nodes) == 1:
            src = conv_nodes[0]
            arg_map = {arg.name: node.input[idx] for idx, arg in enumerate(fn.signature.input_arg)}
            inner_map = {n.name: n for n in fn.node_def}

            def _resolve(inp_name: str) -> str:
                base = inp_name.split(":")[0]
                while base in inner_map and len(inner_map[base].input) == 1:
                    base = inner_map[base].input[0].split(":")[0]
                return arg_map.get(base, inp_name)

            new_node = tf.compat.v1.NodeDef()
            new_node.op = "Conv2D"
            new_node.name = node.name
            new_node.input.extend([_resolve(inp) for inp in src.input])
            for k, v in src.attr.items():
                new_node.attr[k].CopyFrom(v)
            graph_def.node[i].CopyFrom(new_node)
            inlined += 1
    return inlined


def _validate_onnx(out_path: str):
    """Runs a dummy forward pass with ONNX Runtime to ensure the exported graph is valid."""
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    del sess
    gc.collect()
    return out.shape


def export_model(
    model_name: str,
    force: bool = False,
    keras_path: Optional[str] = None,
    onnx_dir: Optional[str] = None,
) -> str:
    """Exports a single RGB .keras model to ONNX and validates its output shape."""
    target_onnx_dir = onnx_dir or ONNX_MODELS_DIR
    os.makedirs(target_onnx_dir, exist_ok=True)
    out_path = os.path.join(target_onnx_dir, f"{model_name}.onnx")
    if os.path.exists(out_path) and not force:
        print(f"[skip] {model_name}.onnx already exists")
        return out_path

    src_keras = keras_path or os.path.join(MODELS_DIR, f"{model_name}.keras")
    if not os.path.exists(src_keras):
        raise FileNotFoundError(f"Missing Keras model: {src_keras}")

    target_path = get_optimized_model_path(src_keras, is_microscopic=False)
    t0 = time.perf_counter()
    print(f"[export] Loading {model_name} from {os.path.basename(target_path)}...")
    model = tf_keras.models.load_model(
        target_path,
        custom_objects={"LayerScale": LayerScale},
        compile=False,
    )

    @tf.function(input_signature=[tf.TensorSpec((1, IMG_SIZE, IMG_SIZE, 3), tf.float32, name="input")])
    def serve(x):
        return {"output": model(x, training=False)}

    try:
        # Path 1: Frozen graph + PartitionedCall Conv2D inlining (handles ConvNeXtBase & standard models)
        frozen = convert_variables_to_constants_v2(serve.get_concrete_function())
        gd = frozen.graph.as_graph_def()
        in_names = [t.name for t in frozen.inputs]
        out_names = [t.name for t in frozen.outputs]
        _inline_partitioned_conv2d(gd)

        tf2onnx.convert.from_graph_def(
            gd,
            input_names=in_names,
            output_names=out_names,
            opset=17,
            output_path=out_path,
            custom_op_handlers={"Erfc": (_erfc_handler, [])},
        )
        shape = _validate_onnx(out_path)
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        # Path 2: SavedModel -> tf_loader fallback (handles EVA02 RoPE Split shapes)
        with tempfile.TemporaryDirectory() as tmpdir:
            tf.saved_model.save(model, tmpdir, signatures={"serving_default": serve})
            graph_def, inputs, outputs = tf2onnx.tf_loader.from_saved_model(
                tmpdir, None, None, "serve", ["serving_default"]
            )
            _inline_partitioned_conv2d(graph_def)
            tf2onnx.convert.from_graph_def(
                graph_def,
                input_names=inputs,
                output_names=outputs,
                opset=17,
                output_path=out_path,
                custom_op_handlers={"Erfc": (_erfc_handler, [])},
            )
        try:
            shape = _validate_onnx(out_path)
        except Exception:
            if os.path.exists(out_path):
                os.remove(out_path)
            raise
    finally:
        del model
        tf_keras.backend.clear_session()
        tf.keras.backend.clear_session()
        gc.collect()

    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[done]   {model_name}.onnx ({size_mb:.1f} MB, shape={shape}) in {elapsed:.1f}s")
    return out_path


def export_microscopic_model(model_name: str, force: bool = False) -> str:
    """Exports a single microscopic .keras model (Keras 2 or Keras 3) to ONNX."""
    os.makedirs(MICROSCOPIC_ONNX_DIR, exist_ok=True)
    out_path = os.path.join(MICROSCOPIC_ONNX_DIR, f"{model_name}.onnx")
    if os.path.exists(out_path) and not force:
        print(f"[skip] microscopic/{model_name}.onnx already exists")
        return out_path

    filename = MICROSCOPIC_MODEL_FILES.get(model_name, f"{model_name}.keras")
    src_keras = os.path.join(MICROSCOPIC_MODELS_DIR, filename)
    if not os.path.exists(src_keras):
        raise FileNotFoundError(f"Missing microscopic Keras model: {src_keras}")

    t0 = time.perf_counter()
    print(f"[export] Loading microscopic/{model_name} from {filename}...")
    is_legacy = model_name == "swintiny"
    if is_legacy:
        model = tf_keras.models.load_model(src_keras, compile=False)
    else:
        import keras
        model = keras.models.load_model(src_keras, compile=False)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            if is_legacy:
                @tf.function(input_signature=[tf.TensorSpec((1, IMG_SIZE, IMG_SIZE, 3), tf.float32, name="input")])
                def serve(x):
                    return {"output": model(x, training=False)}
                tf.saved_model.save(model, tmpdir, signatures={"serving_default": serve})
            else:
                model.export(tmpdir)

            graph_def, inputs, outputs = tf2onnx.tf_loader.from_saved_model(
                tmpdir, None, None, "serve", ["serving_default"]
            )
            _inline_partitioned_conv2d(graph_def)
            tf2onnx.convert.from_graph_def(
                graph_def,
                input_names=inputs,
                output_names=outputs,
                opset=17,
                output_path=out_path,
                custom_op_handlers={"Erfc": (_erfc_handler, [])},
            )
        shape = _validate_onnx(out_path)
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
    finally:
        del model
        try:
            import keras
            keras.backend.clear_session()
        except Exception:
            pass
        tf_keras.backend.clear_session()
        tf.keras.backend.clear_session()
        gc.collect()

    elapsed = time.perf_counter() - t0
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[done]   microscopic/{model_name}.onnx ({size_mb:.1f} MB, shape={shape}) in {elapsed:.1f}s")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Export RGB and Microscopic .keras models to ONNX.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing .onnx files")
    parser.add_argument("--modality", choices=["rgb", "microscopic", "all"], default="rgb")
    parser.add_argument("--models", nargs="*", default=None, help="Specific models to export")
    args = parser.parse_args()

    if args.modality in ("rgb", "all"):
        rgb_targets = args.models if args.models is not None else ENSEMBLE_MODELS
        for m in rgb_targets:
            try:
                export_model(m, force=args.force)
            except Exception as exc:
                print(f"[error]  rgb/{m} failed ONNX export/validation (will fall back to .keras): {exc}")

    if args.modality in ("microscopic", "all"):
        mic_targets = args.models if args.models is not None else MICROSCOPIC_ENSEMBLE_MODELS
        for m in mic_targets:
            try:
                export_microscopic_model(m, force=args.force)
            except Exception as exc:
                print(f"[error]  microscopic/{m} failed ONNX export/validation (will fall back to .keras): {exc}")


if __name__ == "__main__":
    main()
