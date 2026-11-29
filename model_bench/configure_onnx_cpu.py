"""Set the CPU thread count before the pinned Laya ONNX loader creates its session."""

from importlib.metadata import distribution


package = distribution("laya")
if package.version != "0.4.35":
    raise RuntimeError(f"Unexpected Laya version: {package.version}")

path = package.locate_file("laya/onnx_agent.py")
source = path.read_text(encoding="utf-8")
original = "        so = ort.SessionOptions()\n"
updated = (
    original
    + '        so.intra_op_num_threads = int(os.environ.get("LAYA_TORCH_THREADS", "2"))\n'
    + "        so.inter_op_num_threads = 1\n"
)
if source.count(original) != 1:
    raise RuntimeError("Laya ONNX session initialization did not match the pinned source")
path.write_text(source.replace(original, updated), encoding="utf-8")
