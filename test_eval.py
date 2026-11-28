import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from thunder import benchmark, download_datasets, download_models, generate_splits
from thunder.tasks.knn_classification import knn_predict

from run_manifest import build_manifest, read_model_settings, verify_manifest, write_or_verify_manifest
from thunder_numerics import pgd_protocol, resolve

assert callable(benchmark) and callable(download_datasets)
assert callable(download_models) and callable(generate_splits)

rng = np.random.default_rng(1337)
train = rng.normal(size=(97, 31)).astype(np.float32)
query = rng.normal(size=(23, 31)).astype(np.float32)
labels = rng.integers(0, 5, size=len(train), dtype=np.int64)
predictions = knn_predict(train, labels, query, [1, 5, 17])
train_normalized = train / np.linalg.norm(train, axis=1, keepdims=True)
query_normalized = query / np.linalg.norm(query, axis=1, keepdims=True)
neighbors = np.argsort(-(query_normalized @ train_normalized.T), axis=1)
for k in (1, 5, 17):
    expected = np.array([
        np.bincount(labels[row[:k]], minlength=5).argmax() for row in neighbors
    ])
    assert np.array_equal(predictions[k], expected)

features = torch.randn(4, 256, 384)
scales = features.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12).div_(127)
quantized = torch.clamp(torch.round(features / scales), -127, 127).to(torch.int8)
restored = quantized.float() * scales
cosine = torch.nn.functional.cosine_similarity(features.flatten(), restored.flatten(), dim=0)
assert cosine > 0.9999
assert (features - restored).abs().max() <= scales.max() / 2 + 1e-6

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    asset = root / "checkpoint.pt"
    asset.write_bytes(b"checkpoint-v1")
    model_path = root / "model.py"
    source = f'''\
MODEL_NAME = "synthetic-model"
EXTRACTION_BATCH = 64
MODEL_ASSETS = ["{asset}"]
'''
    model_path.write_text(source)
    first = build_manifest(model_path)
    model_path.write_text(source.replace("EXTRACTION_BATCH = 64", "EXTRACTION_BATCH = 128"))
    assert build_manifest(model_path) == first
    model_path.write_text(source)
    target = write_or_verify_manifest(model_path, root / "run")
    assert target.exists() and verify_manifest(model_path, root / "run") == target
    asset.write_bytes(b"checkpoint-v2")
    model_path.write_text(source)
    assert build_manifest(model_path) != first
    model_path.write_text(source + "ATTACK_BATCH = 16\n")
    try:
        read_model_settings(model_path)
    except AssertionError as error:
        assert "THUNDER_ATTACK_BATCH" in str(error)
    else:
        raise AssertionError("model.py ATTACK_BATCH must be rejected")

# THUNDER PGD: upstream fp32 / batch 8 by default; empty env is unset; official mode forces
# the upstream numerics and rejects conflicting overrides.
default = resolve({})
assert default == {
    "official": False, "encoder_precision": "fp16",
    "adversarial_precision": "fp32", "attack_batch_size": 8,
}
assert resolve({"THUNDER_ADV_PRECISION": "", "THUNDER_ATTACK_BATCH": ""}) == default
assert resolve({"THUNDER_OFFICIAL": "0"}) == default
assert pgd_protocol(default)["upstream_pgd"]
legacy = resolve({"THUNDER_ADV_PRECISION": "fp16", "THUNDER_ATTACK_BATCH": "128"})
assert (legacy["adversarial_precision"], legacy["attack_batch_size"]) == ("fp16", 128)
assert not pgd_protocol(legacy)["upstream_pgd"]
assert resolve({"THUNDER_OFFICIAL": "1"}) == {
    "official": True, "encoder_precision": "fp32",
    "adversarial_precision": "fp32", "attack_batch_size": 8,
}
assert resolve({"THUNDER_OFFICIAL": "1", "THUNDER_ATTACK_BATCH": "8"})["official"]
for invalid in (
    {"THUNDER_OFFICIAL": "1", "THUNDER_ADV_PRECISION": "fp16"},
    {"THUNDER_OFFICIAL": "1", "THUNDER_ADV_PRECISION": "bf16"},
    {"THUNDER_OFFICIAL": "1", "THUNDER_ATTACK_BATCH": "64"},
    {"THUNDER_OFFICIAL": "yes"},
    {"THUNDER_ADV_PRECISION": "fp8"},
    {"THUNDER_ATTACK_BATCH": "0"},
):
    try:
        resolve(invalid)
    except AssertionError:
        continue
    raise AssertionError(f"accepted {invalid}")
thunder_source = (Path(__file__).parent / "thunder_eval.py").read_text()
assert 'torch.autocast("cuda", torch.float16)' not in thunder_source
assert "task.attack_batch_size\": ATTACK_BATCH" in thunder_source

# The segmentation cache writer from thunder.patch, run on CPU in a fresh process: default
# mode stores int8 tokens; THUNDER_OFFICIAL stores fp32 tokens that load back bit-exactly,
# with TF32 off and the matmul precision pinned even after THUNDER's set_seed.
SEGMENTATION_CACHE_CHECK = """
import sys, tempfile
import h5py, numpy as np, torch
import thunder_numerics
from thunder import benchmark
import thunder.utils.utils as thunder_utils
from thunder.utils.data import h5_to_np
official = sys.argv[1] == "1"
if official:
    thunder_numerics.install_official(torch)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    thunder_utils.set_seed(0)
    thunder_numerics.check(torch, "after set_seed")
import thunder.tasks.pre_computing_patch_embeddings as writer
tokens = torch.randn(10, 6, 5, generator=torch.Generator().manual_seed(0)) * torch.logspace(-4, 2, 5)
class Tokens(torch.utils.data.Dataset):
    def __len__(self):
        return len(tokens)
    def __getitem__(self, index):
        return {"image": tokens[index], "label": torch.zeros(6, dtype=torch.long), "index": index}
loader = torch.utils.data.DataLoader(Tokens(), batch_size=4)
with tempfile.TemporaryDirectory() as directory:
    writer.pre_computing_patch_embeddings_split(
        directory, loader, None, lambda images, model, task_type: images, "segmentation", device="cpu",
    )
    with h5py.File(f"{directory}/embeddings.h5") as handle:
        stored = handle["data"].dtype
        restored = h5_to_np(handle)
exact = restored.dtype == np.float32 and np.array_equal(restored, tokens.numpy())
assert (stored, exact) == ((np.float32, True) if official else (np.int8, False)), (stored, exact)
print(f"official={official} cache={stored} exact={exact}")
"""
for official in ("0", "1"):
    subprocess.run(
        [sys.executable, "-c", SEGMENTATION_CACHE_CHECK, official],
        check=True, cwd=Path(__file__).parent,
    )

for name in ("hest_eval.py", "pathorob_eval.py", "thunder_eval.py"):
    source = (Path(__file__).parent / name).read_text()
    assert "SLURM_JOB_ID" in source and "os.environ['USER']" in source
for name in ("run_gpu.sbatch", "run_cpu.sbatch"):
    source = (Path(__file__).parent / name).read_text()
    assert "noclobber" not in source and "scontrol requeue" not in source
    assert "RETAIN_EMBEDDINGS" in source
for name in ("submit_all.sh", "submit_suite.sh"):
    source = (Path(__file__).parent / name).read_text()
    assert "--embeddings=remove" in source and "--embeddings=retain" in source
for name in ("hest_eval.py", "pathorob_eval.py", "thunder_eval.py", "cptac_eval.py"):
    assert "RETAIN_EMBEDDINGS" in (Path(__file__).parent / name).read_text()

print(
    "PASS manifest, THUNDER API, KNN, int8 cache, THUNDER PGD/official numerics, "
    "scratch isolation, retention, and native arrays"
)
