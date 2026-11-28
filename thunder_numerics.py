# THUNDER numerics for thunder_eval.py: PGD precision / attack batch resolution and the opt-in
# THUNDER_OFFICIAL=1 mode (the upstream MICS-Lab/thunder 3d1cc95 numerics behind the website leaderboard).
#
# PGD (adversarial_attack). Upstream runs the attack with no autocast and attack_batch_size 8
# (config/task/adversarial_attack.yaml). PGD takes sign(grad) of a batch-mean cross-entropy, so every
# sample's input gradient carries a 1/B factor. Under fp16 autocast with large batches that gradient
# underflows to exactly 0 in the backward pass (~96% of entries at B=128), sign(0) = 0, and the attack
# barely moves the image: H-optimus-0 crc F1 drop 4.4 vs the leaderboard's 28.9. The attack therefore
# defaults to fp32 / batch 8. THUNDER_ADV_PRECISION and THUNDER_ATTACK_BATCH (empty = unset) override it;
# each adversarial output records the settings it was produced with and a mismatching resume fails.
#
# THUNDER_OFFICIAL=1 additionally applies, for every stage:
#   encoder    fp32, no autocast (params and outputs asserted fp32)
#   seg cache  fp32 tokens instead of thunder.patch's int8 + fp16 scale. The patched cache writer is
#              rewritten at runtime (one block swapped) to store the fp32 tokens verbatim with scale exactly
#              1.0, so the patched loaders' `emb.astype(float32) * scale` return them bit-exactly. thunder.patch
#              and the pinned upstream tree stay byte-identical.
#   TF32       off everywhere: cuda.matmul.allow_tf32 = cudnn.allow_tf32 = False and float32 matmul
#              precision "highest"; torch.set_float32_matmul_precision is pinned so nothing can lower it,
#              and the flags are re-asserted after every THUNDER set_seed.
#   PGD        fp32 / batch 8 (a conflicting THUNDER_ADV_PRECISION / THUNDER_ATTACK_BATCH fails loudly)
#   state      separate work dir ($RUN_ROOT/thunder_official) so default-mode results are never mixed in.
import inspect
import sys

UPSTREAM_ADV_PRECISION = "fp32"
UPSTREAM_ATTACK_BATCH = 8
PRECISIONS = ("fp16", "bf16", "fp32")

_INT8_BLOCK = (
    "                embeds = embeds.float()\n"
    "                scales = embeds.abs().amax(dim=-1, keepdim=True).clamp_min_(1e-12).div_(127)\n"
    "                embeds = torch.clamp(torch.round(embeds / scales), -127, 127).to(torch.int8).cpu().numpy()\n"
    "                scales = scales.to(torch.float16).cpu().numpy()\n"
)
_FP32_BLOCK = (
    "                assert embeds.dtype == torch.float32, embeds.dtype  # THUNDER_OFFICIAL: fp32 tokens\n"
    "                embeds = embeds.cpu().numpy()\n"
    "                scales = np.ones((*embeds.shape[:-1], 1), dtype=np.float16)  # exactly 1.0\n"
)
EXPECTED_FLAGS = {
    "cuda.matmul.allow_tf32": False, "cudnn.allow_tf32": False,
    "float32_matmul_precision": "highest", "autocast_cuda": False,
}
_STATE = {"installed": False, "set_precision": None}


def resolve(environ):
    """Return the THUNDER numerics for this process from its environment."""
    official = environ.get("THUNDER_OFFICIAL", "0")
    assert official in ("0", "1"), f"THUNDER_OFFICIAL must be 0 or 1, got {official!r}"
    official = official == "1"
    adv_precision = environ.get("THUNDER_ADV_PRECISION") or UPSTREAM_ADV_PRECISION
    attack_batch = environ.get("THUNDER_ATTACK_BATCH") or str(UPSTREAM_ATTACK_BATCH)
    assert adv_precision in PRECISIONS, f"THUNDER_ADV_PRECISION={adv_precision!r}"
    assert attack_batch.isdigit() and int(attack_batch) > 0, f"THUNDER_ATTACK_BATCH={attack_batch!r}"
    if official:
        assert adv_precision == UPSTREAM_ADV_PRECISION, (
            f"THUNDER_OFFICIAL=1 conflicts with THUNDER_ADV_PRECISION={adv_precision!r}"
        )
        assert int(attack_batch) == UPSTREAM_ATTACK_BATCH, (
            f"THUNDER_OFFICIAL=1 conflicts with THUNDER_ATTACK_BATCH={attack_batch!r}"
        )
    return {
        "official": official,
        "encoder_precision": "fp32" if official else "fp16",
        "adversarial_precision": adv_precision,
        "attack_batch_size": int(attack_batch),
    }


def pgd_protocol(numerics):
    return {
        "adversarial_precision": numerics["adversarial_precision"],
        "attack_batch_size": numerics["attack_batch_size"],
        "official": numerics["official"],
        "upstream_pgd": (numerics["adversarial_precision"], numerics["attack_batch_size"])
        == (UPSTREAM_ADV_PRECISION, UPSTREAM_ATTACK_BATCH),
    }


def autocast_dtype(torch, precision):
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[precision]


def rewrite_seg_cache_source(source):
    """thunder.patch's int8 segmentation-cache writer -> fp32 verbatim with scale 1.0."""
    assert source.count(_INT8_BLOCK) == 1, "thunder.patch int8 segmentation-cache block not found verbatim"
    return source.replace(_INT8_BLOCK, _FP32_BLOCK)


def _tf32_off(torch):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _STATE["set_precision"]("highest")


def flags(torch):
    return {
        "cuda.matmul.allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn.allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "autocast_cuda": torch.is_autocast_enabled("cuda"),
    }


def check(torch, where):
    bad = {key: value for key, value in flags(torch).items() if value != EXPECTED_FLAGS[key]}
    if bad:
        raise RuntimeError(f"THUNDER_OFFICIAL numerics violated at {where}: {bad}")


def install_official(torch):
    """Apply THUNDER_OFFICIAL numerics. Call after importing torch and thunder, before any task."""
    if _STATE["installed"]:
        return
    original_set_precision = torch.set_float32_matmul_precision
    _STATE["set_precision"] = original_set_precision

    def pinned_set_precision(precision):
        if precision != "highest":
            print(
                f"[thunder-official] ignored set_float32_matmul_precision({precision!r}); pinned to 'highest'",
                flush=True,
            )
        original_set_precision("highest")

    torch.set_float32_matmul_precision = pinned_set_precision
    _tf32_off(torch)

    # THUNDER calls set_seed before every task; re-assert TF32 off afterwards.
    import thunder.utils.utils as thunder_utils

    original_set_seed = thunder_utils.set_seed

    def set_seed(seed):
        original_set_seed(seed)
        _tf32_off(torch)

    thunder_utils.set_seed = set_seed
    for name, module in list(sys.modules.items()):
        if name.startswith("thunder.") and getattr(module, "set_seed", None) is original_set_seed:
            module.set_seed = set_seed

    import thunder.tasks.pre_computing_patch_embeddings as writer

    source = rewrite_seg_cache_source(inspect.getsource(writer))
    exec(compile(source, writer.__file__, "exec"), writer.__dict__)
    for name, module in list(sys.modules.items()):
        if not name.startswith("thunder") or module is writer:
            continue
        for attr in ("pre_computing_patch_embeddings_split", "pre_computing_patch_embeddings"):
            value = getattr(module, attr, None)
            if inspect.isfunction(value) and value.__module__ == writer.__name__:
                setattr(module, attr, writer.__dict__[attr])
    _STATE["installed"] = True
    check(torch, "install")
    print("[thunder-official] fp32 encoder, fp32 segmentation cache, TF32 off, PGD fp32/8", flush=True)
