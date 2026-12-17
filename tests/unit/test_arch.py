import pytest

from keyboard_lm import arch, tokenizer_spec


def test_tiers_present():
    assert set(arch.TIERS) == {"low", "medium", "high"}


def test_vocab_size_matches_tokenizer_spec():
    # The model's embedding/lm_head vocab MUST equal the tokenizer's piece count,
    # or the exported GGUF mismatches the tokenizer. CLAUDE.md flags this as a
    # "keep in sync" risk; pin it so a drift in either constant fails CI.
    assert arch.VOCAB_SIZE == tokenizer_spec.VOCAB_SIZE


def test_tier_config_merges_preset_and_fixed_fields():
    cfg = arch.tier_config("low")
    assert cfg["hidden_size"] == 512
    assert cfg["num_hidden_layers"] == 10
    assert cfg["num_attention_heads"] == 8
    assert cfg["intermediate_size"] == 2048
    # fixed across tiers
    assert cfg["max_position_embeddings"] == 256
    assert cfg["rope_theta"] == 10000.0
    assert cfg["rms_norm_eps"] == 1e-5
    assert cfg["hidden_act"] == "silu"
    assert cfg["attention_bias"] is False


def test_tier_config_unknown_raises():
    with pytest.raises(ValueError, match="unknown tier"):
        arch.tier_config("ultra")


def test_estimate_params_matches_expected_scale():
    low = arch.estimate_params(arch.tier_config("low"))
    med = arch.estimate_params(arch.tier_config("medium"))
    high = arch.estimate_params(arch.tier_config("high"))
    assert low < med < high
    assert 50e6 < low < 65e6  # ~57M
    assert 75e6 < med < 100e6  # ~86M
    assert 120e6 < high < 150e6  # ~136M


def test_autotune_large_vram_uses_max_batch():
    assert arch.autotune(24 * 1024**3, arch.tier_config("low")) == (64, 4)


def test_autotune_fits_low_tier_on_an_8gb_card():
    # 8 GiB is the realistic OOM case. With bf16 autocast the low tier costs
    # ~90 MB/sample of activations (~half the fp32 cost), so once the per-sample
    # cost, overhead reserve, and utilization margin are honest an 8 GiB card
    # lands on batch 32 — which fits, rather than OOMing at the optimistic 64.
    bs, accum = arch.autotune(8 * 1024**3, arch.tier_config("low"))
    assert (bs, accum) == (32, 8)
    assert bs * accum >= arch.TARGET_EFFECTIVE_BATCH


def test_autotune_when_model_barely_fits_falls_back_to_batch_one():
    bs, accum = arch.autotune(512 * 1024**2, arch.tier_config("high"))
    assert bs == 1
    assert accum == 256


def test_device_choices_are_auto_cpu_cuda():
    assert arch.DEVICE_CHOICES == ("auto", "cpu", "cuda")


@pytest.mark.parametrize("cuda_available", [True, False])
def test_resolve_device_cpu_is_always_cpu(cuda_available):
    assert arch.resolve_device("cpu", cuda_available) == "cpu"


def test_resolve_device_auto_follows_availability():
    assert arch.resolve_device("auto", True) == "cuda"
    assert arch.resolve_device("auto", False) == "cpu"


def test_resolve_device_explicit_cuda_falls_back_to_cpu_when_unavailable():
    assert arch.resolve_device("cuda", True) == "cuda"
    assert arch.resolve_device("cuda", False) == "cpu"


@pytest.mark.parametrize("tier", ["low", "medium", "high"])
@pytest.mark.parametrize("gb", [4, 6, 8, 12, 16, 24, 48])
def test_autotune_invariants(tier, gb):
    bs, accum = arch.autotune(gb * 1024**3, arch.tier_config(tier))
    assert bs in (1, 2, 4, 8, 16, 32, 64)
    assert accum >= 1
    assert bs * accum >= arch.TARGET_EFFECTIVE_BATCH


def test_lr_factor_warms_up_then_decays_to_the_floor():
    total = 1000
    assert arch.default_warmup(total) == 50
    assert arch.default_warmup(10) == 1 and arch.default_warmup(10**7) == 2000
    assert arch.lr_factor(0, total) == pytest.approx(1 / 50)
    assert arch.lr_factor(49, total) == pytest.approx(1.0)
    mid = arch.lr_factor(525, total)  # half-way through the decay
    assert mid == pytest.approx(0.55)
    assert arch.lr_factor(999, total) == pytest.approx(0.1, abs=1e-4)
    assert arch.lr_factor(5000, total) == pytest.approx(0.1)  # past the end: stays at floor
    factors = [arch.lr_factor(s, total) for s in range(50, total)]
    assert all(a >= b for a, b in zip(factors, factors[1:], strict=False))  # never goes back up
    assert arch.lr_factor(0, total, warmup=0) == 1.0  # warmup clamps to >= 1


def test_lr_factor_constant_and_unknown():
    assert arch.lr_factor(123, 1000, schedule="constant") == 1.0
    with pytest.raises(ValueError, match="unknown lr schedule"):
        arch.lr_factor(1, 10, schedule="wild")
