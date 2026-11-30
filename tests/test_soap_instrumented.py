"""Unit tests for InstrumentedSOAP, baseline optimizers, and frozen Kronecker accumulator."""

from __future__ import annotations

import copy
import gc

import torch
import torch.nn.functional as F
from transformers import Olmo2Config, Olmo2ForCausalLM

from src.optim.baselines import build_optimizer
from src.optim.frozen_fisher import accumulate_frozen_kronecker_factors
from src.optim.soap_instrumented import InstrumentedSOAP


def make_tiny_olmo2(dtype: torch.dtype = torch.float32) -> Olmo2ForCausalLM:
    cfg = Olmo2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA test too
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = Olmo2ForCausalLM(cfg).to(dtype=dtype)
    return model


def lm_loss(model: Olmo2ForCausalLM, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"]).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))


def test_parameter_routing_and_axis_metadata() -> None:
    torch.manual_seed(0)
    model = make_tiny_olmo2()
    opt = InstrumentedSOAP(model, lr=1e-3, max_precond_dim=96)

    # Expect 2 layers * 7 projections = 14 tracked linear matrices
    assert len(opt.tracked_params) == 14
    soap_ids = {id(p) for g in opt.soap.param_groups for p in g["params"]}
    for name, p in model.named_parameters():
        if p.ndim < 2 or "embed_tokens" in name or "lm_head" in name or "norm" in name:
            assert id(p) not in soap_ids

    for _, meta in opt.tracked_params:
        if meta.proj_name in ("gate_proj", "up_proj"):
            assert meta.axis_out_dim == 128
            assert meta.axis_in_dim == 64
            assert meta.is_preconditioned_out is False  # 128 > 96
            assert meta.is_preconditioned_in is True
        elif meta.proj_name == "down_proj":
            assert meta.axis_out_dim == 64
            assert meta.axis_in_dim == 128
            assert meta.is_preconditioned_out is True
            assert meta.is_preconditioned_in is False


def test_soap_50_steps_fp32_orthogonality_and_no_tensor_leak() -> None:
    torch.manual_seed(1)
    model = make_tiny_olmo2(dtype=torch.float32)
    opt = InstrumentedSOAP(model, lr=5e-4, precondition_frequency=10, max_precond_dim=512)

    x = torch.randint(0, 256, (2, 16))
    batch = {"input_ids": x, "labels": x}

    tensor_counts: list[int] = []
    for step in range(50):
        opt.zero_grad()
        loss = lm_loss(model, batch)
        loss.backward()
        opt.step()
        if step in (15, 49):
            gc.collect()
            tensor_counts.append(sum(1 for obj in gc.get_objects() if torch.is_tensor(obj)))

    assert tensor_counts[1] <= tensor_counts[0] + 10

    spectra = opt.extract_spectra_and_bases(top_k=32, bottom_k=32, include_eigvecs=True)
    assert len(spectra) == 14
    for mod_name, entry in spectra.items():
        for axis in ("out", "in"):
            q = entry[f"top_evecs_{axis}"]
            ident = torch.eye(q.shape[1], dtype=torch.float32)
            ortho_err = torch.linalg.norm(q.T @ q - ident).item()
            assert ortho_err < 1e-4, f"{mod_name} {axis} orthogonality error {ortho_err}"
            assert entry[f"evals_{axis}"].dtype == torch.float32


def test_soap_bfloat16_training_step() -> None:
    torch.manual_seed(2)
    model = make_tiny_olmo2(dtype=torch.bfloat16)
    opt = InstrumentedSOAP(model, lr=5e-4, precondition_frequency=5, max_precond_dim=512)
    x = torch.randint(0, 256, (2, 16))
    for _ in range(6):
        opt.zero_grad()
        loss = lm_loss(model, {"input_ids": x, "labels": x})
        loss.backward()
        opt.step()
    curv = opt.extract_curvatures()
    assert next(iter(curv.values()))["L_out"].dtype == torch.float32


def test_frozen_fisher_matches_exact_gradient_outer_products_and_enforces_bt() -> None:
    torch.manual_seed(3)
    model = make_tiny_olmo2()
    x1 = torch.randint(0, 256, (2, 16))
    x2 = torch.randint(0, 256, (2, 16))
    batches = [{"input_ids": x1, "labels": x1}, {"input_ids": x2, "labels": x2}]

    curv, spectra = accumulate_frozen_kronecker_factors(
        model,
        batches,
        lm_loss,
        max_batches=2,
        expected_batch_shape=(2, 16),
        top_k=16,
        bottom_k=16,
    )
    assert len(curv) == 14
    assert len(spectra) == 14

    # Verify exact match against manual gradient outer products
    model.zero_grad(set_to_none=True)
    lm_loss(model, batches[0]).backward()
    g1 = model.model.layers[0].self_attn.q_proj.weight.grad.detach().float().clone()
    model.zero_grad(set_to_none=True)
    lm_loss(model, batches[1]).backward()
    g2 = model.model.layers[0].self_attn.q_proj.weight.grad.detach().float().clone()

    expected_L = 0.5 * (g1 @ g1.T + g2 @ g2.T)
    expected_R = 0.5 * (g1.T @ g1 + g2.T @ g2)
    got = curv["model.layers.0.self_attn.q_proj"]
    assert torch.allclose(got["L_out"], expected_L, atol=1e-6, rtol=1e-5)
    assert torch.allclose(got["R_in"], expected_R, atol=1e-6, rtol=1e-5)

    # Verify (B, T) parity check raises ValueError on mismatch
    bad_batch = [{"input_ids": torch.randint(0, 256, (4, 16)), "labels": torch.randint(0, 256, (4, 16))}]
    try:
        accumulate_frozen_kronecker_factors(
            model, bad_batch, lm_loss, expected_batch_shape=(2, 16)
        )
        raise AssertionError("Expected ValueError for mismatched (B, T)")
    except ValueError:
        pass


def test_baseline_optimizers_step() -> None:
    torch.manual_seed(4)
    x = torch.randint(0, 256, (2, 16))
    for opt_name in ("adamw", "muon", "shampoo"):
        model = make_tiny_olmo2()
        opt = build_optimizer(
            model,
            {"optimizer": opt_name, "lr": 1e-3, "weight_decay": 0.1, "precondition_frequency": 2},
        )
        for _ in range(3):
            opt.zero_grad()
            loss = lm_loss(model, {"input_ids": x, "labels": x})
            loss.backward()
            opt.step()
            assert torch.isfinite(loss)


def test_adamw_uses_canonical_betas_while_soap_keeps_soap_betas() -> None:
    model = make_tiny_olmo2()
    soap_opt = build_optimizer(model, {"optimizer": "soap", "betas": [0.95, 0.95], "adamw_betas": [0.9, 0.95]})
    assert soap_opt.soap.param_groups[0]["betas"] == (0.95, 0.95)
    assert soap_opt.adamw.param_groups[0]["betas"] == (0.95, 0.95)

    adamw_opt = build_optimizer(model, {"optimizer": "adamw", "betas": [0.95, 0.95]})
    assert adamw_opt.primary.param_groups[0]["betas"] == (0.9, 0.95)

    muon_opt = build_optimizer(model, {"optimizer": "muon", "betas": [0.95, 0.95], "adamw_betas": [0.9, 0.95]})
    assert muon_opt.adamw_aux.param_groups[0]["betas"] == (0.9, 0.95)


def test_soap_and_shampoo_bfloat16_state_dict_resume_preserves_fp32() -> None:
    torch.manual_seed(9)
    x = torch.randint(0, 256, (2, 16))
    for opt_name in ("soap", "shampoo"):
        m1 = make_tiny_olmo2(dtype=torch.bfloat16)
        opt1 = build_optimizer(
            m1,
            {"optimizer": opt_name, "lr": 5e-4, "weight_decay": 0.1, "precondition_frequency": 2},
        )
        for _ in range(3):
            opt1.zero_grad()
            loss = lm_loss(m1, {"input_ids": x, "labels": x})
            loss.backward()
            opt1.step()

        sd_model = {k: v.detach().clone() for k, v in m1.state_dict().items()}
        sd_opt = copy.deepcopy(opt1.state_dict())

        m2 = make_tiny_olmo2(dtype=torch.bfloat16)
        m2.load_state_dict(sd_model)
        opt2 = build_optimizer(
            m2,
            {"optimizer": opt_name, "lr": 5e-4, "weight_decay": 0.1, "precondition_frequency": 2},
        )
        opt2.load_state_dict(sd_opt)

        inner = opt2.soap if opt_name == "soap" else opt2.primary
        for st in inner.state.values():
            for sk, sv in st.items():
                if isinstance(sv, torch.Tensor) and sv.is_floating_point():
                    assert sv.dtype == torch.float32, f"{opt_name}.{sk} became {sv.dtype}"
                elif isinstance(sv, list):
                    for idx, item in enumerate(sv):
                        if isinstance(item, torch.Tensor):
                            assert item.dtype == torch.float32, f"{opt_name}.{sk}[{idx}] became {item.dtype}"

        # Must step cleanly in bfloat16 without dtype mismatch and stay bit-close to un-reloaded m1
        for _ in range(2):
            for m, o in ((m1, opt1), (m2, opt2)):
                o.zero_grad()
                loss = lm_loss(m, {"input_ids": x, "labels": x})
                loss.backward()
                o.step()
        for k in sd_model:
            assert torch.equal(m1.state_dict()[k], m2.state_dict()[k])
