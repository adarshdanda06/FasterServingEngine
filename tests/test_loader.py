import torch

from fasterserve import EngineConfig, LLMEngine, SamplingParams

from conftest import DEVICE, make_hf_model


def test_from_pretrained_safetensors_roundtrip(tmp_path):
    hf = make_hf_model(tie_word_embeddings=True)
    hf.save_pretrained(tmp_path)
    engine = LLMEngine.from_pretrained(
        str(tmp_path), dtype=torch.float32, device=DEVICE, config=EngineConfig(block_size=4, num_kv_blocks=64)
    )
    assert engine.model.lm_head.weight.data_ptr() == engine.model.embed_tokens.weight.data_ptr()
    prompt = [3, 1, 4, 1, 5]
    out = engine.generate([prompt], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))[0]
    ref = hf.generate(torch.tensor([prompt], device=DEVICE), max_new_tokens=8, min_new_tokens=8, do_sample=False)
    assert out.output_token_ids == ref[0, len(prompt):].tolist()


def test_fp8_from_pretrained(tmp_path):
    hf = make_hf_model()
    hf.save_pretrained(tmp_path)
    engine = LLMEngine.from_pretrained(
        str(tmp_path), dtype=torch.float32, device=DEVICE,
        config=EngineConfig(block_size=4, num_kv_blocks=64, quantization="fp8"),
    )
    assert engine.model.layers[0].mlp.gate_up_proj.is_fp8
    out = engine.generate([[1, 2, 3]], SamplingParams(temperature=0, max_tokens=5, ignore_eos=True))[0]
    assert len(out.output_token_ids) == 5
