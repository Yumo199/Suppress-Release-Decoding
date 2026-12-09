"""Model presets and loading for the three diffusion language models in the paper."""
import torch
from transformers import AutoModel, AutoTokenizer

# mask_id: the [MASK] token id. shift: Dream predicts position i from position i - 1 (its official sampler shifts
# the logits by one), LLaDA predicts each position in place.
MODELS = {
    "llada-instruct": dict(path="GSAI-ML/LLaDA-8B-Instruct", mask_id=126336, shift=False),
    "llada-1.5": dict(path="GSAI-ML/LLaDA-1.5", mask_id=126336, shift=False),
    "dream-instruct": dict(path="Dream-org/Dream-v0-Instruct-7B", mask_id=151666, shift=True),
}

STOP_STRINGS = ("<|endoftext|>", "<|eot_id|>", "</s>", "<|im_end|>")


def load(name_or_path, mask_id=None, shift=None, device="cuda"):
    """Load a preset by name (MODELS) or a local checkpoint path (then pass mask_id and shift).
    Returns (model, tokenizer, spec) where spec holds path, mask_id, shift and eos."""
    spec = dict(MODELS.get(name_or_path, dict(path=name_or_path)))
    if mask_id is not None:
        spec["mask_id"] = mask_id
    if shift is not None:
        spec["shift"] = shift
    if "mask_id" not in spec or "shift" not in spec:
        raise ValueError(f"{name_or_path} is not a preset ({', '.join(MODELS)}): pass --mask_id and --shift")
    tok = AutoTokenizer.from_pretrained(spec["path"], trust_remote_code=True)
    model = AutoModel.from_pretrained(spec["path"], trust_remote_code=True, torch_dtype=torch.bfloat16)
    model = model.to(device).eval()
    spec["eos"] = tok.eos_token_id
    return model, tok, spec


def prompt_ids(tok, question, device="cuda"):
    """The chat template with the generation prompt, tokenized without extra special tokens (the template already
    carries them), as in the paper's runs."""
    text = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)


def response_text(tok, canvas):
    """The text before the first EOS: the whole canvas decoded with special tokens kept, cut at the first stop
    string. This is the text every checker and degeneration detector in the paper sees."""
    text = tok.decode([int(t) for t in canvas], skip_special_tokens=False)
    for stop in STOP_STRINGS:
        text = text.split(stop, 1)[0]
    return text.strip()
