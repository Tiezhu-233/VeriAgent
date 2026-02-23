import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "qwen25-1p5b-querygen-text-sft"

tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, device_map="auto", torch_dtype=torch.bfloat16
)

SYSTEM = "You output ONLY a valid JSON object with keys: keywords, question, source_hint. No extra text."

def infer(claim_text: str):
    messages = [
        {"role":"system","content": SYSTEM},
        {"role":"user","content": claim_text},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=256,
        repetition_penalty=1.1,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id,
        do_sample=False,
    )
    gen = out[0][inputs.input_ids.shape[1]:]
    s = tok.decode(gen, skip_special_tokens=True).strip()
    return json.loads(s)

print(infer("Claim: More than 80% of UK councils have failed to take in any refugees since 2015.\n\nProvide search queries and potential sources to verify this claim."))
print(infer("Claim: A video shows a “recently arrived migrant” who was “removed from a taxpayer funded hotel” showing off his new home whilst his asylum claim is being processed.\n\nProvide search queries and potential sources to verify this claim."))
print(infer("Claim: Who are the 170,000 'missing' migrants in the UK?\n\nProvide search queries and potential sources to verify this claim."))

