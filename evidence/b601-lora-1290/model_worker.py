"""One bounded stdin/stdout inference session on a shared lab GPU."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

wire = sys.stdout
sys.stdout = sys.stderr

def reply(obj):
    print(json.dumps(obj), file=wire, flush=True)

for sample in range(13):
    gpu_rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    available = [tuple(map(int, row.split(","))) for row in gpu_rows.splitlines()]
    eligible = [(free, index) for index, free, util in available if free >= 24576 and util <= 10]
    if eligible:
        free, gpu = max(eligible)
        break
    if sample == 12:
        raise SystemExit("No GPU with 24 GiB free and low utilization in the last minute")
    time.sleep(5)
os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
cache = Path(os.environ["B601_CACHE_DIR"])
for name, subdir in {"HF_HOME":"hf", "HF_HUB_CACHE":"hf/hub", "HUGGINGFACE_HUB_CACHE":"hf/hub", "HF_MODULES_CACHE":"hf/modules", "XDG_CACHE_HOME":"xdg", "TORCH_HOME":"torch", "TRITON_CACHE_DIR":"triton", "TORCHINDUCTOR_CACHE_DIR":"inductor", "CUDA_CACHE_PATH":"cuda", "TMPDIR":"tmp", "HF_DATASETS_CACHE":"datasets", "TRANSFORMERS_CACHE":"hf/hub"}.items():
    path = cache / subdir
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)
print("Using local data0 caches; loading libraries", flush=True)
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
from PIL import Image

base = Path(os.environ["B601_BASE_MODEL"])
adapter = Path(sys.argv[1])
template = Path(os.environ["B601_CHAT_TEMPLATE"]).read_text()
proc = AutoProcessor.from_pretrained(base,local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation="sdpa",local_files_only=True)
print("Base loaded, loading LoRA",flush=True)
model = PeftModel.from_pretrained(model,adapter).eval()
print("LoRA loaded, verifying weights",flush=True)
end_turn=proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
assert proc.tokenizer.convert_ids_to_tokens(end_turn)=="<|im_end|>"
torch.manual_seed(42)
reply(dict(ready=True, gpu=gpu,initial_free_mib=free,base=str(base),adapter=str(adapter),sha256=hashlib.file_digest((adapter/"adapter_model.safetensors").open("rb"),"sha256").hexdigest(),template_sha256=hashlib.sha256(template.encode()).hexdigest()))
with torch.inference_mode():
    for line in sys.stdin:
        req=json.loads(line)
        imgs=[Image.open(io.BytesIO(base64.b64decode(x))).convert("RGB") for x in req["images"]]
        content=[{"type":"image"} for img in imgs]+[{"type":"text","text":req["text"]}]
        prompt=proc.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True,chat_template=template)
        batch=proc(text=[prompt],images=imgs,return_tensors="pt").to("cuda:0")
        out=model.generate(**batch,max_new_tokens=9,do_sample=False,eos_token_id=end_turn,pad_token_id=end_turn)
        answer=proc.batch_decode(out[:,batch.input_ids.shape[1]:],skip_special_tokens=True)[0].strip()
        reply(dict(answer=answer,generated_ids=out[0,batch.input_ids.shape[1]:].tolist(),end_turn_id=end_turn,input_tokens=batch.input_ids.shape[1],grid=batch.image_grid_thw.tolist()))
