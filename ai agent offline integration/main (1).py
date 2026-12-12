import argparse, json, os, re, time, sys
from pathlib import Path
from agent_tools import build_report, validate_prediction, unique_pairs, reject_constant

class SafetyAgent:
    def __init__(self, assets, tools, model=None, processor=None, precision='nf4'):
        self.assets = Path(assets)
        self.cfg = json.loads((self.assets/'run_config.json').read_text(encoding='utf-8'))
        self.prompt = (self.assets/'prompt.txt').read_text(encoding='utf-8')
        self.mapping = json.loads((Path(tools)/'hazard_reference_mapping.json').read_text(encoding='utf-8'))
        self.max_tokens = self.cfg['max_new_tokens']
        if (model is None) != (processor is None):
            raise ValueError('Provide both model and processor, or neither')
        self.model, self.processor = model, processor
        if model is None:
            self.load(precision)
        self.model.eval()
        self.model.generation_config.temperature = None
        self.model.config.use_cache = True

    def load(self, precision):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
        from peft import PeftModel
        if not torch.cuda.is_available(): raise RuntimeError('Enable GPU')
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        self.processor = AutoProcessor.from_pretrained(self.assets/'model', local_files_only=True, use_fast=False, min_pixels=self.cfg['min_pixels'], max_pixels=self.cfg['max_pixels'])
        kwargs = dict(torch_dtype=dtype, device_map={'':0}, attn_implementation='sdpa', local_files_only=True)
        if precision == 'nf4':
            import bitsandbytes as bnb
            bnb.functional.quantize_4bit(torch.randn(128,128,device='cuda',dtype=dtype), quant_type='nf4')
            kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.assets/'model', **kwargs)
        self.model = PeftModel.from_pretrained(base,self.assets/'adapter',is_trainable=False,local_files_only=True)

    def predict(self, image_path):
        import torch
        from PIL import Image, ImageOps
        with Image.open(image_path) as im:
            image = ImageOps.exif_transpose(im).convert('RGB')
        messages = [{'role':'user','content':[{'type':'image'},{'type':'text','text':self.prompt}]}]
        text = self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs = self.processor(text=[text],images=[image],return_tensors='pt',padding=False).to('cuda:0')
        with torch.inference_mode():
            ids = self.model.generate(**inputs,max_new_tokens=self.max_tokens,do_sample=False,use_cache=True)
        return self.processor.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0]

    def analyze(self, image_path, image_id):
        raw = self.predict(image_path)
        return build_report(raw,image_id,self.mapping)

def read_manifest(input_dir):
    ids=[]
    with (Path(input_dir)/'manifest.jsonl').open(encoding='utf-8') as f:
        for line in f:
            obj=json.loads(line,object_pairs_hook=unique_pairs,parse_constant=reject_constant)
            i=obj['image_id']
            if not isinstance(i,str) or not re.fullmatch('[0-9a-f]{32}',i) or i in ids: raise ValueError('Invalid/duplicate manifest ID')
            ids.append(i)
    if not ids: raise ValueError('Empty manifest')
    return ids

def run_manifest(agent,input_dir,output_dir):
    input_dir,output_dir=Path(input_dir),Path(output_dir)
    ids=read_manifest(input_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    if any(p.name!='submission.jsonl' for p in output_dir.iterdir()): raise ValueError('Output directory must contain only submission.jsonl')
    failures=[]; times=[]; start=time.perf_counter()
    with (output_dir/'submission.jsonl').open('w',encoding='utf-8',newline='\n') as f:
        for j,i in enumerate(ids,1):
            t=time.perf_counter()
            try:
                report=agent.analyze(input_dir/'images'/f'{i}.jpg',i)
                validate_prediction(report)
                f.write(json.dumps(report,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
            except Exception as exc:
                # Do not fabricate a safe scene for a failed inference.
                failures.append(i)
                print(f'Failed {i}: {exc}',file=sys.stderr,flush=True)
            times.append(time.perf_counter()-t)
            print(f'{j}/{len(ids)} | valid={j-len(failures)} | {times[-1]:.2f}s',flush=True)
    return {'n':len(ids),'valid':len(ids)-len(failures),'failed_ids':failures,'seconds_per_image':sum(times)/len(times),'elapsed':time.perf_counter()-start}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',required=True); p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    os.environ.pop('BNB_CUDA_VERSION',None)
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import random, torch
    seed=int(os.environ.get('KWATER_SEED','42')); random.seed(seed); torch.manual_seed(seed)
    agent=SafetyAgent(root,root,precision='fp16')
    result=run_manifest(agent,args.input_dir,args.output_dir)
    print(json.dumps(result),flush=True)
    if result['valid']==0: raise RuntimeError('No valid predictions')

if __name__=='__main__': main()
