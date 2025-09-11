import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
import time
import gc
import pandas as pd
import os
import glob
import numpy as np

# --- 1. 테스트 설정 ---
# ★ 1. 테스트할 4비트 모델 목록으로 교체
MODEL_CONFIGS = {
    # "Qwen3-4B-AWQ-int4": {
    #     "model_id": "Qwen/Qwen3-4B-AWQ",
    #     "load_params": {"torch_dtype": torch.float16, "trust_remote_code": True}
    # },
    "llama3.2-1B-GPTQ-int8": {
        "model_id": "clowman/Llama-3.2-1B-Instruct-GPTQ-Int8",
        "load_params": {"torch_dtype": torch.float16}
    },
    "llama3.2-3B-GPTQ-int8": {
        "model_id": "clowman/Llama-3.2-3B-Instruct-GPTQ-Int8",
        "load_params": {"torch_dtype": torch.float16}
    },
    "llama3.1-8B-GPTQ-int8": {
        "model_id": "iqbalamo93/Meta-Llama-3.1-8B-Instruct-GPTQ-Q_8",
        "load_params": {"torch_dtype": torch.float16}
    }
}

PROMPT_DIR = "prompts"
NUM_ITERATIONS = 10
WARMUP_RUNS = 1
MAX_NEW_TOKENS = 512

# GPU 설정 (기존과 동일)
if not torch.cuda.is_available():
    print("❌ Error: CUDA is not available. This script requires a GPU. Exiting.")
    exit()
TARGET_GPU_ID = 0
device = f"cuda:{TARGET_GPU_ID}"
if torch.cuda.device_count() <= TARGET_GPU_ID:
    print(f"❌ Error: GPU {TARGET_GPU_ID} is not available. Check 'nvidia-smi'.")
    exit()
print(f"===== Targeting GPU: {torch.cuda.get_device_name(TARGET_GPU_ID)} ({device}) =====")


# 유틸리티 함수 (기존과 동일)
def get_peak_gpu_memory_gb():
    return torch.cuda.max_memory_allocated() / (1024**3)

class BenchmarkStreamer(TextStreamer):
    def __init__(self, tokenizer, generation_start_time, **kwargs):
        super().__init__(tokenizer, **kwargs)
        self.reset(generation_start_time)

    def on_finalized_text(self, text: str, stream_end: bool = False):
        # if self.start_time == 0:
        #     self.start_time = time.time()
        if self.first_token_time == 0 and text:
            self.first_token_time = time.time()
        if not stream_end:
            self.token_count += 1

    def reset(self, generation_start_time):
        self.start_time = generation_start_time
        self.first_token_time = 0
        self.token_count = 0


# --- 벤치마크 실행 ---
results = []

prompt_files = sorted(glob.glob(os.path.join(PROMPT_DIR, '*.txt')))
if not prompt_files:
    raise FileNotFoundError(f"'{PROMPT_DIR}' 디렉토리에서 프롬프트(.txt) 파일을 찾을 수 없습니다.")

# 메인 루프를 MODEL_CONFIGS 기반으로 변경
for model_name, config in MODEL_CONFIGS.items():
    model_id = config['model_id']
    load_params = config['load_params']

    print(f"\n{'='*60}\n  테스트 시작: {model_id} (설정: {model_name})\n{'='*60}")

    # 1. 모델 로드
    torch.cuda.empty_cache()
    gc.collect()
    # 설정된 파라미터로 모델 로드
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device, **load_params)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # chat_template 설정 (모델별 예외처리)
    if "llama3.1-8B" in model_name or "llama3.2" in model_name:
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "{{'<|begin_of_text|>' if loop.first else ''}}"
            "{{'<|start_header_id|>' + message.role + '<|end_header_id|>'}}"
            "{{'\n\n' + message.content + '<|eot_id|>'}}"
            "{% endfor %}"
            "{{'<|start_header_id|>assistant<|end_header_id|>' + '\n\n'}}"
        )

    vram_on_load = torch.cuda.memory_allocated() / (1024**3)
    print(f"[{model_name}] 모델 로드 시 VRAM: {vram_on_load:.2f} GB")

    for prompt_path in prompt_files:
        prompt_name = os.path.basename(prompt_path)
        with open(prompt_path, 'r', encoding='utf-8') as f:
            prompt_text = f.read()

        messages = [{"role": "user", "content": prompt_text}]
        # ★ Qwen 모델은 chat template 적용 방식이 다를 수 있으나, 대부분의 Instruct 모델은 이 방식이 호환됩니다.
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(formatted_prompt, return_tensors="pt").input_ids.to(device)

        print(f"\n--- 프롬프트: '{prompt_name}' (입력 토큰: {input_ids.shape[1]}) ---")

        # 2. 워밍업 (기존과 동일)
        print(f"워밍업 실행 중... ({WARMUP_RUNS}회)")
        for _ in range(WARMUP_RUNS):
            _ = model.generate(input_ids, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)

        # 3. 반복 테스트 (기존과 동일)
        iter_results = {'ttft': [], 'tps': [], 'peak_vram': [], 'generated_tokens': []}
        print(f"성능 측정 시작... (반복 {NUM_ITERATIONS}회)")

        for i in range(NUM_ITERATIONS):
            torch.cuda.reset_peak_memory_stats()
            
            # ★ 2. generate 호출 직전의 시간을 Streamer에 전달
            generation_start_time = time.time()
            streamer = BenchmarkStreamer(tokenizer, generation_start_time, skip_prompt=True)

            _ = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, streamer=streamer, pad_token_id=tokenizer.eos_token_id)
            generation_end_time = time.time()

            ttft = streamer.first_token_time - streamer.start_time if streamer.first_token_time > 0 else 0
            total_time = generation_end_time - generation_start_time
            generated_tokens = streamer.token_count
            tps = (generated_tokens - 1) / (total_time - ttft) if total_time > ttft and generated_tokens > 1 else 0

            iter_results['ttft'].append(ttft)
            iter_results['tps'].append(tps)
            iter_results['peak_vram'].append(get_peak_gpu_memory_gb())
            iter_results['generated_tokens'].append(generated_tokens)
            print(f"  (측정 {i+1}/{NUM_ITERATIONS}) TTFT: {ttft:.3f}s, TPS: {tps:.2f} tok/s, 생성 토큰: {generated_tokens}")
            
        # 4. 평균 및 표준편차 계산 (기존과 동일)
        avg_ttft = np.mean(iter_results['ttft'])
        std_ttft = np.std(iter_results['ttft'])
        avg_tps = np.mean(iter_results['tps'])
        std_tps = np.std(iter_results['tps'])
        avg_peak_vram = np.mean(iter_results['peak_vram'])
        avg_generated_tokens = np.mean(iter_results['generated_tokens'])
        std_generated_tokens = np.std(iter_results['generated_tokens'])
        
        # 결과 저장
        current_result = {
            "모델": model_id, "설정": model_name,
            "프롬프트": prompt_name, "입력 토큰": input_ids.shape[1],
            "생성 토큰 수_평균": f"{avg_generated_tokens:.0f}",
            "생성 토큰 수_표준편차": f"{std_generated_tokens:.2f}",
            "모델 로드 VRAM(GB)": f"{vram_on_load:.2f}",
            "추론 피크 VRAM(GB)_평균": f"{avg_peak_vram:.2f}",
            "TTFT(초)_평균": f"{avg_ttft:.3f}", "TTFT(초)_표준편차": f"{std_ttft:.4f}",
            "TPS(tok/s)_평균": f"{avg_tps:.2f}", "TPS(tok/s)_표준편차": f"{std_tps:.2f}",
        }
        results.append(current_result)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

# --- 5. 최종 결과 출력 및 저장 ---
print(f"\n\n{'='*60}\n  최종 벤치마크 결과 (평균값 기준)\n{'='*60}")
df = pd.DataFrame(results)
print(df.to_string())

# ★ 2. CSV 파일 이름도 현재 테스트에 맞게 변경
csv_path = "4bit_quantized_models_benchmark.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"\n결과가 '{csv_path}' 파일로 저장되었습니다.")