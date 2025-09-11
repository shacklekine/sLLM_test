import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextStreamer
import time
import gc
import pandas as pd
import os
import glob
import numpy as np

# --- 1. 테스트 설정 ---
MODEL_ID = "Qwen/Qwen3-4B"
PROMPT_DIR = "prompts"
NUM_ITERATIONS = 10
WARMUP_RUNS = 1
MAX_NEW_TOKENS = 512

# GPU 설정
if not torch.cuda.is_available():
    print("❌ Error: CUDA is not available. This script requires a GPU. Exiting.")
    exit()

TARGET_GPU_ID = 0
device = f"cuda:{TARGET_GPU_ID}"

if torch.cuda.device_count() <= TARGET_GPU_ID:
    print(f"❌ Error: GPU {TARGET_GPU_ID} is not available. Check 'nvidia-smi'.")
    exit()

print(f"===== Targeting GPU: {torch.cuda.get_device_name(TARGET_GPU_ID)} ({device}) =====")

# 테스트할 정밀도 설정
PRECISION_CONFIGS = {
    "BF16": {"torch_dtype": torch.bfloat16},
    "INT8": {"torch_dtype": torch.bfloat16, "quantization_config": BitsAndBytesConfig(load_in_8bit=True)},
    "INT4": {
        "torch_dtype": torch.bfloat16,
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    }
}

# --- 유틸리티 함수 ---
def get_peak_gpu_memory_gb():
    return torch.cuda.max_memory_allocated() / (1024**3)

# ★ 1. TTFT 측정을 위해 수정된 Streamer 클래스
class BenchmarkStreamer(TextStreamer):
    def __init__(self, tokenizer, generation_start_time, **kwargs):
        super().__init__(tokenizer, **kwargs)
        self.reset(generation_start_time)

    def on_finalized_text(self, text: str, stream_end: bool = False):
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
device = "cuda"

prompt_files = sorted(glob.glob(os.path.join(PROMPT_DIR, '*.txt')))
if not prompt_files:
    raise FileNotFoundError(f"'{PROMPT_DIR}' 디렉토리에서 프롬프트(.txt) 파일을 찾을 수 없습니다.")

for precision, config in PRECISION_CONFIGS.items():
    print(f"\n{'='*60}\n  테스트 시작: {MODEL_ID} (정밀도: {precision})\n{'='*60}")

    # 모델 로드
    torch.cuda.empty_cache()
    gc.collect()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map=device, **config)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    vram_on_load = torch.cuda.memory_allocated() / (1024**3)
    print(f"[{precision}] 모델 로드 시 VRAM: {vram_on_load:.2f} GB")

    for prompt_path in prompt_files:
        prompt_name = os.path.basename(prompt_path)
        with open(prompt_path, 'r', encoding='utf-8') as f:
            prompt_text = f.read()

        messages = [{"role": "user", "content": prompt_text}]
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(formatted_prompt, return_tensors="pt").input_ids.to(device)

        print(f"\n--- 프롬프트: '{prompt_name}' (입력 토큰: {input_ids.shape[1]}) ---")

        # 워밍업 실행
        print(f"워밍업 실행 중... ({WARMUP_RUNS}회)")
        for _ in range(WARMUP_RUNS):
            _ = model.generate(input_ids, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)

        # 반복 테스트 및 평균값 측정
        iter_results = {'ttft': [], 'tps': [], 'peak_vram': [], 'generated_tokens': []}
        print(f"성능 측정 시작... (반복 {NUM_ITERATIONS}회)")

        for i in range(NUM_ITERATIONS):
            torch.cuda.reset_peak_memory_stats()
            
            # ★ 2. generate 호출 직전의 시간을 Streamer에 전달
            generation_start_time = time.time()
            streamer = BenchmarkStreamer(tokenizer, generation_start_time, skip_prompt=True)

            _ = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, streamer=streamer, pad_token_id=tokenizer.eos_token_id)
            generation_end_time = time.time()

            # 결과 계산
            ttft = streamer.first_token_time - streamer.start_time if streamer.first_token_time > 0 else 0
            total_time = generation_end_time - generation_start_time
            generated_tokens = streamer.token_count
            tps = (generated_tokens - 1) / (total_time - ttft) if total_time > ttft and generated_tokens > 1 else 0

            iter_results['ttft'].append(ttft)
            iter_results['tps'].append(tps)
            iter_results['peak_vram'].append(get_peak_gpu_memory_gb())
            iter_results['generated_tokens'].append(generated_tokens)
            print(f"  (측정 {i+1}/{NUM_ITERATIONS}) TTFT: {ttft:.3f}s, TPS: {tps:.2f} tok/s, 생성 토큰: {generated_tokens}")

        # 평균 및 표준편차 계산
        avg_ttft = np.mean(iter_results['ttft'])
        std_ttft = np.std(iter_results['ttft'])
        avg_tps = np.mean(iter_results['tps'])
        std_tps = np.std(iter_results['tps'])
        avg_peak_vram = np.mean(iter_results['peak_vram'])
        avg_generated_tokens = np.mean(iter_results['generated_tokens'])
        std_generated_tokens = np.std(iter_results['generated_tokens'])

        # 결과 저장
        current_result = {
            "모델": MODEL_ID, "정밀도": precision,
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

csv_path = "Qwen3-4B_avg.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"\n결과가 '{csv_path}' 파일로 저장되었습니다.")