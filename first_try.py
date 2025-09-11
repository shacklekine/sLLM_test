import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextStreamer
import time
import gc
import pandas as pd
import os
import glob
import numpy as np

# --- 1. 테스트 설정 ---
MODEL_ID = "Qwen/Qwen3-0.6B"  # Base가 아닌 Instruct 모델 사용할 것! / 모델은 임의로 넣어야 함 [ 크기가 큰 순서부터 ] 
PROMPT_DIR = "prompts"  
NUM_ITERATIONS = 10  # 각 테스트별 반복 횟수
WARMUP_RUNS = 1      # 워밍업 횟수 [워밍업을 제외해야함]
# MAX_NEW_TOKENS = 256 # 속도 비교 조건을 동일시하기 위함 [ 답변 수 제한 ] -> 생성된 토큰 수에 영향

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

# --- 일단 최대치 잡는 것을 기준 : 추론 과정 [ 모델 안정성 평가 ] ---
def get_peak_gpu_memory_gb():
    return torch.cuda.max_memory_allocated() / (1024**3) # byte -> 기가 바이트 단위로 환산

# 속도 측정 스톱워치
class BenchmarkStreamer(TextStreamer):
    def __init__(self, tokenizer, **kwargs):
        super().__init__(tokenizer, **kwargs)
        self.reset()

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if self.start_time == 0:
            self.start_time = time.time()
        if self.first_token_time == 0 and text:
            self.first_token_time = time.time()
        self.token_count += 1

    def reset(self):
        self.start_time = 0
        self.first_token_time = 0
        self.token_count = 0

# --- 벤치마크 실행 ---
results = []
device = "cuda"

# 프롬프트 파일 목록 가져오기
prompt_files = sorted(glob.glob(os.path.join(PROMPT_DIR, '*.txt')))
if not prompt_files:
    raise FileNotFoundError(f"'{PROMPT_DIR}' 디렉토리에서 프롬프트(.txt) 파일을 찾을 수 없습니다.")

for precision, config in PRECISION_CONFIGS.items():
    print(f"\n{'='*60}\n  테스트 시작: {MODEL_ID} (정밀도: {precision})\n{'='*60}")

    # 1. 모델 로드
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

        # Instruct 모델에 맞게 프롬프트 형식 적용
        messages = [{"role": "user", "content": prompt_text}]
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_ids = tokenizer(formatted_prompt, return_tensors="pt").input_ids.to(device)
        
        print(f"\n--- 프롬프트: '{prompt_name}' (입력 토큰: {input_ids.shape[1]}) ---")

        # 2. 워밍업 실행 (측정 제외)
        print(f"워밍업 실행 중... ({WARMUP_RUNS}회)")
        for _ in range(WARMUP_RUNS):
            _ = model.generate(input_ids, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)

        # 3. 반복 테스트 및 평균값 측정
        iter_results = {'ttft': [], 'tps': [], 'peak_vram': []}
        print(f"성능 측정 시작... (반복 {NUM_ITERATIONS}회)")
        
        for i in range(NUM_ITERATIONS):
            torch.cuda.reset_peak_memory_stats()
            streamer = BenchmarkStreamer(tokenizer, skip_prompt=True)
            
            generation_start_time = time.time()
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
            print(f"  (측정 {i+1}/{NUM_ITERATIONS}) TTFT: {ttft:.3f}s, TPS: {tps:.2f} tok/s")

        # 4. 평균 및 표준편차 계산
        avg_ttft = np.mean(iter_results['ttft'])
        std_ttft = np.std(iter_results['ttft'])
        avg_tps = np.mean(iter_results['tps'])
        std_tps = np.std(iter_results['tps'])
        avg_peak_vram = np.mean(iter_results['peak_vram'])

        # 결과 저장
        current_result = {
            "모델": MODEL_ID, "정밀도": precision,
            "프롬프트": prompt_name, "입력 토큰": input_ids.shape[1],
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

csv_path = "benchmark_results_avg.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"\n결과가 '{csv_path}' 파일로 저장되었습니다.")