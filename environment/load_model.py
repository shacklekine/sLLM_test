import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import gc

# --- 1. 설정 ---

# 사용할 GPU 번호 지정
TARGET_DEVICE = "cuda:0" 

# 로드할 sLLM 목록 (허깅페이스 모델 ID)
MODEL_LIST = {

    # Instruct
    # "Qwen/Qwen3-4B": "Qwen/Qwen3-4B",
    # "meta/llama3.2-1B": "meta-llama/Llama-3.2-1B-Instruct",
    # "meta/llama3.2-3B": "meta-llama/Llama-3.2-3B-Instruct",
    # "meta/llama3.1-8B": "meta-llama/Llama-3.1-8B-Instruct",

    # AWQ_4bit
    "Qwen/Qwen3-4B-AWQ-int4": "Qwen/Qwen3-4B-AWQ",
    # "joshmiller656/llama3.2-1B-awq-int4": "joshmiller656/Llama3.2-1B-Instruct-AWQ-INT4",
    # "joshmiller656/llama3.2-3B-awq-int4": "joshmiller656/Llama3.2-3B-Instruct-AWQ-INT4",
    # "lurker18/llama3.1-8B-awq-int4": "lurker18/Llama_3.1_8B_Instruct_AWQ_4bit",
    
    # # GPTQ_4bit
    # "kaitchup/Qwen3-4B-GPTQ-int4" : "kaitchup/Qwen3-4B-autoround-4bit-gptq",
    "Almheiri/llama3.2-1B-GPTQ-int4" : "Almheiri/Llama-3.2-1B-Instruct-GPTQ-INT4",
    "rkumar70900/llama3.2-3B-GPTQ-int4" : "rkumar70900/Llama-3.2-3B-Instruct-GPTQ-INT4",
    "DaraV/llama3.1-8B-GPTQ-int4" : "DaraV/LLaMA-3.1-8B-Instruct-INT4-GPTQ",

    # 8bit 존재 파일
    # Qwen3-4B의 GPTQ 8bit 버전은 식별 되지 않았음
    "adriabama06/Llama-3.2-1B-Instruct-GPTQ-8bit-128g" : "adriabama06/Llama-3.2-1B-Instruct-GPTQ-8bit-128g",
    "clowman/Llama-3.2-3B-Instruct-GPTQ-Int8" : "clowman/Llama-3.2-3B-Instruct-GPTQ-Int8",
    "1qbalamo93/Meta-Llama-3.1-8B-Instruct-GPTQ-Q_8" : "1qbalamo93/Meta-Llama-3.1-8B-Instruct-GPTQ-Q_8"

}   

# --- 2. 모델 로딩 ---

loaded_models = {}
loaded_tokenizers = {}

print(f"===== Targeting device: {TARGET_DEVICE} =====")

# 모델 목록을 순회하며 로드
for model_name, model_id in MODEL_LIST.items():
    print(f"\n--- Loading model: {model_name} ({model_id}) ---")
    try:
        # VRAM 효율을 위해 bfloat16 데이터 타입으로 로드 (A100에서 효율적)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16, 
            trust_remote_code=True # 일부 모델(Phi-3 등)에 필요
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)

        # 모델을 지정된 GPU로 이동
        model.to(TARGET_DEVICE)
        
        # 추론 모드로 설정 (Dropout 등 비활성화)
        model.eval()

        # 로드된 모델과 토크나이저를 딕셔너리에 저장
        loaded_models[model_name] = model
        loaded_tokenizers[model_name] = tokenizer

        print(f"✅ {model_name} loaded successfully on {TARGET_DEVICE}.")
        
    except Exception as e:
        print(f"❌ Failed to load {model_name}. Error: {e}")
        # 메모리 정리
        del model
        gc.collect()
        torch.cuda.empty_cache()


# --- 3. 로딩 완료 후 상태 확인 ---

print("\n========================================================")
print("✅ All models loaded. Current GPU memory usage:")
# 현재 GPU의 할당된 메모리 출력
allocated_memory_gb = torch.cuda.memory_allocated(TARGET_DEVICE) / (1024**3)
print(f"Allocated memory on {TARGET_DEVICE}: {allocated_memory_gb:.2f} GB")
print(f"Loaded models: {list(loaded_models.keys())}")
print("========================================================\n")


