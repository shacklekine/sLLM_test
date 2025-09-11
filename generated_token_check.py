import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os # os 라이브러리 추가

# --- 1. 설정 ---
# 확인하고 싶은 모델 ID를 여기에 입력하세요.
MODEL_ID = "Qwen/Qwen1.5-1.8B-Chat"

# --- 프롬프트 파일 설정 ---
PROMPT_DIR = "prompts"  # 프롬프트가 있는 폴더 이름
PROMPT_FILENAME = "your_prompt_file.txt" # ★★★ 사용하고 싶은 파일 이름으로 변경하세요 ★★★
PROMPT = "" # 프롬프트를 저장할 변수 초기화

try:
    prompt_path = os.path.join(PROMPT_DIR, PROMPT_FILENAME)
    with open(prompt_path, 'r', encoding='utf-8') as f:
        PROMPT = f.read()
    print(f">>> 프롬프트 파일 로드 완료: {prompt_path}")
except FileNotFoundError:
    print(f"!!! 오류: 프롬프트 파일을 찾을 수 없습니다. 경로를 확인해주세요: {prompt_path}")
    exit()


# --- 2. 모델 및 토크나이저 로드 ---
print(f">>> 모델 및 토크나이저 로드 중: {MODEL_ID}")
device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16
    ).to(device)
    print(">>> 로드 완료.")
except Exception as e:
    print(f"!!! 모델 로드 중 오류 발생: {e}")
    exit()

# --- 3. 프롬프트 준비 및 토큰화 ---
messages = [
    {"role": "user", "content": PROMPT}
]
input_ids = tokenizer.apply_chat_template(
    messages,
    return_tensors="pt"
).to(device)

# --- 4. 답변 생성 ---
print("\n>>> 답변 생성 중...")
outputs = model.generate(
    input_ids,
    max_new_tokens=256,
    pad_token_id=tokenizer.eos_token_id
)

response_ids = outputs[0][len(input_ids[0]):]
response_text = tokenizer.decode(response_ids, skip_special_tokens=True)

# --- 5. 결과 출력 ---
print("\n" + "="*50)
print("     모델이 생성한 답변 (최대 256 토큰)")
print("="*50)
print(response_text)
print("\n" + "="*50)
print(f"생성된 토큰 수: {len(response_ids)}")
print("="*50)