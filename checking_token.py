# check_tokens.py

import os
import glob
from transformers import AutoTokenizer

# --- 1. 설정

MODEL_ID = "Qwen/Qwen3-0.6B" 
PROMPT_DIR = "prompts"

# --- 2. 토크나이저 준비
print(f"'{MODEL_ID}' 모델의 토크나이저를 불러오는 중...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    print("토크나이저 로드 완료.")
except Exception as e:
    print(f"오류: 토크나이저를 불러올 수 없습니다. 모델 ID를 확인해주세요. 에러 메시지: {e}")
    exit()

# --- 3. 프롬프트 파일 토큰 수 확인 ---
print("-" * 50)
print("프롬프트 파일별 토큰 수를 확인합니다...")
print(f"대상 폴더: '{PROMPT_DIR}'")
print("-" * 50)


prompt_files = sorted(glob.glob(os.path.join(PROMPT_DIR, '*.txt')))

if not prompt_files:
    print(f"경고: '{PROMPT_DIR}' 디렉토리에서 .txt 파일을 찾을 수 없습니다.")
    print("prompt_0k.txt, prompt_1k.txt 등의 파일이 있는지 확인해주세요.")
else:
    for prompt_path in prompt_files:
        prompt_name = os.path.basename(prompt_path)
        
        try:
            
            with open(prompt_path, 'r', encoding='utf-8') as f:
                prompt_text = f.read()

     
            messages = [{"role": "user", "content": prompt_text}]
            formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            # 토큰화 실행
            input_ids = tokenizer(formatted_prompt).input_ids

            # 토큰 개수 출력
            token_count = len(input_ids)
            print(f"📄 파일: {prompt_name:<15} | 🔑 토큰 수: {token_count}")

        except Exception as e:
            print(f"오류: '{prompt_name}' 파일을 처리하는 중 문제가 발생했습니다: {e}")

print("-" * 50)
print("확인 완료.")