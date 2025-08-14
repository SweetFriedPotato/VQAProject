# code/inference.py
# -*- coding: utf-8 -*-

# ==============================================================================
# 2025 Samsung Collegiate Programming Challenge: AI Challenge
# 제출자: 최지희
# 개발 환경:
#   - OS: Windows 11
#   - Python: 3.10
#   - 주요 라이브러리: requirements.txt 참조
#
# 핵심 전략: '다중 관점 묘사 후 최종 추론' (Multi-perspective Describe and Infer)
#   - 본 코드는 사전 학습된 모델의 가중치를 변경하지 않는 추론 전용 스크립트입니다.
# ==============================================================================

import os
import torch
import pandas as pd
import re
from PIL import Image
from transformers import AutoProcessor, InstructBlipForConditionalGeneration
from tqdm import tqdm

# --- 모델 및 실행 환경 설정 ---
# 모델 경로: 프로젝트 루트의 model 폴더를 기준으로 상대 경로 지정
MODEL_PATH = "./model/Salesforce/instructblip-flan-t5-xl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"✅ 최종 추론 코드를 시작합니다. 사용하는 장치: {DEVICE}")

# --- 추론 실행 함수 ---
def run_inference():
    """
    '세 명의 전문가' 앙상블 전략을 사용하여 전체 테스트 데이터에 대한 추론을 실행하고,
    제출 파일을 생성하는 메인 함수입니다.
    """
    # 로컬에 저장된 모델과 프로세서를 불러옵니다.
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model = InstructBlipForConditionalGeneration.from_pretrained(
        MODEL_PATH, 
        torch_dtype=torch.float16, # 메모리 효율을 위해 16비트 부동소수점 사용
        device_map="auto"       # 사용 가능한 장치에 모델 레이어를 자동으로 배분
    )
    model.eval() # 모델을 추론 모드로 설정

    # 데이터 경로: 프로젝트 루트의 data 폴더를 기준으로 상대 경로 지정
    test_df = pd.read_csv('./data/test.csv')
    results = []

    def extract_answer(text):
        """
        모델이 생성한 텍스트에서 최종 답변(A, B, C, D)을 추출하는 함수입니다.
        """
        last_part = text.strip().upper()
        match = re.search(r"(?:ANSWER|CONCLUSION|CHOICE|OPTION IS|ANSWER IS):\s*([A-D])", last_part)
        if match: return match.group(1)
        fallback_match = re.findall(r'\b([A-D])\b', last_part)
        return fallback_match[-1] if fallback_match else 'C'

    pbar = tqdm(test_df.iterrows(), total=len(test_df), desc="'세 명의 전문가' 앙상블 추론 진행 중")
    for _, row in pbar:
        # data 폴더 내의 상대 경로를 사용하여 이미지 로드
        image = Image.open(f"./data/{row['img_path']}").convert('RGB')
        
        # --- 1단계: 세 개의 다른 관점으로 이미지 묘사 ---
        captions = {}
        prompts = {
            "Analyst": "List all the key objects, people, and their specific attributes visible in the image.",
            "Narrator": "Describe the overall scene, the main activity, and the interactions between subjects in the image as a short story.",
            "Detective": "Infer the purpose, context, or potential outcome of the situation shown in the image."
        }
        
        for expert, prompt in prompts.items():
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE, torch.float16)
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)
            captions[expert] = processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()

        # --- 2단계: 최종 토론 및 결론 도출 ---
        question = row['Question']
        choices = f"A. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}"
        
        final_prompt = f"""[Three Expert Reports on an Image]
Expert A (Objective Analyst) reported: "{captions['Analyst']}"
Expert B (Contextual Narrator) reported: "{captions['Narrator']}"
Expert C (Inference Detective) reported: "{captions['Detective']}"
[Final Task]
Based *only* on the comprehensive analysis from the three expert reports above, answer the following multiple-choice question.
Question: {question}
Options:\n{choices}\nFinal Answer:"""

        dummy_image = Image.new('RGB', (224, 224), 'white')
        final_inputs = processor(images=dummy_image, text=final_prompt, return_tensors="pt").to(DEVICE, torch.float16)

        with torch.no_grad():
            final_outputs = model.generate(**final_inputs, max_new_tokens=5, do_sample=False)
        
        generated_answer_text = processor.batch_decode(final_outputs, skip_special_tokens=True)[0].strip()
        final_answer = extract_answer(generated_answer_text)
        results.append(final_answer)

    # --- 3단계: 제출 파일 생성 ---
    submission_df = pd.read_csv('./data/sample_submission.csv')
    submission_df['answer'] = results
    # 최종 제출 파일은 프로젝트 루트에 submission.csv로 생성됩니다.
    submission_df.to_csv('./submission.csv', index=False)
    print("🎉 최종 제출 파일 'submission.csv'를 생성했습니다.")

if __name__ == "__main__":
    run_inference()