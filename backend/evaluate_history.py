import os
import sys
import argparse
from llm_client import generate_text

def read_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()

def evaluate_history(raw_file_path, history_file_path, target_project):
    try:
        raw_content = read_file(raw_file_path)
    except Exception as e:
        print(f"Error reading raw file: {e}")
        return

    try:
        history_content = read_file(history_file_path)
    except Exception as e:
        print(f"Error reading history file: {e}")
        return

    system_prompt = f"""당신은 PMO 지식 아카이브의 품질을 평가하는 전문 평가자입니다.
제공된 [Raw Source] 문서의 내용 중에서 '{target_project}' 과제에 해당하는 내용이, [History] 파일에 얼마나 정보의 손실 없이 간결하게 요약 정리되었는지 판단하여 점수를 매겨주세요.

### 평가 기준 (총 100점 만점)
1. **포괄성 (Comprehensiveness, 40점)**: Raw 소스의 핵심 마일스톤, 주요 이슈, 의사결정 사항, 향후 계획이 누락 없이 모두 포함되었는가? 하위 세부 과제가 편중 없이 추출되었는가?
2. **간결성 (Conciseness, 30점)**: 불필요한 배경 설명이나 미사여구 없이, 개조식으로 빠르게 읽히도록 핵심만 잘 압축되었는가?
3. **정확성 (Accuracy, 30점)**: 날짜, 수치, 버전, 이슈 상태 등이 Raw 소스와 일치하는가? 환각(Hallucination)은 없는가?

### 출력 형식 (마크다운)
- **간결성**: [점수]/30 - [평가 내용]
- **정확성**: [점수]/30 - [평가 내용]
- **포괄성**: [점수]/40 - [평가 내용]
- **총점**: [총합]/100
- **총평 및 개선 피드백**: [종합 평가 및 개선 제안]
"""

    user_content = f"### [Raw Source]\n{raw_content}\n\n### [History ({target_project})]\n{history_content}"

    print(f"평가를 시작합니다: {target_project}")
    print("LLM API를 호출하는 중...")
    
    result = generate_text(system_prompt, user_content, temperature=0.1, max_tokens=2000)
    
    print("\n" + "="*50)
    print(f"[{target_project}] 요약 품질 평가 결과")
    print("="*50)
    print(result)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the quality of history extraction.")
    parser.add_argument("--raw", required=True, help="Path to the raw source file")
    parser.add_argument("--history", required=True, help="Path to the history markdown file")
    parser.add_argument("--project", required=True, help="Name of the target project (e.g., '[Consumer]')")
    
    args = parser.parse_args()
    
    evaluate_history(args.raw, args.history, args.project)
