import sys
import json
import os
import requests
import urllib3
from dotenv import load_dotenv

# Load .env file from the current directory or parent directory
# Since llm_client.py is in backend/, we check there first
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

# Suppress warnings for self-signed certificates in internal enterprise networks
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Force UTF-8 encoding for stdin and stdout on Windows
if sys.platform == 'win32':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stdin.reconfigure(encoding='utf-8')

import time

# Reasoning-family models (gpt-5.x, o1, o3, ...) reject sampling params
# (temperature/top_p/penalties) and use max_completion_tokens instead of
# max_tokens. Extend this prefix list as new reasoning models are approved
# on the internal gateway.
_REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")

def _is_reasoning_model(model_name):
    m = (model_name or "").lower()
    return m.startswith(_REASONING_MODEL_PREFIXES)

def generate_text(system_prompt, user_content, temperature=0.2, max_tokens=1500,
                   response_format=None, model=None, return_meta=False):
    """
    Centralized LLM invocation function.
    Modify this function when moving to the internal VDI to match the target LLM API specifications.

    model:       overrides LLM_MODEL_NAME for this call (used by multi-backbone experiments).
    return_meta: if True, returns (content, meta) where meta has usage/latency info
                 instead of returning content alone. Default False preserves the
                 original string-only return for existing callers.
    """
    llm_api_url = os.environ.get("LLM_API_URL", "https://api.internal-llm.example.com/v1/chat/completions")
    llm_api_key = os.environ.get("LLM_API_KEY", "your_llm_api_key_here")
    model_name = model or os.environ.get("LLM_MODEL_NAME", "gpt-4o-mini")

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
    }

    if _is_reasoning_model(model_name):
        # Reasoning models: no sampling params, completion tokens use a
        # different field name, and generated content competes with hidden
        # reasoning tokens for the budget, so we pad generously.
        payload["max_completion_tokens"] = max(max_tokens, 4000)
    else:
        payload["temperature"] = temperature
        payload["max_tokens"] = max_tokens
        payload["top_p"] = 1.0
        payload["frequency_penalty"] = 0
        payload["presence_penalty"] = 0

    if response_format:
        payload["response_format"] = response_format

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {llm_api_key}"
    }

    meta = {"model": model_name, "latency_s": None,
            "prompt_tokens": None, "completion_tokens": None,
            "reasoning_tokens": None, "total_tokens": None, "error": None}

    try:
        is_internal = "internal-llm" in llm_api_url
        verify_ssl = False if is_internal else True

        start = time.monotonic()
        response = requests.post(llm_api_url, headers=headers, json=payload, verify=verify_ssl, timeout=300)
        meta["latency_s"] = round(time.monotonic() - start, 3)
        response.raise_for_status()

        data = response.json()

        usage = data.get('usage', {}) or {}
        meta["prompt_tokens"] = usage.get("prompt_tokens")
        meta["completion_tokens"] = usage.get("completion_tokens")
        meta["total_tokens"] = usage.get("total_tokens")
        details = usage.get("completion_tokens_details", {}) or {}
        meta["reasoning_tokens"] = details.get("reasoning_tokens")

        if 'choices' in data and len(data['choices']) > 0:
            content = data['choices'][0].get('message', {}).get('content', '')
            if content:
                content = content.strip()
                return (content, meta) if return_meta else content

        meta["error"] = "empty_content"
        empty_msg = f"Error: No content returned in API response. Response: {json.dumps(data)}"
        return (empty_msg, meta) if return_meta else empty_msg

    except requests.exceptions.RequestException as e:
        error_msg = str(e)
        if 'response' in locals() and response is not None and response.text:
            error_msg += f" - Response Body: {response.text}"
        meta["error"] = error_msg
        result = f"Error calling LLM API: {error_msg}"
        return (result, meta) if return_meta else result


def get_embedding(text, model="text-embedding-3-small"):
    """
    Fetches a single embedding vector via the OpenAI-compatible /v1/embeddings
    endpoint, derived from LLM_API_URL by swapping the chat-completions path.
    Used by the hybrid (BM25 + dense) B5 retrieval baseline.
    """
    llm_api_url = os.environ.get("LLM_API_URL", "https://api.internal-llm.example.com/v1/chat/completions")
    llm_api_key = os.environ.get("LLM_API_KEY", "your_llm_api_key_here")
    embeddings_url = llm_api_url.replace("/chat/completions", "/embeddings")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {llm_api_key}"
    }
    payload = {"model": model, "input": text}

    is_internal = "internal-llm" in llm_api_url
    verify_ssl = False if is_internal else True

    response = requests.post(embeddings_url, headers=headers, json=payload, verify=verify_ssl, timeout=120)
    response.raise_for_status()
    data = response.json()
    return data["data"][0]["embedding"]

def get_llm_response(question, context):
    """
    Calls the internal enterprise LLM using OpenAI Chat Completion API specification.
    """
    llm_api_url = os.environ.get("LLM_API_URL", "https://api.internal-llm.example.com/v1/chat/completions")
    llm_api_key = os.environ.get("LLM_API_KEY", "your_llm_api_key_here")
    model_name = os.environ.get("LLM_MODEL_NAME", "gpt-4o-mini") # Default to a common OpenAI model name

    # Structured System Prompt
    clean_context = context.strip() if context else ""
    if clean_context and len(clean_context) > 10: # Ensure there's actual content
        system_prompt = (
            "당신은 사내 지식 베이스(Confluence 및 CSV)를 기반으로 답변하는 전문 어시스턴트입니다.\n"
            "제공된 [Context] 섹션의 정보를 바탕으로 사용자의 질문에 답변하세요.\n"
            "지침:\n"
            "1. 질문에 대한 답변이 [Context]에 있다면 그 내용을 바탕으로 상세히 설명하세요.\n"
            "2. 만약 [Context] 내용만으로 답변할 수 없다면, 외부 지식을 사용하지 말고 "
            "\"제공된 지식 베이스 내에는 해당 정보를 찾을 수 없습니다.\"라고 답변하세요.\n"
            "3. 답변은 항상 한국어로, 친절하고 전문적인 어조로 작성하세요.\n"
            "4. 기술적인 용어는 정확하게 사용하되, 가독성 있게 구조화하여 답변하세요."
        )
        user_content = f"[Context]\n{clean_context}\n\n[User Question]\n{question}"
    else:
        system_prompt = (
            "당신은 사용자에게 유익한 정보를 제공하는 친절한 AI 어시스턴트입니다.\n"
            "사용자의 질문이나 키워드에 대해 당신이 알고 있는 일반적인 지식을 활용하여 상세하게 답변해 주세요.\n"
            "답변 지침:\n"
            "1. 한국어로 친절하고 정중하게 답변하세요.\n"
            "2. 질문이 짧은 키워드(예: '세종대왕')인 경우, 해당 주제에 대한 정의, 업적, 역사적 배경 등 핵심 내용을 풍부하게 설명해 주세요.\n"
            "3. 사용자의 의도를 파악하여 가장 도움이 되는 방향으로 답변하세요."
        )
        user_content = question

    return generate_text(system_prompt, user_content, temperature=0.2, max_tokens=1500)

if __name__ == "__main__":
    # Expecting inputs via stdin as JSON for robustness with large contexts
    try:
        input_data = sys.stdin.read()
        if not input_data:
            print("Error: No input data received via stdin")
            sys.exit(1)
            
        params = json.loads(input_data)
        question = params.get("question", "")
        context = params.get("context", "")
        
        if not question:
            print("Error: Question is missing in input")
            sys.exit(1)
            
        answer = get_llm_response(question, context)
        print(answer)
        
    except json.JSONDecodeError:
        print("Error: Invalid JSON input")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)
