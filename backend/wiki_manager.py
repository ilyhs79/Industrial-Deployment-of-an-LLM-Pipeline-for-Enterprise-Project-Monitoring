import sys

import json

import os

import time

from datetime import datetime

import requests

import urllib3

from dotenv import load_dotenv

from llm_client import generate_text



load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)



# ─────────────────────────────────────────────────────────────────────────────

# Robust JSON Repair Engine

# Handles ALL known LLM JSON output failure modes regardless of document type.

# ─────────────────────────────────────────────────────────────────────────────



def _strip_llm_wrapper(text):

    """Remove markdown code fences and leading/trailing whitespace."""

    text = text.strip()

    if text.startswith("```json"):

        text = text[7:]

    elif text.startswith("```"):

        text = text[3:]

    if text.endswith("```"):

        text = text[:-3]

    return text.strip()





def _sanitize_control_chars(text):

    """

    Walk the JSON character-by-character.

    Inside string values, replace literal control chars (\\n \\r \\t and others)

    with proper JSON escape sequences.  This fixes 'Expecting , delimiter'

    errors caused by LLMs embedding raw newlines inside string fields.

    Correctly handles already-escaped sequences (\\n, \\t, etc.) by peeking

    at the character after a backslash before consuming it.

    """

    result = []

    in_string = False

    i = 0

    while i < len(text):

        ch = text[i]

        if in_string:

            if ch == '\\':

                # Peek at next char to determine if this is a valid escape sequence

                if i + 1 < len(text):

                    next_ch = text[i + 1]

                    if next_ch in ('"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'):

                        # Valid JSON escape — keep both chars as-is

                        result.append(ch)

                        result.append(next_ch)

                        i += 2

                        continue

                    else:

                        # Stray backslash — escape it

                        result.append('\\\\')

                        i += 1

                        continue

                else:

                    result.append('\\\\')

            elif ch == '"':                   # end of string

                in_string = False

                result.append(ch)

            elif ch == '\n':

                result.append('\\n')

            elif ch == '\r':

                result.append('\\r')

            elif ch == '\t':

                result.append('\\t')

            elif ord(ch) < 0x20:              # other control chars — drop

                pass

            else:

                result.append(ch)

        else:

            if ch == '"':

                in_string = True

            result.append(ch)

        i += 1

    return ''.join(result)





def _aggressive_string_repair(text):

    """

    More aggressive repair: uses Python's string processing to find JSON string

    values that contain unescaped newlines and fix them.

    Works by splitting on quote boundaries and processing each segment.

    """

    import re

    # Replace literal newlines that appear inside JSON string values

    # Strategy: find content between quotes that spans multiple lines

    # and collapse newlines within them

    def fix_string_value(m):

        inner = m.group(1)

        # Escape control chars inside the matched string value

        inner = inner.replace('\\n', '\x00NEWLINE\x00')  # protect already-escaped

        inner = inner.replace('\n', '\\n')

        inner = inner.replace('\\t', '\x00TAB\x00')       # protect already-escaped

        inner = inner.replace('\t', '\\t')

        inner = inner.replace('\r', '\\r')

        inner = inner.replace('\x00NEWLINE\x00', '\\n')   # restore

        inner = inner.replace('\x00TAB\x00', '\\t')       # restore

        return '"' + inner + '"'

    

    # Match string values: "..." but handle escaped quotes inside

    # This is a simplified approach - may not handle all edge cases

    try:

        result = re.sub(r'"((?:[^"\\]|\\.)*)"', fix_string_value, text, flags=re.DOTALL)

        return result

    except Exception:

        return text





def _fix_structural_errors(text):

    """

    Apply regex fixes for common LLM structural mistakes:

      • Trailing commas before } or ]

      • Leading commas after { or [

    """

    import re

    text = re.sub(r',(\s*[}\]])', r'\1', text)   # trailing comma

    text = re.sub(r'([{\[]\s*),', r'\1', text)    # leading comma

    return text





def _close_truncated_json(text):

    """

    When the LLM is cut off by the token limit, the JSON will be missing

    closing brackets/braces.  This function tracks open structures via a

    stack and appends the required closing characters.

    Also closes any open string value first.

    """

    stack = []

    in_string = False

    escape_next = False

    for ch in text:

        if escape_next:

            escape_next = False

            continue

        if in_string:

            if ch == '\\':

                escape_next = True

            elif ch == '"':

                in_string = False

        else:

            if ch == '"':

                in_string = True

            elif ch == '{':

                stack.append('}')

            elif ch == '[':

                stack.append(']')

            elif ch in ']}' and stack and stack[-1] == ch:

                stack.pop()



    closing = ''

    if in_string:          # close dangling string

        closing += '"'

    closing += ''.join(reversed(stack))

    return text + closing





def _regex_salvage(raw):

    """

    Last-resort rescue: use regex to extract whatever structured data exists

    even in severely malformed JSON.  Returns a dict or None.

    """

    import re

    result = {}



    # ── extracted_data entries ("[대분류명]": "…") ──────────────────────────

    extracted = {}

    for m in re.finditer(r'"(\[[^\]]+\])"\s*:\s*"((?:[^"\\]|\\.)*)"', raw):

        key = m.group(1)

        val = m.group(2).replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t')

        extracted[key] = val

    if extracted:

        result['extracted_data'] = extracted



    # ── files_to_update (wiki content mode) ────────────────────────────────

    path_m = re.search(r'"path"\s*:\s*"([^"]+)"', raw)

    if path_m:

        path = path_m.group(1)

        # Try to grab content value robustly

        content_m = re.search(r'"content"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.DOTALL)

        if not content_m:

            # Truncated — grab everything after "content": "

            content_m = re.search(r'"content"\s*:\s*"(.*)', raw, re.DOTALL)

        if content_m:

            content = content_m.group(1)

            # Strip trailing JSON artefacts

            import re as _re

            for pat in [r'"\s*\}\s*\]\s*\}\s*$', r'"\s*\}\s*$', r'"$']:

                content = _re.sub(pat, '', content)

            content = content.replace('\\n', '\n').replace('\\"', '"').replace('\\t', '\t')

            result['files_to_update'] = [{'path': path, 'content': content}]



    # ── graph nodes ─────────────────────────────────────────────────────────

    nodes = []

    for m in re.finditer(

        r'\{[^{}]*?"type"\s*:\s*"(?:Project|SubTask|Tech|Partner|Issue)"[^{}]*?\}',

        raw, re.DOTALL

    ):

        try:

            node = json.loads(_sanitize_control_chars(m.group(0)))

            nodes.append(node)

        except Exception:

            id_m = re.search(r'"id"\s*:\s*"([^"]+)"', m.group(0))

            type_m = re.search(r'"type"\s*:\s*"([^"]+)"', m.group(0))

            if id_m and type_m:

                nodes.append({'id': id_m.group(1), 'type': type_m.group(1)})

    if nodes:

        result.setdefault('graph', {'nodes': nodes, 'edges': []})



    return result if result else None





def robust_parse_json(raw_text):

    """

    Multi-strategy JSON parser.  Tries strategies from least to most invasive:



      S1  – json.loads with strict=False  (handles most cases)

      S2  – Sanitize control chars → parse

      S2b – Aggressive string repair → parse

      S3  – Sanitize + fix structural errors → parse

      S3b – Aggressive repair + fix structural errors → parse

      S4  – Sanitize + fix + close truncated JSON → parse

      S4b – Aggressive + fix + close truncated → parse

      S5  – Regex salvage of partial data  (last resort)



    Returns a dict on success.

    Raises ValueError with a diagnostic message if all strategies fail.

    """

    # Pre-process

    text = _strip_llm_wrapper(raw_text)

    

    print(f"[JSON-REPAIR] Input length: {len(raw_text)}, after strip: {len(text)}", file=sys.stderr)



    # Isolate the outermost JSON object

    start = text.find('{')

    if start == -1:

        result = _regex_salvage(raw_text)

        if result:

            print("[JSON-REPAIR] S5(regex): no JSON object found, salvaged partial data", file=sys.stderr)

            return result

        raise ValueError(f"No JSON object found in LLM response: {raw_text[:300]}")



    end = text.rfind('}')

    json_text = text[start:end + 1] if end > start else text[start:]



    errors = []



    # S1 – strict=False

    try:

        return json.loads(json_text, strict=False)

    except json.JSONDecodeError as e:

        errors.append(f"S1: {e}")

        print(f"[JSON-REPAIR] S1 failed: {e}", file=sys.stderr)



    # S2 – sanitize control chars

    try:

        s2 = _sanitize_control_chars(json_text)

        return json.loads(s2)

    except json.JSONDecodeError as e:

        errors.append(f"S2: {e}")

        print(f"[JSON-REPAIR] S2 failed: {e}", file=sys.stderr)



    # S2b – aggressive string repair

    try:

        s2b = _aggressive_string_repair(json_text)

        return json.loads(s2b)

    except json.JSONDecodeError as e:

        errors.append(f"S2b: {e}")

        print(f"[JSON-REPAIR] S2b failed: {e}", file=sys.stderr)



    # S3 – sanitize + fix structural errors

    try:

        s3 = _fix_structural_errors(_sanitize_control_chars(json_text))

        return json.loads(s3)

    except json.JSONDecodeError as e:

        errors.append(f"S3: {e}")



    # S3b – aggressive repair + fix structural errors

    try:

        s3b = _fix_structural_errors(_aggressive_string_repair(json_text))

        return json.loads(s3b)

    except json.JSONDecodeError as e:

        errors.append(f"S3b: {e}")



    # S4 – sanitize + fix + close truncated

    try:

        s4 = _close_truncated_json(_fix_structural_errors(_sanitize_control_chars(json_text)))

        return json.loads(s4)

    except json.JSONDecodeError as e:

        errors.append(f"S4: {e}")



    # S4b – aggressive + fix + close truncated

    try:

        s4b = _close_truncated_json(_fix_structural_errors(_aggressive_string_repair(json_text)))

        return json.loads(s4b)

    except json.JSONDecodeError as e:

        errors.append(f"S4b: {e}")

        print(f"[JSON-REPAIR] S4b failed: {e}", file=sys.stderr)



    # S5 – regex salvage

    result = _regex_salvage(raw_text)

    if result:

        print(f"[JSON-REPAIR] S5(regex salvage) succeeded. Prior errors: {' | '.join(errors)}", file=sys.stderr)

        return result



    print(f"[JSON-REPAIR] ALL strategies failed. Errors: {' | '.join(errors)}", file=sys.stderr)

    print(f"[JSON-REPAIR] Raw sample (first 800 chars): {raw_text[:800]}", file=sys.stderr)

    raise ValueError(f"Failed to parse LLM JSON: {errors[0].split(': ', 1)[1] if errors else 'unknown error'}")



# ─────────────────────────────────────────────────────────────────────────────



def get_korean_week_label(date_str):

    """

    Convert a date string like '2026-05-15' or '20260515' into a Korean week label like '2026년 5월 3주차'.

    Matches standard Korean calendar convention.

    """

    if not date_str:

        return None

    date_str = str(date_str).replace("-", "").strip()

    if len(date_str) != 8 or not date_str.isdigit():

        import re

        m = re.search(r'\b(20\d{6})\b', date_str)

        if m:

            date_str = m.group(1)

        else:

            return None

    try:

        dt = datetime.strptime(date_str, "%Y%m%d")

        week_num = (dt.day - 1) // 7 + 1

        return f"{dt.year}년 {dt.month}월 {week_num}주차"

    except Exception:

        return None



if sys.platform == 'win32':

    if hasattr(sys.stdout, 'reconfigure'):

        sys.stdout.reconfigure(encoding='utf-8')

        sys.stdin.reconfigure(encoding='utf-8')




def _build_hierarchy_mapping(hierarchy_content):
    import re
    mapping = {}
    current_top_level = None
    for line in hierarchy_content.split('\n'):
        # Match top level project like [Line A]
        match = re.search(r'\[(.*?)\]', line)
        if match and ('├─' in line or '└─' in line) and not '(A-' in line:
            current_top_level = f"[{match.group(1)}]"
            mapping[match.group(1).strip()] = current_top_level
            # Also map with underscores instead of slashes
            mapping[match.group(1).replace('/', '_').strip()] = current_top_level
            continue
        
        if current_top_level:
            # Extract text from lines like ├─ (A-01) Line A 사업
            # or ├─ ProductD 관련
            clean_line = line.replace('├─', '').replace('└─', '').replace('│', '').strip()
            if clean_line:
                # Remove (A-xx) prefix if exists
                clean_line = re.sub(r'\(.*?\)\s*', '', clean_line).strip()
                if clean_line:
                    mapping[clean_line] = current_top_level

    # Explicitly map known problematic ones just in case
    mapping['ProductN'] = '[Discontinued]'
    mapping['ProductM'] = '[Discontinued]'
    mapping['ProductP'] = '[Discontinued]'
    mapping['Line A core'] = '[Line A]'
    mapping['ProductA'] = '[Shared and Other]'
    mapping['ProductT'] = '[Shared and Other]'
    mapping['전화 광고'] = '[Shared and Other]'
    
    return mapping

def _remap_extracted_data(extracted_data, hierarchy_content):
    mapping = _build_hierarchy_mapping(hierarchy_content)
    top_levels_set = set(mapping.values())
    
    remapped_data = {}
    for key, text in extracted_data.items():
        clean_key = key.replace('[', '').replace(']', '').strip()
        target_key = None
        
        # 1. Exact match in mapping
        if clean_key in mapping:
            target_key = mapping[clean_key]
        else:
            # 2. Substring match
            for map_k, map_v in mapping.items():
                if map_k in clean_key or clean_key in map_k:
                    target_key = map_v
                    break
            
            # 3. If still no match, check if it's already a valid top-level (maybe slightly different string)
            if not target_key:
                for tl in top_levels_set:
                    if clean_key in tl:
                        target_key = tl
                        break
        
        if target_key:
            if target_key in remapped_data:
                remapped_data[target_key] += "\n\n" + text
            else:
                remapped_data[target_key] = text
        else:
            print(f"    [WARN] Dropping unmappable LLM hallucinated project key: {key}", file=sys.stderr)
            
    return remapped_data

def _clean_graph_projects(graph, hierarchy_content):
    if not graph or not graph.get('nodes'):
        return graph
        
    mapping = _build_hierarchy_mapping(hierarchy_content)
    top_levels_set = set(mapping.values())
    
    for node in graph.get('nodes', []):
        if node.get('type') == 'Project':
            clean_id = node.get('id', '').replace('[', '').replace(']', '').strip()
            # If the node ID is exactly one of the top levels, ensure brackets
            if f"[{clean_id}]" in top_levels_set:
                node['id'] = f"[{clean_id}]"
            else:
                # It's an invalid Project node (e.g. Assistant 노트). Demote to SubTask.
                node['type'] = 'SubTask'
                
                # Attempt to find its parent
                target_key = None
                if clean_id in mapping:
                    target_key = mapping[clean_id]
                else:
                    for map_k, map_v in mapping.items():
                        if map_k in clean_id or clean_id in map_k:
                            target_key = map_v
                            break
                            
                if target_key:
                    node['parent'] = target_key
                    
    return graph

def manage_wiki(new_sources, wiki_state, target_project=None, list_projects_only=False, **params):

    # Ensure explicit args are reflected in params for internal use

    if target_project and 'target_project' not in params: params['target_project'] = target_project

    if list_projects_only and 'list_projects_only' not in params: params['list_projects_only'] = list_projects_only

    # Read Project Hierarchy

    hierarchy_path = os.path.join(os.path.dirname(__file__), '..', 'project_hierarchy.md')

    hierarchy_content = ""

    if os.path.exists(hierarchy_path):

        with open(hierarchy_path, 'r', encoding='utf-8') as f:

            hierarchy_content = f.read()



    # Read Wiki Guidelines

    guidelines_path = os.path.join(os.path.dirname(__file__), '..', 'PMO_LLMwiki.md')

    guidelines_content = ""

    if os.path.exists(guidelines_path):

        with open(guidelines_path, 'r', encoding='utf-8') as f:

            guidelines_content = f.read()



    # Read Issue Criteria

    issue_criteria_path = os.path.join(os.path.dirname(__file__), '..', '이슈판단기준.md')

    issue_criteria_content = ""

    if os.path.exists(issue_criteria_path):

        with open(issue_criteria_path, 'r', encoding='utf-8') as f:

            issue_criteria_content = f.read()



    # Format current wiki state

    wiki_context = ""

    for filename, content in wiki_state.items():

        wiki_context += f"--- FILE: {filename} ---\n{content}\n\n"



    # Format new sources

    sources_context = ""

    for src in new_sources:

        text = src.get('text', '')

        if len(text) > 40000:

            text = text[:40000] + "\n... [Content truncated due to length limits]"

        

        # Calculate week mapping label dynamically to prevent LLM date/week hallucination

        date_val = src.get('lastModified')

        if not date_val:

            import re

            m = re.search(r'\b(20\d{6})\b', src.get('title', ''))

            if m:

                date_val = m.group(1)

        

        week_label = get_korean_week_label(date_val)

        if week_label:

            sources_context += f"--- NEW SOURCE: {src.get('title', 'Unknown')} (매핑 대상 주차: {week_label}) ---\n{text}\n\n"

        else:

            sources_context += f"--- NEW SOURCE: {src.get('title', 'Unknown')} ---\n{text}\n\n"



    # Extract target project context

    extracted_context = params.get("extracted_context", "")

    sources_to_use = sources_context

    if target_project and extracted_context and not params.get("generate_history_only"):

        sources_to_use = f"=== 대주제 과제([ {target_project} ]) 관련 핵심 컨텍스트 ===\n{extracted_context}\n\n{sources_context}"



    if list_projects_only:

        system_prompt = (

            "당신은 IT 서비스 회사의 PMO 전문 어시스턴트입니다.\n"

            "### 과제 분류 규칙 (CRITICAL):\n"

            "1. **Level 2 대분류 전용**: [Project Hierarchy]에서 **대괄호 `[]`로 묶인 이름(Level 2)**만 추출하세요. (예: '[Line A]', '[Shared and Other]', '[Discontinued]')\n"

            "2. **하위 과제 금지**: 하위 세부 과제명(Level 3, 예: '(A-01) ...')은 **절대로** 독립된 과제로 추출하지 마세요. 소스 내용이 세부 과제에 관한 것이라도 반드시 그 상위의 [대분류]로 매핑해야 합니다.\n"

            "3. **[Discontinued] 포함**: 만약 소스 내용이 ProductN, ProductP, ProductM 등 Discontinued 대상 서비스에 관한 것이라면 반드시 '[Discontinued]' 과제명으로 분류하세요.\n"

            "4. **파일 시스템 안정성**: 과제명에 특수문자(`/`, `:`, `*`, `?`, `\"`, `<`, `>`, `|`)가 포함되어 있다면 언더바(`_`)로 대체하세요. 단, 대괄호 `[]`와 하이픈 `-`은 허용하되 가급적 언더바로 통일하는 것이 안전합니다.\n"

            "5. **[결과 형식]**: 반드시 다른 설명 없이 JSON 객체만 반환하세요. 만약 해당하는 과제가 없다면 빈 리스트를 반환하세요. JSON 외의 텍스트는 시스템 파싱을 방해합니다:\n"

            "{\n"

            "  \"projects\": [\n"

            "    { \"name\": \"[Assistant_B2C]\" },\n"

            "    { \"name\": \"[Shared and Other]\" },\n"

            "    { \"name\": \"[Fade_out]\" }\n"

            "  ]\n"

            "}"

        )

    elif params.get("extract_info_only"):

        max_tokens_budget = 8192

        is_retry = params.get("_retry", False)

        if is_retry:

            system_prompt = (

                "당신은 PMO 시스템입니다. [New Sources]를 분석하여 [Project Hierarchy]에 대괄호 `[...]`로 묶인 모든 과제별 최신 진행 현황 및 핵심 이슈를 텍스트로 요약하세요.\n\n"

                "### 결과 형식 (STRICT JSON) - 반드시 아래 키로만 반환하세요. desc 필드에 줄바꿈 문자(\\n), 탭(\\t) 등 특수문자를 절대 쓰지 마세요:\n"

                "{\n"

                "  \"extracted_data\": {\n"

                "    \"[예시 과제명 1]\": \"진행 텍스트 (상세 요약)\",\n"

                "    \"[예시 과제명 2]\": \"진행 텍스트 (상세 요약)\"\n"

                "  },\n"

                "  \"graph\": { \"nodes\": [], \"edges\": [] }\n"

                "}"

            )

        else:

            system_prompt = (

                "당신은 PMO 지식 그래프 및 핵심 정보 분석가 AI입니다. [New Sources]를 분석하여 [Project Hierarchy]에 대괄호 `[...]`로 둘러싸인 **프로젝트(과제)명** (예: [Line A])을 중심으로 지식 그래프를 구성하고 요약 정보를 추출하세요.\n\n"

                "### 그래프 구성 지침 (KNOWLEDGE GRAPH EXTRACTION):\n"

                "1. **노드(Nodes) 추출**: 다음 엔티티들을 식별하여 nodes 리스트를 구성하십시오.\n"
                "   - 담당자(Person), 부서/조직(Organization), 프로젝트/과제(Project), 시스템/서비스(System), 주요 이슈(Issue)\n"
                "2. **관계(Edges) 추출**: 엔티티 간의 관계를 파악하여 edges 리스트를 구성하십시오.\n"
                "   - 예: (Person) -> [담당한다] -> (Project), (Project) -> [발생했다] -> (Issue)\n"
                "3. JSON 응답의 `graph` 필드에 해당 노드와 엣지 정보를 포함시키세요.\n\n"
                "### 결과 형식 (STRICT JSON) - 반드시 아래 키로만 반환하세요. desc 필드에 줄바꿈 문자(\\n), 탭(\\t) 등 특수문자를 절대 쓰지 마세요:\n"
                "{\n"
                "  \"extracted_data\": {\n"
                "    \"[예시 과제명 1]\": \"해당 프로젝트와 관련된 원문 텍스트의 구체적인 요약 및 문맥 정보 (반드시 포함)\",\n"
                "    \"[예시 과제명 2]\": \"해당 프로젝트와 관련된 원문 텍스트의 구체적인 요약 및 문맥 정보\"\n"
                "  },\n"
                "  \"graph\": { \"nodes\": [], \"edges\": [] }\n"
                "}"
            )

    elif params.get("generate_history_only"):
        project_specific_instructions = (
            f"**[동적 하위 과제 추출 및 순회 규칙 (CRITICAL - 정보 손실 방지)]**:\n"
            f"1. 소스(Raw Text)를 세밀하게 분석하여 '{target_project}'에 해당하는 **모든 하위 카테고리, 단위 조직, 세부 과제들을 스스로 식별**하십시오.\n"
            f"2. 식별된 **모든 하위 영역을 하나도 빠짐없이 개별적으로 순회**하며 관련 내용을 추출해야 합니다. 문서의 중간이나 끝부분에 위치한 항목도 절대 생략하거나 임의로 압축하지 마십시오.\n"
            f"3. 내용은 중복을 배제하고 철저히 압축 요약하십시오. 각 하위 영역명(예: `- **[{target_project} - 세부과제명]**`)을 마크다운 볼드체 불릿으로 명시하고, 그 아래에 진행 상황이나 주요 이슈 등 핵심 내용만 1~3개의 간결한 불릿으로 요약하십시오. 사소한 대화나 불필요한 맥락은 과감히 생략해야 합니다.\n"
            f"4. 핵심적인 팩트(수치, 일정, 주요 의사결정)만 남기고, 길고 장황한 문장은 짧고 명확하게 줄이십시오.\n"
            f"5. **[필수 포함 항목 (Summary 보존)]**: 소스(Raw Text) 내용 중 'summary', '요약', '총평' 등으로 명시되어 요약된 섹션이나 문단이 있다면, 해당 내용은 누락 없이 반드시 결과에 반영하십시오.\n"
            f"※ 주의: '{target_project}'와 무관한 타 과제 관련 내용은 철저히 배제하십시오.\n"
            f"소스에 '{target_project}' 관련 내용이 전혀 없다면 `\"content\": \"\"`를 반환하십시오."
        )


        system_prompt = (

            f"당신은 IT 서비스 회사의 PMO 지식 아카이브 및 이력 작성자입니다.\n"

            f"분류명 **'{target_project}'**의 주간 진행 이력을 작성하는 것이 당신의 임무입니다.\n\n"

            "### 작성 형식 및 주차 분류 규칙 (CRITICAL):\n"

            "- **단일 주차 기록**: 해당 소스 날짜에 매핑되는 주차 헤더 `#### YYYY년 M월 W주차` 아래에 진행 이력을 작성하십시오.\n"

            f"- **엄격한 과제 범위**: 반드시 '{target_project}'에 속하는 하위 과제 관련 내용만 추출하십시오. 소스에 해당 내용이 전혀 없는 경우, 절대로 억지로 관련 없는 내용을 끌어다 쓰지 말고 `\"content\": \"\"` (빈 문자열)을 반환하십시오.\n"

            "- 미래 계획이나 마일스톤이 언급되어 있더라도, **절대 새로운 미래 주차 헤더를 따로 생성하지 마십시오**.\n"

            "- **스마트 병합(Smart Merge)**: [해당 주차의 기존 작성된 이력]이 제공된 경우, 기존 내용과 중복되지 않게 새로운 소스의 내용을 문맥에 맞게 자연스럽게 병합(Update)하여 완성된 전체 주차 내용을 반환하십시오.\n\n"

            "### 결과 형식 (STRICT JSON):\n"

            "{\n"

            "  \"content\": \"작성된 주차 마크다운 전체 내용 (해당 주차 헤더 포함. 내용이 없으면 빈 문자열)\"\n"

            "}"

        )



        final_file_path = f"wiki/{target_project}/{target_project}_history.md"
        existing_history = wiki_state.get(final_file_path, "")
        usage_accum = []



        import re



        def parse_md(md_text):

            sections = {}

            current_header = None

            current_lines = []

            for line in md_text.split('\n'):

                m = re.match(r'^\s*#+\s*\*?\*?\s*(20\d{2}년\s+\d{1,2}월\s+\d{1,2}주차)', line)

                if m:

                    if current_header:

                        sections[current_header] = '\n'.join(current_lines).strip()

                    current_header = '#### ' + m.group(1)

                    current_lines = []

                else:

                    if current_header is not None:

                        current_lines.append(line)

            if current_header:

                sections[current_header] = '\n'.join(current_lines).strip()

            return sections



        def serialize_md(sections_dict):

            def extract_date_key(h):

                m = re.search(r'(\d{4})년\s+(\d{1,2})월\s+(\d{1,2})주차', h)

                if m:

                    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))

                return (9999, 12, 5)

            sorted_headers = sorted(sections_dict.keys(), key=extract_date_key, reverse=True)

            result_md = ""

            for h in sorted_headers:

                result_md += f"{h}\n{sections_dict[h]}\n\n"

            return result_md.strip()



        for src in new_sources:

            text = src.get('text', '')

            if not text.strip():

                continue

            if len(text) > 40000:

                text = text[:40000] + "\n... [Content truncated due to length limits]"

            

            date_val = src.get('lastModified')

            if not date_val:

                m = re.search(r'\b(20\d{6})\b', src.get('title', ''))

                if m:

                    date_val = m.group(1)

            week_label = get_korean_week_label(date_val)

            

            existing_secs = parse_md(existing_history)

            existing_week_content = ""

            header_key = ""

            if week_label:

                header_key = f"#### {week_label}"

                existing_week_content = existing_secs.get(header_key, "")



            # NOTE: historically this stage always fed the FULL source text,
            # even though callers (wikiService.js) also pass extracted_context.
            # That parameter was silently ignored here. `scope_to_extracted`
            # opts into using the per-project compressed context instead, so
            # the two behaviours can be compared without changing the default
            # production path.
            stage3_text = text

            if params.get("scope_to_extracted") and extracted_context:

                stage3_text = extracted_context

            single_source_context = ""

            if week_label:

                single_source_context = f"--- NEW SOURCE: {src.get('title', 'Unknown')} (매핑 대상 주차: {week_label}) ---\n{stage3_text}\n\n"

            else:

                single_source_context = f"--- NEW SOURCE: {src.get('title', 'Unknown')} ---\n{stage3_text}\n\n"

                

            existing_context_str = ""

            if existing_week_content:

                existing_context_str = f"### [해당 주차의 기존 작성된 이력]\n{header_key}\n{existing_week_content}\n\n"



            user_content = (

                f"### [Project Hierarchy]\n{hierarchy_content}\n\n"

                f"{existing_context_str}"

                f"### [단일 소스 정보 (이번 호출에서 처리할 신규 데이터)]\n{single_source_context}\n\n"

                f"위 단일 소스 정보 1개를 분석하여 '{target_project}'에 해당하는 정보를 추출하고, 기존 이력이 있다면 자연스럽게 병합하여 `#### YYYY년 M월 W주차` 헤더와 함께 마크다운 형식으로 작성하십시오.\n"

                f"{project_specific_instructions}\n"

                "결과는 반드시 다른 설명 없이 오직 JSON만 반환하세요."

            )



            # --- Inline LLM call ---

            RETRYABLE_ERRORS = ("connection error", "timeout", "503", "502", "429")

            MAX_ATTEMPTS = 3

            response_text = None

            last_error_msg = None

            

            for attempt in range(MAX_ATTEMPTS):

                try:

                    response_text, _call_meta = generate_text(system_prompt, user_content, temperature=0.1, max_tokens=8192, return_meta=True)

                    usage_accum.append(_call_meta)

                    if isinstance(response_text, str) and (response_text.startswith("Error") or "null value" in response_text):

                        raise Exception(response_text)

                    break

                except Exception as e:

                    error_str = str(e)

                    is_retryable = any(k in error_str.lower() for k in RETRYABLE_ERRORS)

                    if attempt < MAX_ATTEMPTS - 1 and is_retryable:

                        time.sleep(3 * (attempt + 1))

                        continue

                    last_error_msg = error_str

                    break

                    

            if response_text:

                try:

                    parsed = robust_parse_json(response_text)

                    if "content" in parsed:

                        new_content = parsed["content"]

                        if not new_content or not new_content.strip():

                            print(f"    [INFO] No relevant data found in source: {src.get('title','?')} (no relevant data for {target_project})", file=sys.stderr)

                        else:

                            if header_key:

                                clean_content = re.sub(r'^\s*#+\s*\*?\*?\s*(20\d{2}년\s+\d{1,2}월\s+\d{1,2}주차)', '', new_content, flags=re.MULTILINE).strip()

                                existing_secs[header_key] = clean_content

                                existing_history = serialize_md(existing_secs)

                            else:

                                existing_history += f"\n\n{new_content}"

                except Exception as e:

                    print(f"    [WARN] JSON parse error for source {src.get('title','?')}: {e}", file=sys.stderr)

                    pass



        return json.dumps({"files_to_update": [{"path": final_file_path, "content": existing_history}], "_usage": usage_accum}, ensure_ascii=False)



    elif target_project and params.get("main_file_only"):

        # Main File Only Mode (summarized from history)

        history_content = ""

        for p, c in wiki_state.items():

            if p.lower().endswith("_history.md"):

                history_content = c

                break



        # Truncate history_content to prevent context window overflow (Keep only last 3 weeks)

        import re
        # Use lookahead to split by '#### 20XX' so we don't lose the header itself, and we don't accidentally split on sub-project headers like '#### [T deal]'
        sections = [s for s in re.split(r'(?m)^(?=####\s+20\d{2}년)', history_content) if s.strip()]
        if len(sections) > 3:
            # Keep the first chunk (if any frontmatter) and the 3 most recent weeks
            history_content = "".join(sections[:4])

        existing_main = ""

        for p, c in wiki_state.items():

            if p.lower().endswith(".md") and not p.lower().endswith("_history.md"):

                existing_main = c

                break



        # Production always uses the real current date. Evaluation harnesses
        # replaying a historical corpus long after the fact can pin this via
        # params["reference_date"] (YYYY-MM-DD), so the "most recent 2 weeks"
        # filter below is evaluated against a date contemporaneous with the
        # documents rather than against today's real date -- otherwise every
        # dashboard correctly reports "nothing recent" and Stage 4 output
        # collapses regardless of extraction quality.
        today_date = params.get("reference_date") or datetime.now().strftime("%Y-%m-%d")



        summary_rule = (
            "4. **데이터 전체 보존 (요약 금지)**: 해당 과제는 전체 실적을 집계하는 특수 과제이므로, `_history.md`에 존재하는 **모든 세부 과제(예: 광고, ProductN, T deal 등)**를 단 하나도 누락 없이 본문에 모두 언급해야 합니다. 임의로 특정 항목을 요약하거나 생략하지 마세요.\n"
        ) if "매출_리소스" in target_project else (
            "4. **극강의 요약 (Truncation 방지)**: 대시보드 파일은 경영진 보고용이므로 내용이 길면 안 됩니다. 각 세부 과제별 진행 현황을 반드시 2~3줄 이내로 극도로 압축하고, 전체 출력 길이를 엄격히 제한하십시오.\n"
        )

        system_prompt = (

            f"당신은 IT 서비스 회사의 PMO 위키 대시보드 작성자입니다.\n"

            f"대분류 과제 **'{target_project}'**의 메인 대시보드 파일을 작성하는 것이 당신의 임무입니다.\n\n"

            "### 입력 데이터\n"

            "입력으로 제공되는 `_history.md`는 이미 1차 정리된 이력 아카이브입니다. "

            "이 내용을 에디팅하여 대시보드용 메인 파일을 작성하세요.\n\n"

            "### 작성 규칙\n"

            f"**[오늘 날짜: {today_date}]**\n"

            "1. **최신 2주차 필터링**: `_history.md`에서 오늘 기준 **최근 14일 이내**의 주차 데이터만 표시. "

            "14일 이전 데이터는 `_history.md`에 보존되므로 메인 파일에 포함하지 마세요.\n"

            "2. **배타적 분류**: 이 과제에 속하지 않는 다른 대분류 정보는 포함하지 마세요.\n"

            "3. **이슈 판단**: 최근 2주 데이터에서 보고된 현활 이슈(블로커/리스크/의사결정 대기)만 표시. "

            "14일 이전에만 있었던 이슈는 반드시 삭제.\n"

            f"{summary_rule}"

            "5. **배타적 분류**: 이 과제에 속하지 않는 다른 대분류 정보는 포함하지 마세요.\n\n"

            "### 이슈 선별 기준\n"

            "✅ 블로커 / ✅ 일정 지연 리스크 / ✅ 의사결정 대기 / ✅ 자원 제약 / ✅ 외부 의존성 이슈\n"

            "❌ 단순 진행 현황 / ❌ 완료된 작업 / ❌ 위험 없는 예정대로 진행 중\n\n"

            "### 위키 페이지 구성 (STRICT STRUCTURE)\n"

            "1. **## 과제 종합 현황 (Status)**\n"

            "   - 첫 줄: `- 과제 상태: [On-track/Warning/Blocked] -- (판정 이유 2~3개)`\n"

            "   - **### 최근 현황 (2주 이내)**: `#### YYYY년 M월 W주차` 소제목으로 구분, "

            "세부 과제별 불릿(-). `[(코드) 과제명]` + 진행 내용 + 수치/결과 명시.\n"

            "2. **## 상세 이슈 내역 (Issues)**\n"

            "   - `> [!IMPORTANT]` 콜아웃 블록: 핵심 요약 (3~5개 불릿)\n"

            "   - `#### [이슈명] -- Blocked/Warning/해소`\n"

            "   - `- **배경**`, `- **현재 상태**`, `- **영향**`, `- **필요 액션**` 4가지 반드시 포함\n"

            "   - 이슈없으면 '최근 식별된 블로커 없음' 한 줄\n"

            "3. **## 향후 계획 (Next Steps)**: 번호 리스트, 시점 포함.\n\n"

            "### 결과 형식 (STRICT JSON -- 메인 파일 1개만):\n"

            "{\n"

            "  \"files_to_update\": [\n"

            "    {\"path\": \"wiki/" + target_project + "/" + target_project + ".md\", \"content\": \"작성된 마크다운 전체 내용\"}\n"

            "  ]\n"

            "}"

        )

        user_content = (

            f"### [이력 아카이브 (`_history.md`) -- 입력 데이터]\n{history_content}\n\n"

            f"### [기존 메인 파일 -- 스테일 데이터 제거 참고용]\n{existing_main}\n\n"

            "위 이력 파일에서 최근 14일 이내 주차의 데이터만 추출하여 메인 대시보드 파일을 작성하세요.\n"

            "반드시 다른 설명 없이 오직 JSON만 반환하세요."

        )

    elif params.get("remap_request"):

        remap_message = params.get("remap_message", "")

        graph_data = params.get("graph_data", {})

        graph_json = json.dumps(graph_data, ensure_ascii=False)



        system_prompt = (

            "당신은 IT 서비스 회사의 PMO 지식 위키 관리자 AI입니다.\n"

            "사용자가 '(매핑 수정)' 요청을 보냈습니다. 현재 Graph 데이터와 Wiki 파일들을 분석하여 "

            "잘못 매핑된 내용을 올바른 프로젝트로 이동시키세요.\n\n"

            "### 처리 방식:\n"

            "1. **이동 대상 식별**: 사용자 요청에서 키워드(예: 'smart glass'), SubTask ID(예: '(A-10)'), "

            "   또는 프로젝트명(예: '[Line D]')을 파악하여 graph의 nodes와 edges, "

            "   wiki MD 파일에서 관련 내용을 모두 식별하세요.\n"

            "2. **이동 계획 수립**: fromProject(현재 프로젝트)와 toProject(이동할 프로젝트)를 확정하세요.\n"

            "3. **Graph 수정**: 이동 대상 노드들의 'parent' 값과 BelongsTo 엣지의 'target'을 "

            "   toProject로 변경하세요. 키워드 기반 요청의 경우 관련 SubTask 노드가 없으면 새로 생성하세요.\n"

            "4. **MD 파일 수정**: \n"

            "   - fromProject의 MD에서 이동 대상 섹션을 제거한 새 내용을 작성하세요.\n"

            "   - toProject의 MD에 이동된 내용을 추가한 새 내용을 작성하세요.\n"

            "   - 각 MD 파일의 '과제 상태' 및 '최근 현황' 섹션을 내용 변화에 맞게 업데이트하세요.\n\n"

            "### 중요 규칙:\n"

            "- MD 파일 경로 형식: `wiki/[프로젝트명]/[프로젝트명].md` (예: `wiki/[Line A]/[Line A].md`)\n"

            "- 기존 MD 내용을 최대한 보존하되, 이동 대상 섹션만 변경하세요.\n"

            "- graph의 nodes/edges는 전체를 반환하되 수정된 부분만 변경하세요.\n"

            "- 모든 desc 필드는 반드시 한 줄 텍스트(줄바꿈 없음)여야 합니다.\n\n"

            "### 결과 형식 (STRICT JSON):\n"

            "{\n"

            "  \"remap_summary\": \"수정 내용 요약 (사용자에게 보여줄 한국어 메시지)\",\n"

            "  \"moved_nodes\": [\n"

            "    {\"node_id\": \"노드ID\", \"from\": \"[기존프로젝트]\", \"to\": \"[새프로젝트]\"}\n"

            "  ],\n"

            "  \"graph\": {\n"

            "    \"nodes\": [...전체 노드 배열, 수정된 parent 포함...],\n"

            "    \"edges\": [...전체 엣지 배열, 수정된 target 포함...]\n"

            "  },\n"

            "  \"files_to_update\": [\n"

            "    {\"path\": \"wiki/[fromProject]/[fromProject].md\", \"content\": \"수정된 마크다운 전체 내용\"},\n"

            "    {\"path\": \"wiki/[toProject]/[toProject].md\", \"content\": \"수정된 마크다운 전체 내용\"}\n"

            "  ]\n"

            "}"

        )

        user_content = (

            f"### [사용자 매핑 수정 요청]\n{remap_message}\n\n"

            f"### [현재 Graph 데이터]\n{graph_json}\n\n"

            f"### [현재 Wiki 파일 내용]\n{wiki_context}\n\n"

            f"### [Project Hierarchy]\n{hierarchy_content}\n\n"

            "위 정보를 바탕으로 매핑 수정을 수행하고, 반드시 다른 설명 없이 오직 JSON만 반환하세요."

        )



    elif params.get("csv_resource"):

        csv_table = params.get("csv_table", "")

        project_column = params.get("project_column", "")

        data_type_hint = params.get("data_type_hint", "예산/리소스")



        system_prompt = (
            "당신은 PMO 데이터 애널리스트 AI입니다.\n"
            f"입력된 데이터(CSV/위키 등)는 **{data_type_hint}** 데이터입니다.\n"
            "이 데이터를 [Project Hierarchy]의 대분류 과제별로 분류하고, 심층 분석하여 "
            "각 과제에 대한 **'📊 예산 및 리소스 분석' 섹션 내용만** 생성하세요.\n\n"
            "### 핵심 규칙:\n"
            "1. **과제 매핑**: 데이터의 과제/그룹 정보를 [Project Hierarchy]의 대분류 이름과 매핑하세요.\n"
            "   - 데이터가 없는 대분류는 결과에 포함하지 마세요.\n"
            "2. **섹션 형식**: 단순 표(Table) 구성을 절대 금지하며, 데이터를 분석하여 아래 구조의 불릿 형태 마크다운을 작성하세요:\n"
            "   - `## 📊 예산 및 리소스 분석`으로 시작\n"
            "   - `> [!NOTE]\\n> 데이터 기준일: YYYY-MM`\n"
            "   - `### 주요 현황`: 매출, 예산, 인력의 전월 대비 증감, 전체 예산 대비 집행률 등 분석 내용 (수치 포함)\n"
            "   - `### 주요 이슈`: 예산 초과, 리소스 부족, 매출 하락 등 위험 요소 또는 특이사항 식별\n"
            "3. **통찰력**: 단순 수치 나열이 아닌, 데이터가 의미하는 바(insight)를 분석하여 불릿 형태로 서술하세요.\n\n"
            "### 결과 형식 (STRICT JSON) — 섹션 내용만, 전체 MD 파일이 아님:\n"
            "{\n"
            "  \"project_sections\": [\n"
            "    {\n"
            "      \"project\": \"[Line A]\",\n"
            "      \"section\": \"## 📊 예산 및 리소스 분석\\n> [!NOTE]\\n> 데이터 기준일: 2026-05\\n### 주요 현황\\n- **매출 성장**: 전월 대비 매출이 15% 상승하여 120억 원 달성\\n- **인력 증원**: 신규 기능 개발을 위해 투입 인력이 45명에서 50명으로 증가\\n### 주요 이슈\\n- **CapEx 예산 소진 속도**: 상반기 CapEx 예산 150억 중 이미 130억(86%)이 집행되어 하반기 예산 부족 리스크 존재\"\n"
            "    },\n"
            "    {\n"
            "      \"project\": \"[Line B]\",\n"
            "      \"section\": \"## 📊 예산 및 리소스 분석\\n...\"\n"
            "    }\n"
            "  ]\n"
            "}"

        )

        user_content = (

            f"### [Project Hierarchy]\n{hierarchy_content}\n\n"

            f"### [입력 데이터 (표 또는 텍스트)]\n"

            f"프로젝트 구분 컬럼: {project_column or '자동 감지'}\n\n"

            f"{csv_table}\n\n"

            "각 대분류 과제에 해당하는 데이터만 추출하여 섹션 내용을 작성하세요. "

            "반드시 다른 설명 없이 오직 JSON만 반환하세요."

        )



    elif params.get("csv_global_summary"):

        import csv
        import io
        raw_csv = params.get("csv_table", "")
        raw_csv = raw_csv.replace("(추정)", "")
        
        # Clean the CSV using Python's csv module to remove completely empty rows/columns
        cleaned_rows = []
        try:
            reader = csv.reader(io.StringIO(raw_csv.strip()))
            rows = list(reader)
            
            # Find the header rows
            top_header_idx = -1
            bottom_header_idx = -1
            for i, row in enumerate(rows):
                if "1월" in row and "2월" in row:
                    top_header_idx = i
                    if i + 1 < len(rows):
                        bottom_header_idx = i + 1
                    break
            
            if top_header_idx != -1 and bottom_header_idx != -1:
                # Forward fill top headers
                top_headers = []
                current_top = ""
                for cell in rows[top_header_idx]:
                    if cell.strip():
                        current_top = cell.strip()
                    top_headers.append(current_top)
                
                bottom_headers = [cell.strip() for cell in rows[bottom_header_idx]]
                
                # Combine headers
                combined_headers = []
                for t, b in zip(top_headers, bottom_headers):
                    if t and b:
                        if b.startswith("월"):
                            combined_headers.append(f"{t} {b}")
                        else:
                            combined_headers.append(b) # e.g., YoY, MoM
                    elif b:
                        combined_headers.append(b)
                    elif t:
                        combined_headers.append(t)
                    else:
                        combined_headers.append("-")
                
                # Format data rows
                last_classifications = ["", "", ""] # For forward-filling merged cells in up to 3 columns
                for i in range(bottom_header_idx + 1, len(rows)):
                    # 1. Forward-fill empty cells in the first 3 columns (handling Excel merged cells)
                    for j in range(3):
                        if j < len(rows[i]):
                            val = rows[i][j].strip()
                            if val:
                                last_classifications[j] = val
                            else:
                                rows[i][j] = last_classifications[j]

                    row = [cell.strip() if cell.strip() else "-" for cell in rows[i]]
                    
                    # 2. Check if row has any actual data (ignoring the first few classification columns)
                    has_data = any(c != "-" for c in row[1:]) 
                    if has_data:
                        # 3. Combine non-numeric left-most columns to form a composite item name
                        item_parts = []
                        for j in range(3):
                            if j < len(row) and row[j] != "-":
                                # Heuristic: if it looks like a number, it's probably not a classification
                                if not row[j].replace(",", "").replace(".", "").isdigit() and row[j] not in item_parts:
                                    item_parts.append(row[j])
                        
                        item_name = " - ".join(item_parts) if item_parts else "항목"
                        
                        cleaned_rows.append(f"\n[{item_name}]")
                        for j in range(len(row)):
                            if j < len(combined_headers) and combined_headers[j] != "-" and row[j] != "-":
                                # Don't repeat the exact strings that are already in the item_name
                                if row[j] not in item_parts and combined_headers[j] not in item_parts:
                                    cleaned_rows.append(f"- {combined_headers[j]}: {row[j]}")
                csv_table = "\n".join(cleaned_rows)
            else:
                for row in rows:
                    cleaned_row = [cell.strip() if cell.strip() else "-" for cell in row]
                    if any(c != "-" for c in cleaned_row):
                        cleaned_rows.append(" | ".join(cleaned_row))
                csv_table = "\n".join(cleaned_rows)
        except Exception:
            csv_table = raw_csv # Fallback

        with open("debug_csv_table.txt", "w", encoding="utf-8") as f:
            f.write(csv_table)

        data_type_hint = params.get("data_type_hint", "매출/예산/리소스")

        target_project_name = params.get("target_project_name", "[Finance]")

        # Strip brackets for the filename path

        target_project_clean = target_project_name.strip("[]")



        system_prompt = (
            "당신은 PMO 데이터 애널리스트 AI입니다.\n"
            f"입력된 데이터(CSV/위키 등)는 **{data_type_hint}** 데이터입니다.\n"
            f"이 데이터를 전체 관점에서 종합적으로 심층 분석하여 '{target_project_name}' 과제의 상세 이력(History) 업데이트용 콘텐츠를 작성하세요.\n\n"
            "### 데이터 처리 핵심 규칙:\n"
            "1. **테이블(표) 변환 금지**: 제공된 원본 데이터(CSV)는 가로 컬럼이 매우 길어 마크다운 표(Table)로 변환 시 렌더링이 깨집니다. **절대 마크다운 표(|---|---|)를 사용하지 마세요.**\n"
            "2. **세로형 리스트 정리 및 데이터 100% 보존 (가장 중요)**: 원본 데이터에 있는 **모든 행(Row)과 하위 항목들**을 단 하나도 누락하지 말고 모두 세로형 리스트로 정리하세요. 절대 예시 텍스트를 그대로 베끼면 안 되며, 오직 원본 CSV에서 식별한 항목명만 작성하세요.\n"
            "3. **단위(Unit)의 정확한 표기 및 소수점 유지**: 숫자를 기재할 때는 원본에 명시된 단위와 **소수점(예: 54.5, 13.5 등)을 절대 반올림하거나 버리지 말고 원본 그대로** 적으세요. 불확실하면 설명 문구(예: '연간 목표는 OOO억으로...')를 참고해 추론하고, 그래도 불확실하면 '(단위 확인 필요)'라고 적으세요.\n"
            "4. **수치 조작 및 환각 절대 금지 및 원본 데이터 절대 준수**: 원본 데이터에 없는 가짜 숫자를 임의로 지어내지 마세요. 단, 원본 데이터에 특정 월(예: 8월)의 실적이 조금이라도 기재되어 있다면, 헤더의 기준월(예: ~7월)이나 현재 날짜와 무관하게 **원본에 있는 숫자는 무조건 모두 추출**해야 합니다. 원본 셀이 실제로 비어있을 때만 '-'로 처리하세요.\n"
            "5. **월(Month) 정보 결합 필수 (매우 중요)**: 원본 데이터가 '1월', '2월' 상단 헤더 아래에 '월 목표', '월 실적'이 반복되는 이중 헤더 구조인 경우, 각 데이터가 몇 월에 해당하는지 열(Column) 순서를 추적하여 반드시 '1월 목표', '1월 실적', '8월 실적(추정)'과 같이 월 정보를 명확히 결합해야 합니다. 단순히 '월 실적 13.5'라고 기재하면 사용자가 몇 월인지 알 수 없어 심각한 오류가 발생합니다. **모든 월 데이터 앞에 반드시 'N월'을 붙이세요.**\n"
            "6. **현황 요약**: 세로형 데이터 정리 하단에는 데이터 전반에 대한 주요 현황과 리스크/특이사항을 수치와 함께 도출하세요. (예산 미달은 긍정적 의미이므로 이슈로 간주 금지)\n"
            "7. **데이터 누락 절대 금지 및 0 값 표기 강제 (매우 중요)**: LLM이 자의적으로 값이 '0'이거나 '0.0%'라고 해서 해당 월의 목표/실적을 누락하는 현상이 발생하고 있습니다. 값이 '0'인 것은 데이터가 없는 것이 아니라 '실적이 0'이라는 명백한 팩트입니다. 따라서 원본 텍스트에 '6월 월 목표: 36', '6월 월 실적: 0'처럼 값이 0으로라도 기재되어 있다면 **절대로 누락하지 말고 반드시 '6월 월 실적: 0'이라고 그대로 기재하십시오.** 이를 위반할 경우 시스템에 심각한 오류가 발생합니다.\n"
            "8. 아래 표준 형식을 반드시 준수하세요:\n\n"
            "### 📊 전체 데이터 현황\n"
            "#### [원본에서 찾은 대분류 명칭]\n"
            "- **[원본 소분류 명칭 (예: ProductN 매출, T deal 매출 등)]**: [여기에 원본에 존재하는 항목 나열. 예: '24년 실적 OOO / 연간목표 OOO / 1월 목표 OOO / 1월 실적 OOO / 2월 목표 OOO / 2월 실적 OOO]\n"
            "- **[원본 소분류 명칭 2]**: [원본에 있는 항목만 나열]\n\n"
            "### 주요 현황 및 이슈\n"
            "- **주요 현황**: [수치를 포함한 분석 내용]\n"
            "- **주요 이슈**: [리스크 식별]\n\n"
            "### 결과 형식 (STRICT JSON) — 새로 추가할 이력 내용만 반환:\n"
            "{\n"
            "  \"new_history_content\": \"### 📊 전체 데이터 현황\\n#### [원본에서 찾은 대분류 명칭]\\n- **[원본 소분류 1]**: [여기에 원본에 존재하는 실적만 나열. (값이 0이어도 모두 기재할 것) 예: 연간목표 OOO억 / 4월 실적 OO억 / 5월 실적 OO억]\\n- **[원본 소분류 2]**: [원본에 있는 항목만 나열]\\n\\n#### [원본에서 찾은 대분류 2 명칭]\\n- **[원본 소분류 3]**: ...\\n(원본에 있는 모든 데이터를 끝까지 작성할 것)\\n\\n### 주요 현황 및 이슈\\n- **주요 현황**: [분석 내용]...\\n- **주요 이슈**: [이슈 내용]...\"\n"
            "}"
        )
        
        user_content = (

            f"### [Current Wiki State]\n"

            f"아래는 기존 '{target_project_name}' 마크다운 파일의 현재 내용입니다 (없을 경우 비어 있음):\n"

            f"{wiki_context}\n\n"

            f"### [입력 데이터 (표 또는 텍스트)]\n\n"

            f"{csv_table}\n\n"

            f"위 데이터를 분석하여 기존 내용을 **최신화(업데이트 및 추가)** 하세요.\n"

            f"기존 내용을 완전히 지우지 말고, 새로 발견된 현황과 이슈를 기존 내용에 병합하여 전체 마크다운 파일을 재작성하세요.\n"

            "반드시 다른 설명 없이 오직 JSON만 반환하세요."

        )



    else:

        system_prompt = (

            "당신은 IT 서비스 회사의 PMO 지식 위키 관리자 AI입니다.\n"

            "현재 위키의 과제별 구조를 바탕으로 `index.md`와 `log.md`를 업데이트하세요.\n\n"

            "### 지침:\n"

            "1. **과제별 링크**: 최신 Weekly 섹션에서 **과제 단위**(`wiki/과제명/과제명.md`)로 링크를 생성하세요.\n"

            "2. **계층 구조 유지**: [Project Hierarchy]의 구조를 보여주되, 실제 파일 링크는 생성된 과제 파일로 연결하세요.\n"

            "결과는 반드시 JSON 형식으로 반환하세요: {\"files_to_update\": [{\"path\": \"wiki/index.md\", \"content\": \"...\"}, ...]}"

        )

    if list_projects_only or params.get("extract_info_only"):

        user_content = f"### [Project Hierarchy]\n{hierarchy_content}\n\n### [New Sources]\n{sources_context}\n\n결과는 반드시 다른 설명 없이 오직 JSON만 반환하세요."

    elif not params.get("remap_request") and not params.get("csv_resource") and not params.get("csv_global_summary") and not params.get("generate_history_only") and not params.get("main_file_only"):

        final_sources = params.get("extracted_context", sources_context)

        user_content = f"### [Project Hierarchy]\n{hierarchy_content}\n\n### [Wiki Guidelines]\n{guidelines_content}\n\n### [이슈 판단 기준]\n{issue_criteria_content}\n\n### [Current Wiki State]\n{wiki_context}\n\n### [Information for Update]\n{final_sources}\n\n결과는 반드시 다른 설명 없이 오직 JSON만 반환하세요."



    response_text = None

    last_error_msg = None

    

    # Retry conditions: transient errors that are worth retrying

    RETRYABLE_ERRORS = (

        "null value for 'choices'",

        "connection error",

        "connectionerror",

        "timeout",

        "timed out",

        "remotedisconnected",

        "connection reset",

        "broken pipe",

        "temporarily unavailable",

        "service unavailable",

        "503",

        "502",

        "429",  # rate limit

    )

    

    MAX_ATTEMPTS = 3

    _call_meta = None

    for attempt in range(MAX_ATTEMPTS):

        try:

            response_text, _call_meta = generate_text(

                system_prompt=system_prompt,

                user_content=user_content,

                temperature=0.1,

                max_tokens=8192,

                return_meta=True

            )



            # If generate_text returned an error string directly

            if isinstance(response_text, str) and (response_text.startswith("Error calling LLM API") or response_text.startswith("Error:") or "null value for 'choices'" in response_text):

                raise Exception(response_text)



            break # Success

            

        except Exception as e:

            error_str = str(e)

            error_lower = error_str.lower()

            last_error_msg = error_str

            

            is_retryable = any(keyword in error_lower for keyword in RETRYABLE_ERRORS)

            is_length_issue = (

                "length" in error_lower

                or "max token" in error_lower

                or "token limit" in error_lower

                or "exceed" in error_lower

                or "generation exceeded" in error_lower

                or "too large" in error_lower

                or "too long" in error_lower

            )

            

            if attempt < MAX_ATTEMPTS - 1 and (is_retryable or is_length_issue):

                wait_secs = 3 * (attempt + 1)  # 3s, 6s backoff

                print(f"[RETRY] Attempt {attempt + 1} failed ({error_str[:80]}). Retrying in {wait_secs}s...", file=sys.stderr)

                

                # For length issues, truncate content on retry

                if is_length_issue:

                    user_content = user_content[:len(user_content)//2] + "\n... [Content heavily truncated for retry due to API limits/filters]"

                

                # For extract_info_only length issues, also switch to simplified prompt

                if is_length_issue and params.get("extract_info_only") and not params.get("_retry"):

                    params["_retry"] = True

                

                time.sleep(wait_secs)

                continue

            

            # Non-retryable error or out of retries

            print(f"[ERROR] Failed after {attempt + 1} attempt(s): {error_str[:200]}", file=sys.stderr)

            break



    if response_text is None or (isinstance(response_text, str) and (

            response_text.startswith("Error calling") or

            response_text.startswith("Error:") or

            "null value for 'choices'" in response_text)):

        return json.dumps({"error": last_error_msg or response_text}, ensure_ascii=False)



    try:

        parsed = robust_parse_json(response_text)

        if params.get("extract_info_only"):
            if "extracted_data" in parsed:
                parsed["extracted_data"] = _remap_extracted_data(parsed["extracted_data"], hierarchy_content)
            if "graph" in parsed:
                parsed["graph"] = _clean_graph_projects(parsed["graph"], hierarchy_content)

        if _call_meta is not None:
            parsed["_usage"] = [_call_meta]

        return json.dumps(parsed, ensure_ascii=False)

    except ValueError as e:

        return json.dumps({"error": str(e), "raw": response_text[:2000]}, ensure_ascii=False)

    except Exception as e:

        return json.dumps({"error": str(e)}, ensure_ascii=False)



if __name__ == "__main__":

    try:

        input_data = sys.stdin.read()

        params = json.loads(input_data)

        

        new_sources = params.get("sources", [])

        wiki_state = params.get("wiki_state", {})

        target_project = params.get("target_project")

        list_projects_only = params.get("list_projects_only", False)

        

        # Remove explicit arguments from params to avoid 'multiple values' error when unpacking

        call_params = params.copy()

        for key in ["sources", "wiki_state", "target_project", "list_projects_only"]:

            call_params.pop(key, None)

            

        result = manage_wiki(new_sources, wiki_state, target_project, list_projects_only, **call_params)

        print(result)

        

    except Exception as e:

        print(json.dumps({"error": str(e)}))

        sys.exit(1)

