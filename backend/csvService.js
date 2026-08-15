const fs = require('fs');
const path = require('path');
const { parse } = require('csv-parse/sync');

// Keywords that indicate budget/resource CSV data
const BUDGET_KEYWORDS = ['opex', 'capex', '예산', '경영계획', '승인', '실적', '집행', '비용', '투입', '인력', 'fte', '공수', '인건비', '계획', '실행', '예실', '매출', 'revenue'];
const PROJECT_COL_KEYWORDS = ['과제', '프로젝트', 'project', '그룹', 'group', '대분류', '소분류', '분류'];

/**
 * Detects whether CSV column headers suggest budget or resource data.
 */
function isBudgetOrResourceCSV(headers) {
    const lowerHeaders = headers.map(h => h.toLowerCase());
    return lowerHeaders.some(h => BUDGET_KEYWORDS.some(kw => h.includes(kw)));
}

/**
 * Finds the column most likely to represent the project/group name.
 */
function findProjectColumn(headers) {
    for (const h of headers) {
        if (PROJECT_COL_KEYWORDS.some(kw => h.toLowerCase().includes(kw))) {
            return h;
        }
    }
    return null;
}

/**
 * Converts an array of record objects to a Markdown table string.
 * Preserves tabular structure for LLM comprehension.
 */
function toMarkdownTable(records, headers) {
    if (!records.length) return '';
    const header = '| ' + headers.join(' | ') + ' |';
    const separator = '| ' + headers.map(() => '---').join(' | ') + ' |';
    const rows = records.map(r =>
        '| ' + headers.map(h => String(r[h] ?? '').replace(/\|/g, '\\|')).join(' | ') + ' |'
    );
    return [header, separator, ...rows].join('\n');
}

/**
 * Parses a CSV file and returns:
 *  - text: Markdown table representation (preserves structure)
 *  - snippet: first 200 chars preview
 *  - isResourceData: true if budget/resource CSV detected
 *  - projectColumn: name of the column that identifies the project
 *  - headers: list of column names
 *  - records: parsed row objects (for downstream grouping by project)
 *
 * @param {string} filePath - Path to the uploaded CSV file.
 * @param {string} originalFileName - Original name of the uploaded CSV file.
 */
async function parseCSV(filePath, originalFileName = '') {
    return new Promise((resolve, reject) => {
        try {
            const fileName = (originalFileName || path.basename(filePath)).toLowerCase();
            const fileContent = fs.readFileSync(filePath, 'utf-8');
            const records = parse(fileContent, {
                columns: true,
                skip_empty_lines: true,
                trim: true
            });

            // 파일명(fileName)에서도 리소스/예산 관련 키워드를 최우선으로 검사합니다.
            const hasKeywordInFilename = BUDGET_KEYWORDS.some(kw => fileName.includes(kw));

            if (!records.length) {
                return resolve({ text: '(빈 CSV 파일)', snippet: '(빈 CSV 파일)', isResourceData: true });
            }

            const headers = Object.keys(records[0]);
            const isResourceData = true;
            
            const projectColumn = findProjectColumn(headers);

            // Build a Markdown table — preserves structure much better than "Row N: k=v" format
            const mdTable = toMarkdownTable(records, headers);

            // Prefix with context hint so LLM knows what it's looking at
            const contextHint = isResourceData
                ? `[CSV 데이터 유형: 예산/리소스 현황]\n[프로젝트 구분 컬럼: ${projectColumn || '자동 감지 필요'}]\n\n`
                : `[CSV 데이터]\n\n`;

            const text = contextHint + mdTable;
            const snippet = text.substring(0, 200) + (text.length > 200 ? '...' : '');

            resolve({
                text,
                snippet,
                isResourceData,
                projectColumn,
                headers,
                records,  // raw records for wikiService to group by project
                rawText: fileContent // Original raw CSV content
            });
        } catch (error) {
            console.error('Error parsing CSV:', error);
            reject(new Error('Failed to parse CSV file'));
        }
    });
}

module.exports = {
    parseCSV,
    isBudgetOrResourceCSV,
    findProjectColumn,
    toMarkdownTable
};
