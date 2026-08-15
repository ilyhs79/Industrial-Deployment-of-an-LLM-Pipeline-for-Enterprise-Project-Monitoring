const fs = require('fs').promises;
const fs_sync = require('fs');
const path = require('path');
const { spawn } = require('child_process');

const RAW_DIR = path.join(__dirname, 'raw');
const WIKI_DIR = path.join(__dirname, 'wiki');
const GRAPH_DATA_PATH = path.join(__dirname, 'graph_data.json');

/**
 * Saves a new source content to the raw directory.
 */
async function saveToRaw(title, content) {
    await fs.mkdir(RAW_DIR, { recursive: true });
    // Use a safe filename
    const safeTitle = title.replace(/[^a-z0-9]/gi, '_').substring(0, 50);
    const fileName = `${safeTitle}_${Date.now()}.txt`;
    const filePath = path.join(RAW_DIR, fileName);
    
    // Add title to the content
    const fullContent = `문서 제목: ${title}\n\n${content}`;
    await fs.writeFile(filePath, fullContent, 'utf8');
    return fileName;
}

/**
 * Returns a list of files in the raw directory.
 */
async function getRawFiles() {
    if (!fs_sync.existsSync(RAW_DIR)) return [];
    const files = await fs.readdir(RAW_DIR);
    const rawFiles = [];
    for (const file of files) {
        if (file.endsWith('.txt')) {
            const filePath = path.join(RAW_DIR, file);
            const content = await fs.readFile(filePath, 'utf8');
            const stat = await fs.stat(filePath);
            
            let lastModified = stat.mtime.toISOString().substring(0, 10);
            // Try to extract YYYYMMDD or YYYY-MM-DD from filename
            const matchYYYYMMDD = file.match(/(20\d{2})(\d{2})(\d{2})/);
            const matchHyphen = file.match(/(20\d{2}-\d{2}-\d{2})/);
            if (matchHyphen) {
                lastModified = matchHyphen[1];
            } else if (matchYYYYMMDD) {
                lastModified = `${matchYYYYMMDD[1]}-${matchYYYYMMDD[2]}-${matchYYYYMMDD[3]}`;
            }

            rawFiles.push({
                title: file.replace('.txt', ''),
                snippet: content.substring(0, 100).replace(/\n/g, ' ') + '...',
                url: `raw://${file}`,
                text: content,
                lastModified: lastModified
            });
        }
    }
    return rawFiles;
}

/**
 * Scans the wiki directory and returns the state (file paths and contents).
 */
async function getWikiState() {
    const state = {};
    
    async function walk(dir) {
        const files = await fs.readdir(dir);
        for (const file of files) {
            const fullPath = path.join(dir, file);
            const stat = await fs.stat(fullPath);
            if (stat.isDirectory()) {
                await walk(fullPath);
            } else if (file.endsWith('.md')) {
                const relativePath = path.relative(WIKI_DIR, fullPath);
                const content = await fs.readFile(fullPath, 'utf8');
                state[relativePath] = content;
            }
        }
    }

    try {
        if (!fs_sync.existsSync(WIKI_DIR)) {
            await fs.mkdir(WIKI_DIR, { recursive: true });
        }
        await walk(WIKI_DIR);
        return state;
    } catch (error) {
        console.error('Error reading wiki state:', error);
        return {};
    }
}

/**
 * Main function to handle ingestion.
 */
/**
 * Merges new graph extraction result into existing graph_data.json.
 * Preserves nodes/edges/extracted_data for projects NOT present in newResult,
 * so that ingesting only one project doesn't wipe out others.
 */
async function mergeGraphData(newResult) {
    let existing = { extracted_data: {}, graph: { nodes: [], edges: [] } };

    if (fs_sync.existsSync(GRAPH_DATA_PATH)) {
        try {
            const raw = await fs.readFile(GRAPH_DATA_PATH, 'utf8');
            existing = JSON.parse(raw);
        } catch (e) {
            console.warn('[mergeGraphData] Could not parse existing graph_data.json, starting fresh.');
        }
    }

    const newExtracted = newResult.extracted_data || {};
    const newNodes = (newResult.graph && newResult.graph.nodes) || [];
    const newEdges = (newResult.graph && newResult.graph.edges) || [];

    // --- Merge extracted_data (project-level summaries) ---
    const mergedExtracted = { ...existing.extracted_data, ...newExtracted };

    // Determine which Project node IDs are being updated by this ingest
    const updatedProjectIds = new Set(
        newNodes.filter(n => n.type === 'Project').map(n => n.id)
    );

    // --- Merge nodes: keep old nodes for projects NOT in this ingest, replace/add for updated projects ---
    const oldNodes = (existing.graph && existing.graph.nodes) || [];
    // Remove old nodes that belong to an updated project (they'll be replaced)
    const retainedOldNodes = oldNodes.filter(n => {
        if (updatedProjectIds.has(n.id)) return false; // Project node itself is replaced
        if (n.parent && updatedProjectIds.has(n.parent)) return false; // SubTask of updated project
        return true;
    });
    // Also remove old non-Project, non-SubTask nodes (Tech/Issue/Partner) that are re-extracted
    const newNonProjectIds = new Set(newNodes.filter(n => n.type !== 'Project' && n.type !== 'SubTask').map(n => n.id));
    const finalOldNodes = retainedOldNodes.filter(n => !newNonProjectIds.has(n.id));
    const mergedNodes = [...finalOldNodes, ...newNodes];

    // --- Merge edges: remove old edges that touch updated projects, add new ones ---
    const oldEdges = (existing.graph && existing.graph.edges) || [];
    const updatedNodeIds = new Set(newNodes.map(n => n.id));
    const retainedOldEdges = oldEdges.filter(e =>
        !updatedNodeIds.has(e.source) && !updatedNodeIds.has(e.target)
    );
    const mergedEdges = [...retainedOldEdges, ...newEdges];

    return {
        extracted_data: mergedExtracted,
        graph: { nodes: mergedNodes, edges: mergedEdges }
    };
}

async function processIngestion(sources) {
    try {
        let wikiState = await getWikiState();
        
        // Step 1: Graph Extraction - Discover projects and extract relevant info in batches
        console.log('Step 1: Graph Extraction (Extracting project-specific info)...');
        
        let allExtractedData = {};
        let allNodes = [];
        let allEdges = [];
        
        const CHUNK_SIZE = 1; // Process one by one to avoid LLM context limits and isolate failures
        for (let i = 0; i < sources.length; i += CHUNK_SIZE) {
            const chunk = sources.slice(i, i + CHUNK_SIZE);
            console.log(`  -> Processing chunk ${Math.floor(i/CHUNK_SIZE) + 1} of ${Math.ceil(sources.length/CHUNK_SIZE)} (File: ${chunk[0].title})...`);
            
            try {
                const chunkResult = await runWikiManager({
                    sources: chunk,
                    wiki_state: wikiState,
                    extract_info_only: true
                });
                
                const extData = chunkResult.extracted_data || {};
                for (const [proj, text] of Object.entries(extData)) {
                    if (allExtractedData[proj]) {
                        allExtractedData[proj] += '\n\n' + text;
                    } else {
                        allExtractedData[proj] = text;
                    }
                }
                if (chunkResult.graph) {
                    if (chunkResult.graph.nodes) allNodes.push(...chunkResult.graph.nodes);
                    if (chunkResult.graph.edges) allEdges.push(...chunkResult.graph.edges);
                }
            } catch (chunkError) {
                console.error(`  [WARN] Failed to process chunk ${Math.floor(i/CHUNK_SIZE) + 1} (File: ${chunk[0].title}). Skipping this file. Error: ${chunkError.message}`);
            }
        }
        
        // Deduplicate nodes
        const uniqueNodesMap = new Map();
        for (const n of allNodes) {
            uniqueNodesMap.set(n.id, n);
        }
        
        // Deduplicate edges
        const uniqueEdgesMap = new Set();
        const uniqueEdges = [];
        for (const e of allEdges) {
            const key = `${e.source}->${e.target}`;
            if (!uniqueEdgesMap.has(key)) {
                uniqueEdgesMap.add(key);
                uniqueEdges.push(e);
            }
        }
        
        const extractionResult = {
            extracted_data: allExtractedData,
            graph: { nodes: Array.from(uniqueNodesMap.values()), edges: uniqueEdges }
        };
        
        const extractedData = extractionResult.extracted_data || {};
        let projectNames = Object.keys(extractedData);
        
        // [BUG FIX] Merge with existing graph instead of overwriting.
        // This ensures that ingesting only one project does NOT wipe out
        // graph data for other projects that were previously ingested.
        const mergedGraph = await mergeGraphData(extractionResult);
        await fs.writeFile(GRAPH_DATA_PATH, JSON.stringify(mergedGraph, null, 2), 'utf8');
        console.log(`Step 1 Complete: Merged Knowledge Graph saved to ${GRAPH_DATA_PATH} (total projects: ${Object.keys(mergedGraph.extracted_data).length})`);
        
        console.log(`Found ${projectNames.length} projects in this ingest: ${projectNames.join(', ')}`);
        
        const allOperations = { files_to_update: [] };
        
        // Step 2: Targeted Synthesis - Process each project individually using only relevant info
        for (const projectName of projectNames) {
            // Keep the original project name (with brackets) for folder matching.
            // Only strip characters that are truly illegal on Windows filesystems.
            const sanitizedName = projectName.replace(/[\\/:\*\?"<>|]/g, '_').trim();
            console.log(`Step 2: Processing project - ${sanitizedName}`);

            // Canonical paths for this project — computed once and forced onto all LLM output
            const historyFilePath = `wiki/${sanitizedName}/${sanitizedName}_history.md`;
            const mainFilePath   = `wiki/${sanitizedName}/${sanitizedName}.md`;
            
            try {
                // Filter wikiState to only include files relevant to this project
                const projectWikiState = {};
                for (const [p, content] of Object.entries(wikiState)) {
                    const normalP = p.replace(/\\/g, '/');
                    if (normalP.startsWith(sanitizedName + '/')) {
                        projectWikiState[p] = content;
                    }
                }

                // === CALL 1: Generate _history.md from raw sources ===
                // History is the primary knowledge base — built directly from source text.
                console.log(`  [2a] Generating history archive for: ${sanitizedName}`);
                const existingHistoryKey = Object.keys(projectWikiState).find(p =>
                    p.toLowerCase().endsWith('_history.md')
                );
                const existingHistory = existingHistoryKey ? projectWikiState[existingHistoryKey] : '';

                const historyResult = await runWikiManager({
                    sources: sources,
                    wiki_state: { [historyFilePath]: existingHistory },
                    target_project: sanitizedName,
                    extracted_context: extractedData[projectName],
                    generate_history_only: true
                });

                if (historyResult.files_to_update && historyResult.files_to_update.length > 0) {
                    // FORCE the path to the canonical path — never trust what the LLM returned
                    historyResult.files_to_update[0].path = historyFilePath;
                    // Only allow writing to this project's history file
                    allOperations.files_to_update.push(...historyResult.files_to_update);
                    await applyWikiOperations(historyResult, [historyFilePath]);
                    wikiState = await getWikiState();
                }

                // === CALL 2: Generate main .md from the freshly written history ===
                // Input is the history file — NOT the raw sources. Much more token-efficient.
                console.log(`  [2b] Generating main summary from history for: ${sanitizedName}`);

                // Reload the project wiki state so we have the fresh history
                const updatedProjectWikiState = {};
                for (const [p, content] of Object.entries(wikiState)) {
                    if (p.startsWith(sanitizedName + '/') || p.startsWith(sanitizedName + '\\')) {
                        updatedProjectWikiState[p] = content;
                    }
                }

                const mainResult = await runWikiManager({
                    // Pass NO raw sources — the history file IS the input.
                    sources: [],
                    wiki_state: updatedProjectWikiState,
                    target_project: sanitizedName,
                    main_file_only: true,
                    summarize_from_history: true  // Signal: use history as source, not raw docs
                });

                if (mainResult.error) {
                    console.error(`[ERROR] CALL 2 Failed for ${sanitizedName}: ${mainResult.error}`);
                }

                if (mainResult.files_to_update && mainResult.files_to_update.length > 0) {
                    // FORCE the path to the canonical path — never trust what the LLM returned
                    mainResult.files_to_update[0].path = mainFilePath;
                    // Only allow writing to this project's main file
                    allOperations.files_to_update.push(...mainResult.files_to_update);
                    await applyWikiOperations(mainResult, [mainFilePath]);
                    wikiState = await getWikiState();
                }

            } catch (err) {
                console.error(`Failed to process project ${sanitizedName}:`, err);
            }

        }
        
        // Step 3: Update index and log
        console.log('Step 3: Updating index and log...');
        
        const metaWikiState = {};
        for (const [p, content] of Object.entries(wikiState)) {
            const isIndexOrLog = p === 'index.md' || p === 'log.md' || p === 'wiki\\index.md' || p === 'wiki\\log.md' || p === 'wiki/index.md' || p === 'wiki/log.md';
            if (isIndexOrLog) {
                metaWikiState[p] = content;
            } else {
                metaWikiState[p] = "(Content omitted to save tokens. File exists.)";
            }
        }
        
        const metaResult = await runWikiManager({
            sources: [], // Do not pass the massive raw sources array here to avoid LLM token limits
            wiki_state: metaWikiState
        });
        
        if (metaResult.files_to_update) {
            allOperations.files_to_update.push(...metaResult.files_to_update);
            // Step 3 may ONLY write to index.md and log.md — block any project folder writes
            await applyWikiOperations(metaResult, ['wiki/index.md', 'wiki/log.md']);
        }
        
        return allOperations;
    } catch (error) {
        console.error('Ingestion process failed:', error);
        throw error;
    }
}

function runWikiManager(params) {
    return new Promise((resolve, reject) => {
        const pythonCmd = process.env.PYTHON_CMD || 'python';
        const scriptPath = path.join(__dirname, 'wiki_manager.py');
        
        const pythonProcess = spawn(pythonCmd, [scriptPath]);
        
        let result = '';
        let error = '';
        
        pythonProcess.stdin.on('error', (err) => {
            console.error('Error writing to Python process stdin:', err);
        });
        
        // Debug: Dump the exact JSON sent to python to a scratch file
        try {
            const fs_sync = require('fs');
            const dumpPath = path.join(__dirname, 'last_python_params.json');
            fs_sync.writeFileSync(dumpPath, JSON.stringify(params, null, 2), 'utf8');
        } catch(e) {
            console.error('Failed to dump params:', e);
        }

        pythonProcess.stdin.write(JSON.stringify(params));
        pythonProcess.stdin.end();
        
        pythonProcess.stdout.on('data', (data) => {
            result += data.toString();
        });
        
        pythonProcess.stderr.on('data', (data) => {
            error += data.toString();
        });
        
        pythonProcess.on('close', (code) => {
            if (code !== 0) {
                reject(new Error(`Wiki Manager Error (Code ${code}): ${error || result}`));
            } else {
                try {
                    // Extract JSON from output in case Python printed debug/warn logs to stdout
                    let jsonStr = result;
                    const firstBrace = result.indexOf('{');
                    const lastBrace = result.lastIndexOf('}');
                    if (firstBrace !== -1 && lastBrace !== -1 && lastBrace > firstBrace) {
                        jsonStr = result.substring(firstBrace, lastBrace + 1);
                    }
                    const parsed = JSON.parse(jsonStr);
                    if (parsed.error) {
                        reject(new Error(`Wiki Manager returned error: ${parsed.error}`));
                    } else {
                        resolve(parsed);
                    }
                } catch (e) {
                    reject(new Error(`Failed to parse Wiki Manager response: ${e.message}. Raw output: ${result.substring(0, 500)}`));
                }
            }
        });
    });
}

async function applyWikiOperations(ops, allowedPathPrefixes = null) {
    if (!ops.files_to_update) return;
    
    for (const op of ops.files_to_update) {
        if (!op.path || !op.path.startsWith('wiki/') || op.path.endsWith('/')) {
            console.error(`[SECURITY WARNING] Invalid path rejected: ${op.path}`);
            continue;
        }
        
        // Prevent EISDIR if path doesn't look like a file
        if (!op.path.endsWith('.md') && !op.path.endsWith('.json')) {
            console.error(`[SECURITY WARNING] Path is not a file: ${op.path}`);
            continue;
        }

        // If a whitelist is provided, reject anything not matching it
        if (allowedPathPrefixes && allowedPathPrefixes.length > 0) {
            const allowed = allowedPathPrefixes.some(prefix => op.path === prefix || op.path.startsWith(prefix + '/') || op.path.startsWith(prefix));
            if (!allowed) {
                console.error(`[PATH GUARD] Blocked LLM attempt to write to unauthorized path: ${op.path} (allowed: ${allowedPathPrefixes.join(', ')})`);
                continue;
            }
        }

        const fullPath = path.join(__dirname, op.path);
        const dir = path.dirname(fullPath);
        await fs.mkdir(dir, { recursive: true });
        await fs.writeFile(fullPath, op.content, 'utf8');
        console.log(`Updated wiki file: ${op.path}`);
    }
}


function chunkHistoryByWeeks(content, chunkWeeks = 8) {
    const blockRegex = /(?=^#### \d{4}년 \d{1,2}월 \d{1,2}주차)/m;
    const blocks = content.split(blockRegex);
    if (blocks.length <= 1) return [content];

    const chunks = [];
    const frontmatter = blocks[0];
    for (let i = 1; i < blocks.length; i += chunkWeeks) {
        const chunkBlocks = blocks.slice(i, i + chunkWeeks);
        chunks.push(frontmatter + chunkBlocks.join(''));
    }
    return chunks;
}

async function getWikiContext(query = "") {
    const state = await getWikiState();
    let baseContext = "CURRENT WIKI CONTENT:\n";
    let historyChunks = [];
    
    const historyKeywords = /(과거|예전|이전|히스토리|이력|전체|history|예산|비용|인력|리소스|계약|투입|인프라|매출)/i;
    const includeHistory = historyKeywords.test(query);
    const chunkWeeks = includeHistory ? 8 : 4;

    let totalChars = 0;
    const MAX_CHARS = 12000;

    for (const [p, content] of Object.entries(state)) {
        const normalizedPath = p.replace(/\\/g, '/');
        const isHistoryFile = normalizedPath.toLowerCase().endsWith('_history.md');
        const isIndexOrLog = normalizedPath === 'index.md' || normalizedPath === 'log.md';
        
        if (isHistoryFile) {
            const chunks = chunkHistoryByWeeks(content, chunkWeeks);
            if (!includeHistory) {
                let contentToInclude = chunks[0];
                if (chunks.length > 1) contentToInclude += '\n\n...(이전 과거 이력은 생략되었습니다. 필요시 과거 이력 포함을 요청하세요.)';
                
                if (totalChars + contentToInclude.length > MAX_CHARS) {
                    contentToInclude = contentToInclude.substring(0, Math.max(0, MAX_CHARS - totalChars)) + "\n...(내용이 길어 생략됨. 다른 질문을 시도해주세요.)";
                    totalChars = MAX_CHARS;
                } else {
                    totalChars += contentToInclude.length;
                }
                baseContext += `\n--- FILE: ${p} ---\n${contentToInclude}\n`;
            } else {
                chunks.forEach((chunkContent, i) => {
                    if (!historyChunks[i]) historyChunks[i] = "";
                    if (historyChunks[i].length + chunkContent.length > MAX_CHARS) {
                        const allowed = Math.max(0, MAX_CHARS - historyChunks[i].length);
                        historyChunks[i] += `\n--- FILE: ${p} ---\n${chunkContent.substring(0, allowed)}\n...(내용이 길어 생략됨)\n`;
                    } else {
                        historyChunks[i] += `\n--- FILE: ${p} ---\n${chunkContent}\n`;
                    }
                });
            }
            continue;
        }
        
        let contentToInclude = content;
        if (!isIndexOrLog) {
            if (totalChars + content.length > MAX_CHARS) {
                const remaining = MAX_CHARS - totalChars;
                if (remaining > 500) {
                    contentToInclude = content.substring(0, remaining) + "\n...(Content truncated to save tokens. File exists.)";
                    totalChars = MAX_CHARS;
                } else {
                    contentToInclude = "(Content omitted to save tokens. File exists.)";
                }
            } else {
                totalChars += content.length;
            }
        }
        
        baseContext += `\n--- FILE: ${p} ---\n${contentToInclude}\n`;
    }
    
    if (totalChars > MAX_CHARS) {
        baseContext += `\n[SYSTEM]: Some file contents were omitted because the query was too broad. Please ask a more specific question or specify a project name to search deeper.\n`;
    }
    
    return { baseContext, historyChunks };
}

/**
 * Graph-based selective retrieval:
 * Uses graph_data.json to find relevant project nodes for a query,
 * then loads ONLY those specific wiki MD files instead of all files.
 * Falls back to full context if graph data is unavailable.
 * @param {string} query - The user's chat question
 * @returns {string} - Relevant wiki context string
 */
async function getRelevantWikiContext(query) {
    // 1. Load the knowledge graph
    if (!fs_sync.existsSync(GRAPH_DATA_PATH)) {
        console.log('[Graph Search] No graph_data.json found, falling back to full context.');
        return getWikiContext(query);
    }

    let graphData;
    try {
        const raw = await fs.readFile(GRAPH_DATA_PATH, 'utf8');
        graphData = JSON.parse(raw);
    } catch (e) {
        console.log('[Graph Search] Failed to parse graph_data.json, falling back to full context.');
        return getWikiContext(query);
    }

    const nodes = (graphData.graph && graphData.graph.nodes) || [];
    const edges = (graphData.graph && graphData.graph.edges) || [];
    const queryLower = query.toLowerCase();

    // Helper: sanitize a project name the same way wiki folders are created
    const sanitizeForPath = (name) => name.replace(/[\\/:\*?"<>|]/g, '_').replace(/-/g, '_').trim();

    // 2. Score each node by relevance to the query
    const nodeScores = {};
    for (const node of nodes) {
        const text = `${node.id} ${node.desc || ''}`.toLowerCase();
        const textNoSpaces = text.replace(/\s+/g, '');
        // Give higher weights to exact type matches
        const typeWeight = node.type === 'Project' ? 3 : node.type === 'SubTask' ? 2 : 1;
        const score = queryLower.split(/\s+/).reduce((acc, word) => {
            const cleanWord = word.replace(/\s+/g, '');
            if (cleanWord.length > 1 && (text.includes(word) || textNoSpaces.includes(cleanWord))) acc += typeWeight;
            return acc;
        }, 0);
        if (score > 0) nodeScores[node.id] = { score, type: node.type, parent: node.parent };
    }

    // 2.5 Only keep the highest scoring nodes to prevent context pollution
    let filteredNodeScores = {};
    const scoreEntries = Object.entries(nodeScores).sort((a, b) => b[1].score - a[1].score);
    if (scoreEntries.length > 0) {
        const highestScore = scoreEntries[0][1].score;
        // Keep nodes that are within 30% of the highest score, or just the top 3
        const topNodes = scoreEntries.filter(entry => entry[1].score >= highestScore * 0.7).slice(0, 3);
        topNodes.forEach(([id, info]) => {
            filteredNodeScores[id] = info;
        });
    }

    // 3. Expand: trace all matched nodes up to their parent Project
    const relevantProjects = new Set();
    for (const [nodeId, info] of Object.entries(filteredNodeScores)) {
        if (info.type === 'Project') {
            relevantProjects.add(nodeId);
        } else if (info.type === 'SubTask' && info.parent) {
            // SubTask has explicit parent field
            relevantProjects.add(info.parent);
        } else {
            // Find all projects connected to this node via edges
            for (const edge of edges) {
                if (edge.source === nodeId || edge.target === nodeId) {
                    const other = edge.source === nodeId ? edge.target : edge.source;
                    const otherNode = nodes.find(n => n.id === other);
                    if (otherNode && otherNode.type === 'Project') {
                        relevantProjects.add(otherNode.id);
                    }
                }
            }
        }
    }

    // [HOTFIX] Ensure global Resource/Revenue tracking is loaded when queried
    if (/(매출|예산|비용|인력|리소스|자원|실적|목표)/i.test(queryLower)) {
        relevantProjects.clear();
        relevantProjects.add('[Revenue]');
    }

    // Convert to array and sort to ensure [Revenue] is always first when included
    let relevantProjectsArray = Array.from(relevantProjects);
    relevantProjectsArray.sort((a, b) => {
        if (a === '[Revenue]') return -1;
        if (b === '[Revenue]') return 1;
        return 0;
    });

    const wikiState = await getWikiState();
    
    // 3.5 Quick full-text scan (FALLBACK ONLY): If graph search found nothing, search file contents
    if (relevantProjectsArray.length === 0) {
        const queryWords = queryLower.split(/\s+/).filter(w => w.length > 1);
        const requiredMatches = Math.max(2, Math.ceil(queryWords.length * 0.5)); // Stricter threshold
        for (const [filePath, content] of Object.entries(wikiState)) {
            const contentNoSpaces = content.toLowerCase().replace(/\s+/g, '');
            let matchCount = 0;
            for (const word of queryWords) {
                const cleanWord = word.replace(/\s+/g, '');
                if (contentNoSpaces.includes(cleanWord)) matchCount++;
            }
            if (matchCount >= requiredMatches) {
                const match = filePath.match(/\[(.*?)\]/);
                if (match) {
                    relevantProjects.add(`[${match[1]}]`);
                }
            }
        }
    }

    // 4. Load only the relevant wiki files
    if (relevantProjects.size === 0) {
        console.log('[Graph Search] No relevant projects found, falling back to full context.');
        return getWikiContext(query);
    }

    console.log(`[Graph Search] Query matched ${relevantProjects.size} projects: ${[...relevantProjects].join(', ')}`);

    let baseContext = `RELEVANT WIKI CONTEXT (Graph-filtered for query):\n`;
    let historyChunks = [];
    const historyKeywords = /(과거|예전|이전|히스토리|이력|전체|history|예산|비용|인력|리소스|계약|투입|인프라|매출)/i;
    const includeHistory = historyKeywords.test(query);
    const chunkWeeks = includeHistory ? 8 : 2;
    let loadedFiles = 0;
    
    let totalChars = 0;
    const MAX_CHARS = 12000;
    const processedFiles = new Set();
    for (const proj of relevantProjectsArray) {
        const sanitizedProj = sanitizeForPath(proj);
        
        for (const [filePath, content] of Object.entries(wikiState)) {
            if (processedFiles.has(filePath)) continue;
            const normalizedPath = filePath.replace(/\\/g, '/');
            
            if (normalizedPath.startsWith(sanitizedProj + '/') ||
                normalizedPath.startsWith('wiki/' + sanitizedProj + '/') ||
                normalizedPath.startsWith('wiki/[' + sanitizedProj + ']/') ||
                normalizedPath.includes('/' + sanitizedProj + '/')) {
                
                processedFiles.add(filePath);
                loadedFiles++;
                const isHistoryFile = normalizedPath.toLowerCase().endsWith('_history.md');
            if (isHistoryFile) {
                const chunks = chunkHistoryByWeeks(content, chunkWeeks);
                if (!includeHistory) {
                    let contentToInclude = chunks[0];
                    if (chunks.length > 1) contentToInclude += '\n\n...(이전 과거 이력은 생략되었습니다. 필요시 과거 이력 포함을 요청하세요.)';
                    
                    if (totalChars + contentToInclude.length > MAX_CHARS) {
                        contentToInclude = contentToInclude.substring(0, Math.max(0, MAX_CHARS - totalChars)) + "\n...(내용이 길어 생략됨. 다른 질문을 시도해주세요.)";
                        totalChars = MAX_CHARS;
                    } else {
                        totalChars += contentToInclude.length;
                    }
                    baseContext += `\n--- FILE: ${filePath} ---\n${contentToInclude}\n`;
                } else {
                    chunks.forEach((chunkContent, i) => {
                        if (!historyChunks[i]) historyChunks[i] = "";
                        if (historyChunks[i].length + chunkContent.length > MAX_CHARS) {
                            const allowed = Math.max(0, MAX_CHARS - historyChunks[i].length);
                            historyChunks[i] += `\n--- FILE: ${filePath} ---\n${chunkContent.substring(0, allowed)}\n...(내용이 길어 생략됨)\n`;
                        } else {
                            historyChunks[i] += `\n--- FILE: ${filePath} ---\n${chunkContent}\n`;
                        }
                    });
                }
            } else {
                let contentToInclude = content;
                if (totalChars + contentToInclude.length > MAX_CHARS) {
                    contentToInclude = contentToInclude.substring(0, Math.max(0, MAX_CHARS - totalChars)) + "\n...(내용이 길어 생략됨. 다른 질문을 시도해주세요.)";
                    totalChars = MAX_CHARS;
                } else {
                    totalChars += contentToInclude.length;
                }
                baseContext += `\n--- FILE: ${filePath} ---\n${contentToInclude}\n`;
            }
            }
        }
    }
    // If no files matched, fall back
    if (loadedFiles === 0) {
        console.log('[Graph Search] No wiki files matched relevant projects, falling back to full context.');
        return getWikiContext(query);
    }

    console.log(`[Graph Search] Loaded ${loadedFiles} relevant wiki files (vs ${Object.keys(wikiState).length} total).`);
    return { baseContext, historyChunks };
}

/**
 * Parses wiki files to extract summary status and issues for a dashboard view.
 */
async function getProjectStatus() {
    const wikiState = await getWikiState();
    const statusData = [];

    // Filter for group summary files (groupName.md in subdirectories)
    for (const [rawPath, content] of Object.entries(wikiState)) {
        const filePath = rawPath.replace(/\\/g, '/'); // Normalize to forward slashes
        const parts = filePath.split('/');
        if (parts.length === 2 && parts[1] === parts[0] + '.md') {
            const groupName = parts[0];
            
            // 1. Extract Status (Look for color keywords near Status/상태)
            const lines = content.split('\n');
            let status = 'On-track'; // Default to On-track if not Warning or Blocked
            for (const line of lines) {
                if (/(?:Status|상태|그룹 상태|과제 상태)/i.test(line)) {
                    const match = line.match(/(Yellow|Red|Warning|Blocked|On-track)/i);
                    if (match) {
                        const lowStatus = match[1].toLowerCase();
                        if (lowStatus === 'yellow' || lowStatus === 'warning') status = 'Warning';
                        else if (lowStatus === 'red' || lowStatus === 'blocked') status = 'Blocked';
                        else if (lowStatus === 'on-track') status = 'On-track';
                        break;
                    }
                }
            }

            // 2. Extract Recent Status (### 최근 현황 (2주 이내))
            // Handles both standalone "### 최근 현황" and list-item form "- ### 최근 현황"
            const recentStatusMatch = content.match(/[^\S\n]*-?[^\S\n]*###\s*최근 현황 \(2주 이내\)[^\n]*\n([\s\S]*?)(?=\n[^\S\n]*-?[^\S\n]*###|\n##|$)/);
            let groupStatus = recentStatusMatch ? recentStatusMatch[1].trim() : '';
            if (!groupStatus) {
                // Fallback: grab everything under the 과제 종합 현황 section
                const groupStatusMatch = content.match(/## (?:과제 종합 현황|그룹 종합 현황|Group Status).*?\n([\s\S]*?)(?=\n##|$)/i);
                groupStatus = groupStatusMatch ? groupStatusMatch[1].trim() : '현황 정보 없음';
            }

            // 3. Extract Recent Issues (Comprehensive Search)
            let criticalIssues = '';
            
            // Try explicit header first (handles "### 최근 이슈" and "- ### 최근 이슈" list-item form)
            const recentIssueMatch = content.match(/[^\S\n]*-?[^\S\n]*###\s*최근 이슈 \(2주 이내\)[^\n]*\n([\s\S]*?)(?=\n[^\S\n]*-?[^\S\n]*###|\n##|$)/);
            if (recentIssueMatch && recentIssueMatch[1].trim() && !recentIssueMatch[1].includes('정보 없음') && !recentIssueMatch[1].includes('이슈 없음')) {
                criticalIssues = recentIssueMatch[1].trim();
            }
            
            // Try Callouts (IMPORTANT, WARNING, etc.)
            if (!criticalIssues || criticalIssues === '핵심 이슈 없음') {
                const calloutMatch = content.match(/> \[!(?:IMPORTANT|WARNING|CAUTION|DANGER)\]\s*([\s\S]*?)(?=\n\s*\n|\n##|$)/i);
                if (calloutMatch) {
                    criticalIssues = calloutMatch[1].replace(/^> ?/gm, '').trim();
                }
            }
            
            // Broad Fallback for Warning/Blocked statuses
            if (status !== 'On-track' && (!criticalIssues || criticalIssues.length < 10)) {
                const targetLines = lines.filter(l => 
                    /이슈|리스크|Risk|결정|지연|문제|미흡|불투명|WARNING|RED|Blocked|임팩트/i.test(l) &&
                    !l.includes('##') && !l.includes('Status:') && l.trim().length > 4
                );
                if (targetLines.length > 0) {
                    // Filter out short or non-informative lines
                    const cleaned = targetLines.map(l => l.replace(/^[>\-\*\s]+/, '').trim()).filter(l => l.length > 5);
                    if (cleaned.length > 0) {
                        criticalIssues = cleaned.slice(0, 5).join('\n');
                    }
                }
            }
            
            if (!criticalIssues || criticalIssues.length < 5) criticalIssues = '핵심 이슈 없음 (진행 현황 상세 참고)';

            // 4. Extract Keywords (Cleaned up)
            let keywords = [];
            const keywordSource = groupStatus;
            const pLines = keywordSource.split('\n').filter(l => l.trim().startsWith('-') && !l.includes('대상 범위') && !l.includes('상태 판정') && !l.includes('Status:'));
            keywords = pLines.slice(0, 3).map(l => {
                const m = l.match(/\*\*(.*?)\*\*/);
                return m ? m[1] : l.replace(/^[\-\*\s]+/, '').substring(0, 15).trim();
            }).filter(k => k.length > 0);

            // 5. Format to bullet points (120 chars per line max)
            const summarizeToBullets = (text, maxLen = 120) => {
                if (!text) return text;
                const bullets = text.split('\n')
                    .filter(l => /^[-*>]/.test(l.trim()) && l.trim().length > 4)
                    .map(l => l.replace(/^[>\-\*\s]+/, '').replace(/\*\*(.*?)\*\*/g, '$1').trim())
                    .filter(l => l.length > 5);
                if (bullets.length > 0) {
                    return bullets
                        .map(l => `• ${l.length > maxLen ? l.substring(0, maxLen) + '…' : l}`)
                        .join('\n');
                }
                const flat = text.replace(/\n+/g, ' ').replace(/\*\*(.*?)\*\*/g, '$1').trim();
                return flat.length > maxLen * 5 ? flat.substring(0, maxLen * 5) + '…' : flat;
            };

            statusData.push({
                group: groupName,
                status: status,
                criticalIssues: summarizeToBullets(criticalIssues),
                groupStatus: summarizeToBullets(groupStatus),
                keywords: keywords,
                filePath: rawPath,
                lastUpdated: filePath.match(/\d{4}-\d{2}-\d{2}/) ? filePath.match(/\d{4}-\d{2}-\d{2}/)[0] : 'N/A'
            });
        }
    }

    // Custom Sort Order
    const sortOrder = ['Consumer', 'Telephony', 'Enterprise', 'Platform', 'Automotive', '광고', 'Sunset'];
    statusData.sort((a, b) => {
        const getOrder = (g) => {
            for (let i = 0; i < sortOrder.length; i++) {
                if (g.includes(sortOrder[i]) || sortOrder[i].includes(g)) return i;
            }
            return 999;
        };
        return getOrder(a.group) - getOrder(b.group);
    });

    return statusData;
}

async function updateProjectStatus(filePath, newStatus) {
    const fullPath = path.join(WIKI_DIR, filePath);
    let content = await fs.readFile(fullPath, 'utf8');

    const lines = content.split('\n');
    let found = false;
    const updatedLines = lines.map(line => {
        if (!found && /(?:Status|상태|그룹 상태)/i.test(line)) {
            const match = line.match(/(Green|Yellow|Red|On-track|Warning|Blocked)/i);
            if (match) {
                found = true;
                return line.replace(match[0], newStatus);
            }
        }
        return line;
    });

    if (!found) throw new Error('Status line not found in markdown file.');
    await fs.writeFile(fullPath, updatedLines.join('\n'), 'utf8');
    return { success: true };
}

/**
 * Inserts or replaces the "📊 예산 및 리소스 현황" section in a markdown string.
 * - If the section already exists, replaces it.
 * - If "## 향후 계획" exists, inserts before it.
 * - Otherwise appends at the end.
 */
function upsertResourceSection(existingContent, newSection) {
    const SECTION_HEADER = '## 📊 예산 및 리소스 현황';

    if (existingContent.includes(SECTION_HEADER)) {
        // Replace from SECTION_HEADER until the next ## heading (or end of file)
        const regex = /## 📊 예산 및 리소스 현황[\s\S]*?(?=\n## (?!📊)|\n---\s*\n|$)/;
        const replaced = existingContent.replace(regex, newSection.trimEnd());
        // If regex didn't match (edge case), just append
        return replaced.includes(SECTION_HEADER) ? replaced : existingContent + '\n\n' + newSection;
    }

    // Insert before ## 향후 계획
    const nextStepsIdx = existingContent.lastIndexOf('\n## 향후 계획');
    if (nextStepsIdx !== -1) {
        return (
            existingContent.slice(0, nextStepsIdx) +
            '\n\n' + newSection.trimEnd() +
            existingContent.slice(nextStepsIdx)
        );
    }

    // Append at end
    return existingContent.trimEnd() + '\n\n' + newSection.trimEnd() + '\n';
}

/**
 * Dedicated ingestion for budget/resource CSV files.
 * 1. Calls wiki_manager.py in csv_resource mode → gets per-project section content only
 * 2. Programmatically inserts/updates the section in each project's MD file
 *    (no LLM needed for file writing → avoids output-token limit issue)
 *
 * @param {object} csvSource - Source object from csvStorage
 * @returns {object} - { files_to_update }
 */
async function processCSVResourceIngestion(csvSource) {
    // Determine data type hint from title
    const titleLower = (csvSource.title || '').toLowerCase();
    let dataTypeHint = '예산/리소스';
    if (titleLower.includes('opex') || titleLower.includes('capex') || titleLower.includes('예산') || titleLower.includes('비용')) {
        dataTypeHint = '예산 현황 (OpEx/CapEx)';
    } else if (titleLower.includes('인력') || titleLower.includes('fte') || titleLower.includes('공수') || titleLower.includes('리소스')) {
        dataTypeHint = '투입 인력/리소스 현황';
    } else if (titleLower.includes('매출') || titleLower.includes('revenue')) {
        dataTypeHint = '매출 현황';
    }

    console.log(`[CSV Resource] Processing "${csvSource.title}" as ${dataTypeHint}`);

    const filesToUpdate = [];

    // --- 수정된 요구사항: 과제 목록에서 [Revenue] 등 유사 과제명을 동적으로 추출 ---
    const wikiState = await getWikiState();
    let targetProjectName = '[Revenue]'; // fallback
    const hierarchy = wikiState.hierarchyContent || '';
    const match = hierarchy.match(/\[([^\]]*(?:매출_리소스|리소스\s*현황|매출\s*현황|예산\s*현황)[^\]]*)\]/);
    if (match) {
        targetProjectName = `[${match[1]}]`;
    }

    console.log(`[CSV Resource] Generating global summary history for ${targetProjectName}`);
    
    const targetProjectClean = targetProjectName.replace(/\[|\]/g, '');
    const historyRelPath = `wiki/[${targetProjectClean}]/[${targetProjectClean}]_history.md`;
    const historyFullPath = path.join(WIKI_DIR, `[${targetProjectClean}]`, `[${targetProjectClean}]_history.md`);

    const globalSummaryResult = await runWikiManager({
        sources: [],
        wiki_state: {},
        csv_global_summary: true,
        csv_table: csvSource.rawText || csvSource.text,
        data_type_hint: dataTypeHint,
        target_project_name: targetProjectName
    });

    if (globalSummaryResult && globalSummaryResult.new_history_content) {
        // Append to _history.md
        let existingHistory = '';
        if (fs_sync.existsSync(historyFullPath)) {
            existingHistory = await fs.readFile(historyFullPath, 'utf8');
        } else {
            await fs.mkdir(path.dirname(historyFullPath), { recursive: true });
        }
        
        const dateObj = new Date();
        const year = dateObj.getFullYear();
        const month = dateObj.getMonth() + 1;
        const week = Math.ceil(dateObj.getDate() / 7);
        const dateHeader = `#### ${year}년 ${month}월 ${week}주차 (CSV 자동 추출)\n`;
        
        const newHistoryBlock = `\n${dateHeader}${globalSummaryResult.new_history_content}\n`;
        const updatedHistory = existingHistory.trimEnd() + '\n' + newHistoryBlock;
        
        await fs.writeFile(historyFullPath, updatedHistory, 'utf8');
        filesToUpdate.push({ path: historyRelPath, content: updatedHistory });
        console.log(`[CSV Resource] Appended analysis to history file: ${historyRelPath}`);
        
        // Trigger standard summarizer for the main .md file
        console.log(`[CSV Resource] Triggering main summary generation for ${targetProjectName}`);
        
        const updatedWikiState = await getWikiState();
        const projectWikiState = {};
        for (const [p, content] of Object.entries(updatedWikiState)) {
            if (p.includes(`[${targetProjectClean}]`)) {
                projectWikiState[p] = content;
            }
        }
        
        const mainFilePath = `wiki/[${targetProjectClean}]/[${targetProjectClean}].md`;
        
        const mainResult = await runWikiManager({
            sources: [],
            wiki_state: projectWikiState,
            target_project: targetProjectClean,
            main_file_only: true,
            summarize_from_history: true
        });
        
        if (mainResult && mainResult.files_to_update && mainResult.files_to_update.length > 0) {
            mainResult.files_to_update[0].path = mainFilePath;
            const mainFullPath = path.join(__dirname, mainFilePath);
            await fs.writeFile(mainFullPath, mainResult.files_to_update[0].content, 'utf8');
            filesToUpdate.push(mainResult.files_to_update[0]);
            console.log(`[CSV Resource] Updated main dashboard: ${mainFilePath}`);
        } else {
            console.warn(`[CSV Resource] Failed to regenerate main dashboard for ${targetProjectName}`);
        }
        
    } else {
        console.warn(`[CSV Resource] Failed to generate history content for ${targetProjectName}.`);
        console.warn(JSON.stringify(globalSummaryResult));
    }

    console.log(`[CSV Resource] Done. Updated ${filesToUpdate.length} wiki files.`);
    return { files_to_update: filesToUpdate };
}


/**
 * Remaps project content based on a user's natural-language request.
 */
async function remapProject(remapMessage) {
    // 1. Load current graph data
    let graphData = { extracted_data: {}, graph: { nodes: [], edges: [] } };
    if (fs_sync.existsSync(GRAPH_DATA_PATH)) {
        try {
            const raw = await fs.readFile(GRAPH_DATA_PATH, 'utf8');
            graphData = JSON.parse(raw);
        } catch (e) {
            console.warn('[remapProject] Could not parse graph_data.json, using empty graph.');
        }
    }

    // 2. Load current wiki state
    const wikiState = await getWikiState();

    // 3. Call LLM via wiki_manager.py in remap mode
    console.log('[remapProject] Calling LLM for remap analysis...');
    const remapResult = await runWikiManager({
        sources: [],
        wiki_state: wikiState,
        remap_request: true,
        remap_message: remapMessage,
        graph_data: graphData
    });

    if (!remapResult || remapResult.error) {
        throw new Error(`Remap LLM failed: ${remapResult ? remapResult.error : 'No response'}`);
    }

    const movedNodes = remapResult.moved_nodes || [];
    const newGraph = remapResult.graph;
    const summary = remapResult.remap_summary || '매핑 수정이 완료되었습니다.';

    // 4. Update graph_data.json if LLM returned a new graph
    if (newGraph && (newGraph.nodes || newGraph.edges)) {
        const updatedGraphData = {
            extracted_data: graphData.extracted_data, // preserve existing extracted_data
            graph: {
                nodes: newGraph.nodes || graphData.graph.nodes,
                edges: newGraph.edges || graphData.graph.edges
            }
        };
        // Update extracted_data: move summaries for remapped projects
        for (const moved of movedNodes) {
            const fromKey = moved.from;
            const toKey = moved.to;
            if (fromKey && toKey && updatedGraphData.extracted_data[fromKey]) {
                // Append a note to the destination project's summary
                const fromSummary = updatedGraphData.extracted_data[fromKey] || '';
                const toSummary = updatedGraphData.extracted_data[toKey] || '';
                // Keep both — the MD files will reflect the actual content change
                // Just log the remap in extracted_data
                updatedGraphData.extracted_data[toKey] = toSummary
                    ? `${toSummary} [매핑 수정으로 추가된 내용 포함]`
                    : `(매핑 수정으로 이동된 내용 포함) ${fromSummary}`;
            }
        }
        await fs.writeFile(GRAPH_DATA_PATH, JSON.stringify(updatedGraphData, null, 2), 'utf8');
        console.log(`[remapProject] graph_data.json updated. Moved nodes: ${movedNodes.map(n => n.node_id).join(', ')}`);
    }

    // 5. Apply MD file updates
    const changedFiles = [];
    if (remapResult.files_to_update && remapResult.files_to_update.length > 0) {
        await applyWikiOperations(remapResult);
        changedFiles.push(...remapResult.files_to_update.map(f => f.path));
    }

    return {
        success: true,
        summary,
        movedNodes,
        changedFiles
    };
}

module.exports = {
    saveToRaw,
    getRawFiles,
    getWikiState,
    processIngestion,
    processCSVResourceIngestion,
    getWikiContext,
    getRelevantWikiContext,
    getProjectStatus,
    updateProjectStatus,
    remapProject
};
