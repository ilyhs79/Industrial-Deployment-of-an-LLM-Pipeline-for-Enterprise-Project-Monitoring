const path = require('path');
const fs = require('fs');
require('dotenv').config({ path: path.join(__dirname, '.env') });
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const confluenceService = require('./confluenceService');
const csvService = require('./csvService');
const llmService = require('./llmService');
const wikiService = require('./wikiService');

const app = express();
const upload = multer({ dest: 'uploads/' }); // Temporary storage for uploaded files

// In-memory storage for CSV contents (in a real app, this might be a DB or file system)
const csvStorage = {};

const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json());

// Simple request logger
app.use((req, res, next) => {
    console.log(`${new Date().toISOString()} - ${req.method} ${req.url}`);
    next();
});

// API Routes should come BEFORE static files to avoid shadowing
// API Endpoint to fetch Confluence page title
app.post('/api/sources', async (req, res) => {
    try {
        const { url } = req.body;
        if (!url) {
            return res.status(400).json({ error: 'URL is required' });
        }

        const content = await confluenceService.fetchPageContent(url);

        let snippet = "";
        if (content.text) {
            // Get the first 150 characters for the preview
            snippet = content.text.substring(0, 150) + (content.text.length > 150 ? "..." : "");
        }

        res.json({ title: content.title, url, snippet });
    } catch (error) {
        console.error('Error fetching source:', error);
        res.status(500).json({ error: 'Failed to fetch Confluence page title' });
    }
});

// API Endpoint to handle CSV Uploads
app.post('/api/upload', upload.single('file'), async (req, res) => {
    try {
        if (!req.file) {
            return res.status(400).json({ error: 'No file uploaded' });
        }

        const filePath = req.file.path;
        
        // 한글 파일명 깨짐 방지 (Multer가 latin1로 파싱하는 문제 해결 및 NFD/URL인코딩 대비)
        let fileName = req.file.originalname;
        try {
            if (fileName.includes('%')) fileName = decodeURIComponent(fileName);
            const decoded = Buffer.from(fileName, 'latin1').toString('utf8');
            if (!/[가-힣]/.test(fileName) && /[가-힣]/.test(decoded)) {
                fileName = decoded;
            }
            fileName = fileName.normalize('NFC');
        } catch (e) {
            // fallback
        }
        const parsed = await csvService.parseCSV(filePath, fileName);
        const { text, snippet, isResourceData, projectColumn, headers, records, rawText } = parsed;

        let lastModified = new Date().toISOString().substring(0, 10);
        const matchYYYYMMDD = fileName.match(/(20\d{2})(\d{2})(\d{2})/);
        const matchHyphen = fileName.match(/(20\d{2}-\d{2}-\d{2})/);
        if (matchHyphen) {
            lastModified = matchHyphen[1];
        } else if (matchYYYYMMDD) {
            lastModified = `${matchYYYYMMDD[1]}-${matchYYYYMMDD[2]}-${matchYYYYMMDD[3]}`;
        }

        // Store full metadata so ingest can route resource CSVs correctly
        const fileId = `file_${Date.now()}`;
        csvStorage[fileId] = {
            title: fileName,
            text,
            rawText,
            url: `local://${fileName}`,
            isResourceData: isResourceData || false,
            projectColumn: projectColumn || null,
            headers: headers || [],
            records: records || [],
            lastModified: lastModified
        };

        res.json({ id: fileId, title: fileName, snippet, isResourceData: isResourceData || false });
    } catch (error) {
        console.error('Error uploading CSV:', error);
        res.status(500).json({ error: 'Failed to process CSV file' });
    }
});

// API Endpoint to ingest sources into Wiki
app.post('/api/ingest', async (req, res) => {
    try {
        const { selectedUrls } = req.body;
        if (!selectedUrls || selectedUrls.length === 0) {
            return res.status(400).json({ error: 'No sources selected for ingestion' });
        }

        // 1. Fetch content for selected sources
        const finalSelectedUrls = selectedUrls || [];
        const confluenceContents = await confluenceService.fetchMultiplePagesContent(finalSelectedUrls.filter(url => !url.startsWith('local://') && !url.startsWith('raw://')));
        
        const selectedLocalFiles = finalSelectedUrls.filter(url => url.startsWith('local://'));
        const allCsvContents = Object.values(csvStorage).filter(item => selectedLocalFiles.includes(item.url));

        // Resource CSVs go through BOTH pipelines:
        //   a) processIngestion  — for project context extraction (same as any other source)
        //   b) processCSVResourceIngestion — additionally inserts the 📊 budget section
        const resourceCsvContents = allCsvContents.filter(item => item.isResourceData);

        const selectedRawFiles = finalSelectedUrls.filter(url => url.startsWith('raw://'));
        const rawFilesMetadata = await wikiService.getRawFiles();
        const rawContents = rawFilesMetadata.filter(f => selectedRawFiles.includes(f.url));

        // ALL sources (including resource CSVs) go through normal ingestion
        const allSources = [...confluenceContents, ...allCsvContents, ...rawContents];

        // 2. Save each to raw/ directory and detect resource data from title
        for (const src of allSources) {
            await wikiService.saveToRaw(src.title, src.text);
            
            // If not explicitly set by CSV parser, detect from title
            if (src.isResourceData === undefined) {
                if (csvService.isBudgetOrResourceCSV([src.title])) {
                    src.isResourceData = true;
                    src.projectColumn = ''; // No project column for unstructured text
                } else {
                    src.isResourceData = false;
                }
            }
        }

        // 3a. Process regular ingestion — skip resource data
        const standardSources = allSources.filter(src => !src.isResourceData);
        const result = standardSources.length > 0
            ? await wikiService.processIngestion(standardSources)
            : { files_to_update: [] };

        // 3b. Process resource/budget data separately (inserts/updates 📊 section per project)
        const resourceContents = allSources.filter(item => item.isResourceData);
        const resourceResults = [];
        for (const src of resourceContents) {
            console.log(`[Ingest] Processing resource data: ${src.title}`);
            const rr = await wikiService.processCSVResourceIngestion(src);
            resourceResults.push({ title: src.title, files: (rr.files_to_update || []).map(f => f.path) });
        }

        res.json({
            message: 'Ingestion successful',
            details: result,
            resourceIngestion: resourceResults.length > 0 ? resourceResults : undefined
        });
    } catch (error) {
        console.error('Error during ingestion:', error);
        res.status(500).json({ error: `Ingestion failed: ${error.message}` });
    }
});

// API Endpoint to get project status for dashboard
app.post('/api/v3/project-status', async (req, res) => {
    try {
        console.log('Fetching project status v3 (POST)...');
        const statusData = await wikiService.getProjectStatus();
        console.log(`Successfully fetched status for ${statusData.length} projects.`);
        res.json(statusData);
    } catch (error) {
        console.error('Detailed error in /api/v3/project-status:', error);
        res.status(500).json({ 
            error: 'Failed to fetch project status', 
            details: error.message 
        });
    }
});

// API Endpoint to update project status
app.post('/api/v3/update-status', async (req, res) => {
    try {
        const { filePath, newStatus } = req.body;
        if (!filePath || !newStatus) {
            return res.status(400).json({ error: 'filePath and newStatus are required' });
        }
        const result = await wikiService.updateProjectStatus(filePath, newStatus);
        res.json(result);
    } catch (error) {
        console.error('Error updating project status:', error);
        res.status(500).json({ error: 'Failed to update status', details: error.message });
    }
});

// API Endpoint for project mapping correction (매핑 수정)
app.post('/api/remap', async (req, res) => {
    try {
        const { message } = req.body;
        if (!message) {
            return res.status(400).json({ error: 'message is required' });
        }

        // Strip the "(매핑 수정)" prefix if present
        const remapMessage = message.replace(/^\(매핑 수정\)\s*/i, '').trim();
        if (!remapMessage) {
            return res.status(400).json({ error: '매핑 수정 내용을 입력해주세요.' });
        }

        console.log(`[Remap] Received request: "${remapMessage}"`);
        const result = await wikiService.remapProject(remapMessage);

        res.json({
            success: true,
            summary: result.summary,
            movedNodes: result.movedNodes,
            changedFiles: result.changedFiles
        });
    } catch (error) {
        console.error('Error during remap:', error);
        res.status(500).json({ error: `Remap failed: ${error.message}` });
    }
});

// API Endpoint to get raw files
app.get('/api/v3/raw-files', async (req, res) => {
    try {
        const rawFiles = await wikiService.getRawFiles();
        res.json(rawFiles);
    } catch (error) {
        console.error('Error fetching raw files:', error);
        res.status(500).json({ error: 'Failed to fetch raw files' });
    }
});

// API Endpoint to process chat
app.post('/api/chat', async (req, res) => {
    try {
        const { question, selectedUrls } = req.body;
        
        if (!question) {
            return res.status(400).json({ error: 'Question is required' });
        }

        // Extract URLs from the question text
        const urlRegex = /(https?:\/\/[^\s가-힣()]+)/g;
        const urlsInQuestion = question.match(urlRegex) || [];
        
        const combinedUrls = [...(selectedUrls || []), ...urlsInQuestion];
        const finalSelectedUrls = [...new Set(combinedUrls)]; // Deduplicate

        // 1. Fetch content from selected Confluence URLs
        const confluenceUrls = finalSelectedUrls.filter(url => !url.startsWith('local://') && !url.startsWith('raw://'));
        const confluenceContents = await confluenceService.fetchMultiplePagesContent(confluenceUrls);

        // 2. Fetch content from selected CSV local references
        const selectedLocalFiles = finalSelectedUrls.filter(url => url.startsWith('local://'));
        const csvContents = Object.values(csvStorage).filter(item => selectedLocalFiles.includes(item.url));
        
        // 2.5 Fetch content from selected raw references
        const selectedRawFiles = finalSelectedUrls.filter(url => url.startsWith('raw://'));
        const rawFilesMetadata = await wikiService.getRawFiles();
        const rawContents = rawFilesMetadata.filter(f => selectedRawFiles.includes(f.url));

        // 3. Format Context
        const processSource = (source, type) => {
            let text = source.text || "";
            const MAX_SOURCE_LEN = 12000;
            if (text.length > MAX_SOURCE_LEN) {
                console.log(`[Chat] Truncating long text of length ${text.length} to ${MAX_SOURCE_LEN}...`);
                text = text.substring(0, MAX_SOURCE_LEN) + "\n\n...(문서 길이가 너무 길어 뒷부분이 생략되었습니다. 핵심 내용은 앞부분을 참고하세요.)";
            }
            return `\n\nTitle: ${source.title} (${type})\nURL: ${source.url || 'local'}\nContent:\n${text}`;
        };

        const contextParts = [
            ...confluenceContents.map(page => processSource(page, 'Confluence')),
            ...csvContents.map(file => processSource(file, 'Uploaded CSV')),
            ...rawContents.map(file => processSource(file, 'Raw Source'))
        ];
        
        let context = contextParts.join('');

        if (context.length > 40000) {
            context = context.substring(0, 40000) + '\n\n...(요약 후에도 내용이 길어 일부 생략됨)';
        }

        // 3.5 Add Wiki Context - Graph-based selective retrieval
        const { baseContext, historyChunks } = await wikiService.getRelevantWikiContext(question);
        
        const fullBaseContext = `${baseContext}\n\n--- ADDITIONAL SELECTED SOURCE CONTENT ---\n${context}`;
        let answer;

        if (historyChunks && historyChunks.length > 1) {
            // Map-Reduce for deep history query
            console.log(`[Chat] Map-Reduce over ${historyChunks.length} history chunks...`);
            
            // Map: Ask LLM to extract relevant information from each chunk
            const partialAnswers = await Promise.all(historyChunks.map(async (chunk, i) => {
                const chunkContext = `${fullBaseContext}\n\n--- HISTORY CHUNK ${i+1} ---\n${chunk}`;
                const prompt = `You are a helpful assistant. The user asked: "${question}".\n\nExtract and summarize any information relevant to this question from the provided HISTORY CHUNK. If nothing is relevant, reply with "관련 정보 없음".\n[CRITICAL RULE]: When the user asks about financial numbers (sales, revenue, budget, targets, GMV), you MUST prioritize structured data (e.g. lists under "📊 전체 데이터 현황" or "[Revenue]") over unstructured narrative text about specific events. Provide the exact numbers from the lists.`;
                return llmService.generateResponse(prompt, chunkContext);
            }));

            // Reduce: Combine all partial answers and ask for a final coherent response
            const reduceContext = partialAnswers.map((ans, i) => `--- PARTIAL FINDINGS FROM PAST PERIOD ${i+1} ---\n${ans}`).join('\n\n');
            const finalPrompt = `You are a helpful assistant. The user asked: "${question}".\n\nHere are partial findings from different time periods of the project history. Combine them into a single, coherent, and comprehensive answer.\n[CRITICAL RULE]: When reporting financial figures (sales, targets, budget), strictly prioritize the structured project-wide or group-wide data (e.g. from "📊 전체 데이터 현황") over localized event descriptions (e.g. a specific app push campaign). Provide exact figures and units as stated.`;
            answer = await llmService.generateResponse(finalPrompt, reduceContext);
        } else {
            // Normal single chunk response
            const singleChunk = (historyChunks && historyChunks.length > 0) ? historyChunks[0] : "";
            const finalContext = `${fullBaseContext}\n\n--- HISTORY ---\n${singleChunk}`;
            const prompt = `You are a helpful assistant. The user asked: "${question}".\n\n[CRITICAL RULE]: When the user asks about financial numbers (sales, revenue, budget, targets), you MUST prioritize structured data (e.g. lists under "📊 전체 데이터 현황" or "[Revenue]") over unstructured narrative text about specific events. Provide the exact numbers from the lists.`;
            answer = await llmService.generateResponse(prompt, finalContext);
        }

        res.json({ answer });

    } catch (error) {
        console.error('Error in chat processing:', error);
        res.status(500).json({ error: 'Failed to process chat' });
    }
});

// Utility for auto-ingest
function extractDateFromTitle(title) {
    const currentYear = new Date().getFullYear();
    let match = title.match(/(20\d{2})[\/\-\.](\d{2})[\/\-\.](\d{2})/);
    if (match) return new Date(parseInt(match[1]), parseInt(match[2])-1, parseInt(match[3]));

    match = title.match(/(20\d{2})(\d{2})(\d{2})/);
    if (match) return new Date(parseInt(match[1]), parseInt(match[2])-1, parseInt(match[3]));

    match = title.match(/(\d{2})[\/\-\.](\d{2})[\/\-\.](\d{2})/);
    if (match) {
        let year = parseInt(match[1]);
        year = year < 50 ? 2000 + year : 1900 + year;
        return new Date(year, parseInt(match[2])-1, parseInt(match[3]));
    }

    match = title.match(/(?:^|[^\d])(\d{2})(\d{2})(\d{2})(?:$|[^\d])/);
    if (match) {
        let year = parseInt(match[1]);
        year = year < 50 ? 2000 + year : 1900 + year;
        return new Date(year, parseInt(match[2])-1, parseInt(match[3]));
    }

    match = title.match(/(?:^|[^\d])(\d{1,2})[\/\-\.](\d{1,2})(?:$|[^\d])/);
    if (match) {
        return new Date(currentYear, parseInt(match[1])-1, parseInt(match[2]));
    }

    return null;
}

function isDateInCurrentWeek(date) {
    if (!date) return false;
    const now = new Date();
    now.setHours(0,0,0,0);
    date.setHours(0,0,0,0);
    
    const currentDay = now.getDay() || 7; 
    const monday = new Date(now);
    monday.setDate(now.getDate() - currentDay + 1);
    
    const sunday = new Date(monday);
    sunday.setDate(monday.getDate() + 6);
    
    return date >= monday && date <= sunday;
}

function isCurrentMonthPage(title) {
    const currentMonth = new Date().getMonth() + 1;
    const monthStr1 = `${currentMonth}월`;
    const monthStr2 = currentMonth < 10 ? `0${currentMonth}월` : monthStr1;
    
    if (title.includes(monthStr1) || title.includes(monthStr2)) return true;
    
    const currentYear = new Date().getFullYear();
    const mm = currentMonth < 10 ? `0${currentMonth}` : `${currentMonth}`;
    if (title.includes(`${currentYear}.${mm}`) || title.includes(`${currentYear}-${mm}`)) return true;

    return false;
}

app.post('/api/auto-ingest-weekly', async (req, res) => {
    try {
        const filePath = path.join(__dirname, '../auto_ingest_URL.md');
        if (!fs.existsSync(filePath)) {
            return res.status(400).json({ error: 'auto_ingest_URL.md file not found in root directory' });
        }

        const content = fs.readFileSync(filePath, 'utf-8');
        const lines = content.split('\n');
        const urls = lines.map(line => line.trim()).filter(line => line.startsWith('http'));

        if (urls.length === 0) {
            return res.status(400).json({ error: 'No valid URLs found in auto_ingest_URL.md' });
        }

        const results = [];

        for (const url of urls) {
            let match = url.match(/pageId=(\d+)/) || url.match(/viewpage\.action\?pageId=(\d+)/) || url.match(/\/spaces\/[^\/]+\/pages\/(\d+)/) || url.match(/\/rest\/api\/content\/(\d+)/);
            if (!match) {
                results.push({ url, success: false, reason: 'Could not extract pageId' });
                continue;
            }
            const pageId = match[1];

            const childPages = await confluenceService.fetchChildPages(pageId);
            
            // Find current week page
            let matchedChild = null;
            // 1. Try to find weekly page directly
            for (const child of childPages) {
                const date = extractDateFromTitle(child.title);
                if (date && isDateInCurrentWeek(date)) {
                    matchedChild = child;
                    break;
                }
            }

            // 2. If not found, look for a current month page and check its children
            if (!matchedChild) {
                for (const child of childPages) {
                    if (isCurrentMonthPage(child.title)) {
                        const monthChildPages = await confluenceService.fetchChildPages(child.id);
                        for (const subChild of monthChildPages) {
                            const date = extractDateFromTitle(subChild.title);
                            if (date && isDateInCurrentWeek(date)) {
                                matchedChild = subChild;
                                break;
                            }
                        }
                        if (matchedChild) break;
                    }
                }
            }

            if (!matchedChild) {
                results.push({ url, success: false, reason: 'No child page found for current week' });
                continue;
            }

            // Ingest the matched child
            const contentData = await confluenceService.fetchPageContent(matchedChild.url);
            if (contentData && contentData.text) {
                await wikiService.saveToRaw(contentData.title, contentData.text);
                await wikiService.processIngestion([contentData]);
                results.push({ url, success: true, ingestedUrl: matchedChild.url, title: matchedChild.title });
            } else {
                results.push({ url, success: false, reason: 'Failed to fetch content from child page' });
            }
        }

        res.json({ message: 'Auto ingestion completed', processed: urls.length, results });
    } catch (error) {
        console.error('Error during auto ingest:', error);
        res.status(500).json({ error: `Auto ingestion failed: ${error.message}` });
    }
});

// Serve static frontend files as fallback
app.use(express.static(path.join(__dirname, '../frontend')));

app.listen(PORT, () => {
    console.log(`Server is running on http://localhost:${PORT}`);
});
