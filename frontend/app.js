document.addEventListener('DOMContentLoaded', () => {
    // --- Elements ---
    const addSourceBtn = document.getElementById('add-source-btn');
    const addSourceForm = document.getElementById('add-source-form');
    const uploadCsvBtn = document.getElementById('upload-csv-btn');
    const autoIngestBtn = document.getElementById('auto-ingest-btn');
    const csvFileInput = document.getElementById('csv-file-input');
    const sourceUrlInput = document.getElementById('confluence-url');
    const submitUrlBtn = document.getElementById('submit-url-btn');
    const sourcesList = document.getElementById('sources-list');
    const emptySourceMsg = document.getElementById('empty-source-msg');

    const chatMessages = document.getElementById('chat-messages');
    const chatInput = document.getElementById('chat-input');
    const sendMsgBtn = document.getElementById('send-msg-btn');

    const activeSourceCountEl = document.getElementById('active-source-count');
    const inputSourceCountEl = document.getElementById('input-source-count');
    const welcomeTitleEl = document.getElementById('welcome-title');
    const welcomeViewMode = document.querySelector('.welcome-view');

    // New Menu Elements
    const chatOptionsBtn = document.getElementById('chat-options-btn');
    const chatOptionsMenu = document.getElementById('chat-options-menu');
    const menuExportBtn = document.getElementById('menu-export-btn');
    const menuClearBtn = document.getElementById('menu-clear-btn');
    const exportBtn = document.getElementById('export-btn'); // Fallback check

    // --- State ---
    let sources = [];

    // --- API Configuration ---
    const API_BASE_URL = '/api';

    // --- Left Panel: Sources Logic ---

    addSourceBtn.addEventListener('click', () => {
        if (addSourceForm.classList.contains('hidden')) {
            addSourceForm.classList.remove('hidden');
            sourceUrlInput.focus();
        } else {
            addSourceForm.classList.add('hidden');
        }
    });

    uploadCsvBtn.addEventListener('click', () => {
        csvFileInput.click();
    });

    csvFileInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        if (!file.name.endsWith('.csv')) {
            alert('Please select a CSV file.');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        uploadCsvBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';
        uploadCsvBtn.disabled = true;

        try {
            const response = await fetch(`${API_BASE_URL}/upload`, {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Upload failed');
            }

            const data = await response.json();

            const newSource = {
                    id: data.id,
                    url: `local://${file.name}`,
                    title: data.title,
                    selected: true,
                    isResourceData: data.isResourceData || false
                };
            sources.push(newSource);
            renderSources();

        } catch (error) {
            alert(`Error uploading CSV: ${error.message}`);
        } finally {
            uploadCsvBtn.innerHTML = '<i class="fa-solid fa-file-csv"></i> CSV';
            uploadCsvBtn.disabled = false;
            csvFileInput.value = '';
        }
    });

    submitUrlBtn.addEventListener('click', async () => {
        const url = sourceUrlInput.value.trim();
        if (!url) return;

        if (!url.startsWith('http')) {
            alert('Please enter a valid URL');
            return;
        }

        const originalIcon = submitUrlBtn.innerHTML;
        submitUrlBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i>';
        submitUrlBtn.disabled = true;

        try {
            const response = await fetch(`${API_BASE_URL}/sources`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ url })
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Failed to fetch source');
            }

            const data = await response.json();

            const newSource = {
                id: Date.now().toString(),
                url: data.url,
                title: data.title,
                selected: true
            };
            sources.push(newSource);

            sourceUrlInput.value = '';
            addSourceForm.classList.add('hidden');
            renderSources();

        } catch (error) {
            alert(`Error adding source: ${error.message}`);
        } finally {
            submitUrlBtn.innerHTML = originalIcon;
            submitUrlBtn.disabled = false;
        }
    });

    sourceUrlInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            submitUrlBtn.click();
        }
    });



    function renderSources() {
        Array.from(sourcesList.children).forEach(child => {
            if (child.id !== 'empty-source-msg') {
                child.remove();
            }
        });

        if (sources.length === 0) {
            emptySourceMsg.style.display = 'block';
            updateSelectedCount();
            return;
        }

        emptySourceMsg.style.display = 'none';

        sources.forEach(source => {
            const li = document.createElement('li');
            li.className = 'source-item';

            if (source.ingested) {
                // No checkbox for ingested sources
                const checkIcon = document.createElement('div');
                checkIcon.className = 'ingested-icon';
                checkIcon.innerHTML = '<i class="fa-solid fa-check-circle" style="color:#0F9D58;"></i>';
                li.appendChild(checkIcon);
            } else {
                const checkbox = document.createElement('input');
                checkbox.type = 'checkbox';
                checkbox.checked = source.selected;
                checkbox.addEventListener('change', (e) => {
                    source.selected = e.target.checked;
                    updateSelectedCount();
                });
                li.appendChild(checkbox);
            }

            const iconDiv = document.createElement('div');
            iconDiv.className = 'source-icon';
            if (source.url.startsWith('local://')) {
                iconDiv.innerHTML = '<i class="fa-solid fa-file-csv" style="color:#0F9D58;"></i>';
            } else if (source.url.includes('tde.your-company.com') || source.url.includes('confluence')) {
                iconDiv.innerHTML = '<i class="fa-brands fa-confluence" style="color:#172B4D;"></i>';
            } else if (source.url.startsWith('raw://')) {
                iconDiv.innerHTML = '<i class="fa-solid fa-file-arrow-down" style="color:#1A73E8;"></i>';
            } else {
                iconDiv.innerHTML = '<i class="fa-solid fa-file-lines"></i>';
            }

            const titleDiv = document.createElement('div');
            titleDiv.className = 'source-title';
            titleDiv.textContent = source.title;
            titleDiv.title = source.title;

            li.appendChild(iconDiv);
            li.appendChild(titleDiv);

            // Budget/Resource badge
            if (source.isResourceData) {
                const badge = document.createElement('span');
                badge.className = 'resource-badge';
                badge.innerHTML = '📊 예산/리소스';
                badge.title = '예산 및 리소스 현황 데이터 — 과제별로 분류되어 MD에 기록됩니다';
                li.appendChild(badge);
            }

            sourcesList.appendChild(li);
        });

        updateSelectedCount();

        if (sources.length > 0 && (welcomeTitleEl.textContent === 'Confluence Knowledge Chat' || welcomeTitleEl.textContent === 'Confluence LLM Chat')) {
            welcomeTitleEl.textContent = 'Knowledge Base Chat';
        }
    }

    function updateSelectedCount() {
        const selectedCount = sources.filter(s => s.selected).length;
        if (activeSourceCountEl) activeSourceCountEl.textContent = selectedCount;
        if (inputSourceCountEl) inputSourceCountEl.textContent = selectedCount;
    }

    const ingestBtn = document.getElementById('ingest-btn');

    // --- Ingest Logic ---
    ingestBtn.addEventListener('click', async () => {
        const selectedUrls = sources.filter(s => s.selected).map(s => s.url);
        if (selectedUrls.length === 0) {
            alert('Please select at least one source to ingest.');
            return;
        }

        const originalContent = ingestBtn.innerHTML;
        ingestBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Ingesting';
        ingestBtn.disabled = true;
        ingestBtn.classList.add('loading');

        try {
            const response = await fetch(`${API_BASE_URL}/ingest`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ selectedUrls })
            });

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Ingestion failed');
            }

            const data = await response.json();
            console.log('Ingestion response:', data);

            // Mark ingested sources and unselect them
            sources.forEach(s => {
                if (s.selected) {
                    s.ingested = true;
                    s.selected = false;
                }
            });
            renderSources();

            // Notify user of success
            appendMessage(`Successfully ingested ${selectedUrls.length} sources into the Wiki!`, 'system-msg');
            refreshProjectStatus(); // Refresh the table after ingestion
            
        } catch (error) {
            console.error('Ingestion error:', error);
            alert(`Error during ingestion: ${error.message}`);
        } finally {
            ingestBtn.innerHTML = originalContent;
            ingestBtn.disabled = false;
            ingestBtn.classList.remove('loading');
        }
    });

    // --- Auto Ingest Logic ---
    if (autoIngestBtn) {
        autoIngestBtn.addEventListener('click', async () => {
            const originalContent = autoIngestBtn.innerHTML;
            autoIngestBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Auto Ingest';
            autoIngestBtn.disabled = true;

            try {
                const response = await fetch(`${API_BASE_URL}/auto-ingest-weekly`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    throw new Error(errorData.error || 'Auto ingestion failed');
                }

                const data = await response.json();
                console.log('Auto Ingest response:', data);

                if (data.results && data.results.length > 0) {
                    const successCount = data.results.filter(r => r.success).length;
                    appendMessage(`Auto Ingestion completed. Processed ${successCount} out of ${data.results.length} URLs.`, 'system-msg');
                    refreshProjectStatus();
                } else {
                    appendMessage('Auto Ingestion completed but no current week URLs were found or processed.', 'system-msg');
                }

            } catch (error) {
                console.error('Auto Ingestion error:', error);
                alert(`Error during auto ingestion: ${error.message}`);
            } finally {
                autoIngestBtn.innerHTML = originalContent;
                autoIngestBtn.disabled = false;
            }
        });
    }

    // --- Right Panel: Chat Logic ---

    // Toggle Dropdown Menu
    if (chatOptionsBtn) {
        chatOptionsBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            chatOptionsMenu.classList.toggle('hidden');
        });
    }

    // Close menu when clicking outside
    document.addEventListener('click', () => {
        if (chatOptionsMenu) chatOptionsMenu.classList.add('hidden');
    });

    // Handle Clear Chat
    if (menuClearBtn) {
        menuClearBtn.addEventListener('click', () => {
            chatMessages.innerHTML = '';

            const welcomeHtml = `
                <div class="welcome-view">
                    <div class="logo-icon">⚖️</div>
                    <h1 id="welcome-title">Knowledge Base Chat</h1>
                    <div class="source-count"><span id="active-source-count">${sources.filter(s => s.selected).length}</span> sources selected</div>

                    <div class="welcome-text">
                        <p>Welcome to the Confluence Knowledge Chat. Add Confluence Wiki URLs in the left panel, select the ones you want to use as context, and ask questions below.</p>
                        <p>The internal enterprise LLM will analyze the selected documents and provide an answer.</p>
                    </div>
                </div>
            `;
            chatMessages.innerHTML = welcomeHtml;
            updateSelectedCount(); // Refresh the counter in the new welcome view
        });
    }

    // Handle Export Chat
    const handleExport = () => {
        const messages = Array.from(chatMessages.querySelectorAll('.message'));
        if (messages.length === 0 || (messages.length === 1 && messages[0].classList.contains('welcome-view'))) {
            alert("No messages to export.");
            return;
        }

        let exportText = `--- Chat Export (${new Date().toLocaleString()}) ---\n\n`;

        messages.forEach(msg => {
            if (msg.classList.contains('welcome-view')) return;

            if (msg.classList.contains('user-msg')) {
                exportText += `[User]: ${msg.innerText.trim()}\n\n`;
            } else if (msg.classList.contains('llm-msg')) {
                if (msg.querySelector('.loading-dots')) return;
                exportText += `[LLM]: ${msg.innerText.trim()}\n\n`;
            } else if (msg.classList.contains('system-msg')) {
                exportText += `[System]: ${msg.innerText.trim()}\n\n`;
            }
        });

        const blob = new Blob([exportText], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `chat_export_${new Date().getTime()}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    };

    if (menuExportBtn) menuExportBtn.addEventListener('click', handleExport);
    if (exportBtn) exportBtn.addEventListener('click', handleExport); // Fallback

    chatInput.addEventListener('input', function () {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight) + 'px';

        if (this.value.trim().length > 0) {
            sendMsgBtn.classList.add('active');
        } else {
            sendMsgBtn.classList.remove('active');
        }
    });

    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMsgBtn.click();
        }
    });

    sendMsgBtn.addEventListener('click', async () => {
        const question = chatInput.value.trim();
        if (!question) return;

        // ── (매핑 수정) prefix 감지 ──────────────────────────────────────
        if (question.startsWith('(매핑 수정)')) {
            const currentWelcome = chatMessages.querySelector('.welcome-view');
            if (currentWelcome) currentWelcome.style.display = 'none';

            appendMessage(question, 'user-msg');
            chatInput.value = '';
            chatInput.style.height = 'auto';
            sendMsgBtn.classList.remove('active');

            const loadingId = appendLoadingIndicator();
            try {
                const response = await fetch(`${API_BASE_URL}/remap`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: question })
                });

                const data = await response.json();
                const loadingEl = document.getElementById(loadingId);
                if (loadingEl) loadingEl.remove();

                if (!response.ok) {
                    appendMessage(`❌ 매핑 수정 실패: ${data.error || '알 수 없는 오류'}`, 'system-msg remap-error');
                    return;
                }

                // Build a rich result message
                const movedList = (data.movedNodes || [])
                    .map(n => `  • <strong>${n.node_id}</strong>: [${n.from}] → [${n.to}]`)
                    .join('<br>');
                const fileList = (data.changedFiles || [])
                    .map(f => `  📄 ${f}`)
                    .join('<br>');

                const resultHtml = `
                    <div class="remap-result">
                        <div class="remap-result-header">
                            <i class="fa-solid fa-arrows-rotate"></i> 매핑 수정 완료
                        </div>
                        <div class="remap-result-summary">${data.summary || '수정이 완료되었습니다.'}</div>
                        ${movedList ? `<div class="remap-result-section"><strong>이동된 노드:</strong><br>${movedList}</div>` : ''}
                        ${fileList ? `<div class="remap-result-section"><strong>수정된 파일:</strong><br>${fileList}</div>` : ''}
                    </div>
                `;
                appendRichMessage(resultHtml, 'system-msg remap-success');
                refreshProjectStatus(); // Refresh dashboard after remap
            } catch (error) {
                const loadingEl = document.getElementById(loadingId);
                if (loadingEl) loadingEl.remove();
                appendMessage(`❌ 매핑 수정 오류: ${error.message}`, 'system-msg remap-error');
            }
            return; // Skip normal chat flow
        }
        // ── 일반 채팅 흐름 ───────────────────────────────────────────────

        const selectedUrls = sources.filter(s => s.selected).map(s => s.url);

        const currentWelcome = chatMessages.querySelector('.welcome-view');
        if (currentWelcome) {
            currentWelcome.style.display = 'none';
        }

        appendMessage(question, 'user-msg');

        chatInput.value = '';
        chatInput.style.height = 'auto';
        sendMsgBtn.classList.remove('active');

        const loadingId = appendLoadingIndicator();

        try {
            const response = await fetch(`${API_BASE_URL}/chat`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question, selectedUrls })
            });

            if (!response.ok) {
                throw new Error('Failed to get answer from LLM');
            }

            const data = await response.json();
            const loadingEl = document.getElementById(loadingId);
            if (loadingEl) loadingEl.remove();

            appendMessage(data.answer, 'llm-msg');

        } catch (error) {
            const loadingEl = document.getElementById(loadingId);
            if (loadingEl) loadingEl.remove();
            appendMessage(`Error: ${error.message}. Please try again.`, 'llm-msg');
        }
    });

    function appendMessage(text, className) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${className}`;
        msgDiv.innerHTML = text.replace(/\n/g, '<br>');
        chatMessages.appendChild(msgDiv);
        scrollToBottom();
    }

    function appendRichMessage(html, className) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${className}`;
        msgDiv.innerHTML = html;
        chatMessages.appendChild(msgDiv);
        scrollToBottom();
    }

    function appendLoadingIndicator() {
        const id = 'loading-' + Date.now();
        const msgDiv = document.createElement('div');
        msgDiv.className = `message llm-msg`;
        msgDiv.id = id;
        msgDiv.innerHTML = `
            <div class="loading-dots">
                <div class="dot"></div>
                <div class="dot"></div>
                <div class="dot"></div>
            </div>
        `;
        chatMessages.appendChild(msgDiv);
        scrollToBottom();
        return id;
    }

    // --- Middle Panel: Project Status Logic ---
    const refreshStatusBtn = document.getElementById('refresh-status-btn');
    const statusBody = document.getElementById('status-body');

    async function refreshProjectStatus() {
        if (!statusBody) return;

        const originalIcon = refreshStatusBtn.innerHTML;
        refreshStatusBtn.innerHTML = '<i class="fa-solid fa-rotate fa-spin"></i>';
        refreshStatusBtn.disabled = true;

        try {
            // Use absolute path and v3 POST endpoint
            const apiPath = `${window.location.origin}${API_BASE_URL}/v3/project-status`;
            const response = await fetch(apiPath, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' }
            });
            
            const contentType = response.headers.get("content-type");
            if (!contentType || !contentType.includes("application/json")) {
                const text = await response.text();
                console.error('Non-JSON response received:', text);
                throw new Error(`Server returned HTML instead of JSON. (Status: ${response.status})\nURL: ${apiPath}\nResponse Preview: ${text.substring(0, 100)}`);
            }

            const data = await response.json();
            if (!response.ok) throw new Error(data.details || data.error || 'Failed to fetch project status');
            
            renderStatusTable(data);
        } catch (error) {
            console.error('Status fetch error:', error);
            statusBody.innerHTML = `<tr><td colspan="4" class="empty-msg">Failed to load status: ${error.message}</td></tr>`;
        } finally {
            refreshStatusBtn.innerHTML = originalIcon;
            refreshStatusBtn.disabled = false;
        }
    }

    function renderStatusTable(data) {
        statusBody.innerHTML = '';
        
        if (data.length === 0) {
            statusBody.innerHTML = '<tr><td colspan="4" class="empty-msg">No wiki data available.</td></tr>';
            return;
        }

        data.forEach((item, index) => {
            const tr = document.createElement('tr');
            
            const statusClass = `status-${item.status.toLowerCase()}`;
            
            // tr.innerHTML rendering logic...

            tr.innerHTML = `
                <td><strong>${item.group}</strong></td>
                <td>
                    <span class="status-badge ${statusClass}">${item.status}</span>
                </td>
                <td>
                    <button class="expand-btn-small" data-target="status-${index}"><i class="fa-solid fa-magnifying-glass"></i> View</button>
                </td>
                <td>
                    <button class="expand-btn-small" data-target="issue-${index}"><i class="fa-solid fa-circle-exclamation"></i> View</button>
                </td>
            `;
            statusBody.appendChild(tr);

            // Detail Rows (hidden by default)
            // 1. Group Status Detail
            const statusDetailTr = document.createElement('tr');
            statusDetailTr.className = 'detail-row hidden';
            statusDetailTr.id = `status-${index}`;
            
            // ── Hierarchical status renderer ──────────────────────────────
            // Groups bullets by subtask heading: lines starting with (A-xx) or (G-xx)
            // become titled "chips"; subsequent lines become inline summary badges.
            const renderStatusHierarchy = (text, fallback) => {
                const raw = text || fallback;
                const lines = raw.split('\n').map(l => l.trim()).filter(l => l.length > 0);

                if (lines.length === 0) return `<p class="detail-note">${fallback}</p>`;

                // Detect lines that are subtask headings: start with (A-, (G-, or ### (A-
                const headingRe = /^(?:###\s*)?\((A|G)-\d+\)/;

                let html = '';
                let currentGroup = null;   // { title, bullets[] }
                const groups = [];
                const orphans = [];        // bullets not under any heading

                lines.forEach(line => {
                    // Strip leading bullet chars
                    const clean = line.replace(/^[•\-\*]\s*/, '').replace(/^###\s*/, '').trim();
                    if (headingRe.test(clean)) {
                        currentGroup = { title: clean, bullets: [] };
                        groups.push(currentGroup);
                    } else if (currentGroup) {
                        currentGroup.bullets.push(clean);
                    } else {
                        orphans.push(clean);
                    }
                });

                // Render orphan bullets (no subtask heading found) as plain list
                if (groups.length === 0) {
                    return lines.map(l => {
                        const c = l.replace(/^[•\-\*]\s*/, '').trim();
                        return `<li class="status-bullet">${c}</li>`;
                    }).join('');
                }

                // Render grouped view
                groups.forEach(g => {
                    // Truncate summary: first non-empty bullet, max 80 chars
                    const summary = g.bullets.length > 0
                        ? g.bullets[0].replace(/\*\*(.*?)\*\*/g, '$1').substring(0, 90) + (g.bullets[0].length > 90 ? '…' : '')
                        : '';

                    html += `
                        <li class="status-group-item">
                            <span class="subtask-chip">${g.title}</span>
                            ${summary ? `<span class="subtask-summary">${summary}</span>` : ''}
                            ${g.bullets.length > 1 ? `
                                <ul class="subtask-detail-list">
                                    ${g.bullets.slice(1).map(b => `<li>${b.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')}</li>`).join('')}
                                </ul>` : ''}
                        </li>`;
                });

                // Append orphans at top if any
                if (orphans.length > 0) {
                    html = orphans.map(o => `<li class="status-bullet orphan">${o}</li>`).join('') + html;
                }

                return html;
            };

            // Plain bullets renderer (for issues panel — unchanged)
            const renderBullets = (text, fallback) => {
                const str = text || fallback;
                return str.split('\n')
                    .filter(l => l.trim().length > 0)
                    .map(l => l.startsWith('•')
                        ? `<li>${l.substring(1).trim()}</li>`
                        : `<p class="detail-note">${l}</p>`
                    ).join('');
            };

            statusDetailTr.innerHTML = `
                <td colspan="4">
                    <div class="detail-content">
                        <h4><i class="fa-solid fa-chart-line"></i> ${item.group || '알 수 없는 그룹'} 주요 현황</h4>
                        <ul class="detail-bullets status-hierarchy">${renderStatusHierarchy(item.groupStatus, '현황 정보가 없습니다.')}</ul>
                    </div>
                </td>
            `;
            statusBody.appendChild(statusDetailTr);

            // 2. Critical Issues Detail
            const issueDetailTr = document.createElement('tr');
            issueDetailTr.className = 'detail-row hidden';
            issueDetailTr.id = `issue-${index}`;
            
            issueDetailTr.innerHTML = `
                <td colspan="4">
                    <div class="detail-content danger-box">
                        <h4><i class="fa-solid fa-triangle-exclamation"></i> 핵심 이슈</h4>
                        <ul class="detail-bullets">${renderBullets(item.criticalIssues, '핵심 이슈 정보가 없습니다.')}</ul>
                    </div>
                </td>
            `;
            statusBody.appendChild(issueDetailTr);
        });

        // Event listeners for expand buttons
        document.querySelectorAll('.expand-btn-small').forEach(btn => {
            btn.addEventListener('click', () => {
                const targetId = btn.getAttribute('data-target');
                const detailRow = document.getElementById(targetId);
                
                detailRow.classList.toggle('hidden');
                btn.classList.toggle('active');
            });
        });
    }

    if (refreshStatusBtn) {
        refreshStatusBtn.addEventListener('click', refreshProjectStatus);
    }

    // Initialize status on load
    refreshProjectStatus();

    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }
    async function loadRawFiles() {
        try {
            const response = await fetch(`${API_BASE_URL}/v3/raw-files`);
            if (!response.ok) throw new Error('Failed to fetch raw files');
            const rawFiles = await response.json();
            
            rawFiles.forEach(file => {
                if (!sources.some(s => s.url === file.url)) {
                    sources.push({
                        id: 'raw-' + file.title,
                        url: file.url,
                        title: file.title,
                        selected: false,
                        isRaw: true
                    });
                }
            });
            renderSources();
        } catch (error) {
            console.error('Error loading raw files:', error);
        }
    }

    // loadRawFiles(); - Removed as per user request to start with empty source list
});
