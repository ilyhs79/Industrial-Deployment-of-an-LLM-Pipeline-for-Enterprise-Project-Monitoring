const axios = require('axios');
const cheerio = require('cheerio');
const https = require('https');

const agent = new https.Agent({
    rejectUnauthorized: false
});

const axiosInstance = axios.create({
    httpsAgent: agent
});

// Dynamic domain retrieval
const getDomain = () => process.env.CONFLUENCE_DOMAIN || "https://confluence.example.com";

const getHeaders = () => {
    const token = process.env.CONFLUENCE_API_TOKEN;
    return {
        'Accept': 'application/json',
        'Authorization': `Bearer ${token}`
    };
};

function extractPageIdFromUrl(url) {
    let match = url.match(/pageId=(\d+)/);
    if (match) return match[1];

    match = url.match(/viewpage\.action\?pageId=(\d+)/);
    if (match) return match[1];

    match = url.match(/\/spaces\/[^\/]+\/pages\/(\d+)/);
    if (match) return match[1];

    match = url.match(/\/rest\/api\/content\/(\d+)/);
    if (match) return match[1];

    return null;
}

/**
 * Fallback Layer 3: Extract and decode title from URL slug
 */
function extractTitleFromUrlSlug(url) {
    try {
        const urlObj = new URL(url);
        const pathParts = urlObj.pathname.split('/').filter(p => p.length > 0);
        const pageId = extractPageIdFromUrl(url);

        // Usually, the title is the last part if it contains more than just a number
        const lastPart = pathParts[pathParts.length - 1];
        if (lastPart && isNaN(lastPart) && !lastPart.includes('action')) {
            return decodeURIComponent(lastPart.replace(/\+/g, ' '));
        }

        // Check if title is the part after pageId
        const pagesIdx = pathParts.findIndex(p => p === 'pages');
        if (pagesIdx !== -1 && pathParts[pagesIdx + 2]) {
            const potentialTitle = pathParts[pagesIdx + 2];
            if (!potentialTitle.includes('action')) {
                return decodeURIComponent(potentialTitle.replace(/\+/g, ' '));
            }
        }

        return pageId ? `Confluence Page ${pageId}` : "Untitled Document";
    } catch (e) {
        return "Untitled Document";
    }
}

function isSSORedirect(data) {
    if (typeof data !== 'string') return false;
    return data.includes('idp.example.com') ||
        data.includes('SAMLRequest') ||
        data.includes('login.jsp') ||
        data.includes('atlassian-authentication-plugin');
}

async function fetchPageTitle(url) {
    const pageId = extractPageIdFromUrl(url);
    const urlSlugTitle = extractTitleFromUrlSlug(url);

    // Layer 1: REST API
    if (pageId) {
        let origin;
        try {
            origin = new URL(url).origin;
        } catch {
            origin = getDomain();
        }
        const apiUrl = `${origin}/rest/api/content/${pageId}`;
        const headersConfig = getHeaders();

        try {
            console.log(`[Layer 1] Requesting API: ${apiUrl}`);
            const response = await axiosInstance.get(apiUrl, {
                headers: headersConfig,
                timeout: 5000
            });
            if (response.data && response.data.title) {
                console.log(`[Layer 1 SUCCESS] Title: ${response.data.title}`);
                return response.data.title;
            }
        } catch (error) {
            console.error(`[Layer 1 FAILED] ${apiUrl}:`, error.message);
        }
    }

    // Layer 2: HTML Scraping Fallback
    try {
        console.log(`[Layer 2] Scraping HTML: ${url}`);
        const fbResponse = await axiosInstance.get(url, {
            headers: getHeaders(),
            timeout: 5000
        });

        if (isSSORedirect(fbResponse.data)) {
            console.warn(`[Layer 2 SSO] Detected redirect for ${url}`);
        } else {
            const $ = cheerio.load(fbResponse.data);
            const scrapedTitle = $('#title-text').text().trim() ||
                $('.wiki-content h1').first().text().trim() ||
                $('meta[name="ajs-page-title"]').attr('content') ||
                $('title').text().trim();

            if (scrapedTitle && scrapedTitle !== "Untitled Document" && !scrapedTitle.includes('Login')) {
                console.log(`[Layer 2 SUCCESS] Title: ${scrapedTitle}`);
                return scrapedTitle;
            }
            console.warn(`[Layer 2 EMPTY] No title found in HTML`);
        }
    } catch (e) {
        console.error(`[Layer 2 FAILED] ${url}:`, e.message);
    }

    // Layer 3: URL Slug Fallback
    console.log(`[Layer 3] Decoded Slug Title: ${urlSlugTitle}`);
    const finalTitle = urlSlugTitle || "Untitled Document";
    console.log(`[FINAL TITLE] ${finalTitle}`);
    return finalTitle;
}

async function fetchPageContent(url) {
    const pageId = extractPageIdFromUrl(url);
    const title = await fetchPageTitle(url);

    // Layer 1: REST API
    if (pageId) {
        let origin;
        try {
            origin = new URL(url).origin;
        } catch {
            origin = getDomain();
        }

        // Strategy A: Standard REST API
        const apiUrl = `${origin}/rest/api/content/${pageId}?expand=body.storage,version`;
        try {
            console.log(`[Layer 1A] Requesting API: ${apiUrl}`);
            const response = await axiosInstance.get(apiUrl, {
                headers: getHeaders(),
                timeout: 5000
            });
            const storageHtml = response.data.body?.storage?.value || "";
            const $ = cheerio.load(storageHtml);
            
            // Add newlines after block elements to preserve structure
            $('p, div, br, li, tr, h1, h2, h3, h4, h5, h6').each((i, el) => {
                $(el).after('\n');
            });

            const text = $.text().trim().replace(/[ \t]+/g, ' ').replace(/\n\s*\n/g, '\n\n');
            let lastModified = null;
            if (response.data.version && response.data.version.when) {
                lastModified = response.data.version.when.substring(0, 10);
            }
            
            // Override with date from title if available (e.g. "20260127 Weekly Agenda")
            const titleText = response.data.title || title;
            const matchYYYYMMDD = titleText.match(/(20\d{2})(\d{2})(\d{2})/);
            const matchHyphen = titleText.match(/(20\d{2}-\d{2}-\d{2})/);
            if (matchHyphen) {
                lastModified = matchHyphen[1];
            } else if (matchYYYYMMDD) {
                lastModified = `${matchYYYYMMDD[1]}-${matchYYYYMMDD[2]}-${matchYYYYMMDD[3]}`;
            }

            return { title: titleText, url, text, lastModified };
        } catch (error) {
            console.error(`[Layer 1A FAILED] ${apiUrl}:`, error.message);
        }

        // Strategy B: viewsource.action (Proven workaround for 401 in this env)
        const sourceUrl = `${origin}/pages/viewsource.action?pageId=${pageId}`;
        try {
            console.log(`[Layer 1B] Requesting View Source: ${sourceUrl}`);
            const response = await axiosInstance.get(sourceUrl, {
                headers: getHeaders(),
                timeout: 5000
            });

            if (response.status === 200 && !isSSORedirect(response.data)) {
                const $ = cheerio.load(response.data);
                // In viewsource.action, the content is usually in a <textarea> or <code> block
                const sourceText = $('textarea#viewsource, .wiki-content').text().trim();
                if (sourceText) {
                    console.log(`[Layer 1B SUCCESS] Extracted ${sourceText.length} chars`);
                    return { title, url, text: sourceText };
                }
            }
        } catch (error) {
            console.error(`[Layer 1B FAILED] ${sourceUrl}:`, error.message);
        }
    }

    // Layer 2: HTML Scraping Fallback
    try {
        const response = await axiosInstance.get(url, {
            headers: getHeaders(),
            timeout: 5000
        });

        if (isSSORedirect(response.data)) {
            return {
                title,
                url,
                text: "Failed to fetch full content due to SSO redirect. Only title could be extracted from URL."
            };
        }

        const $ = cheerio.load(response.data);
        $('script, style, .ia-secondary-content, #comments-section').remove();
        
        // Add newlines after block elements to preserve structure
        $('p, div, br, li, tr, h1, h2, h3, h4, h5, h6').each((i, el) => {
            $(el).after('\n');
        });

        const text = ($('#main-content').text() || $('body').text()).trim().replace(/[ \t]+/g, ' ').replace(/\n\s*\n/g, '\n\n');

        let lastModified = null;
        const metaDate = $('meta[name="ajs-page-last-modified"]').attr('content') || $('time').attr('datetime');
        if (metaDate) {
            try {
                lastModified = new Date(metaDate).toISOString().substring(0, 10);
            } catch (e) {
                lastModified = metaDate;
            }
        }
        
        // Override with date from title if available
        const matchYYYYMMDD = title.match(/(20\d{2})(\d{2})(\d{2})/);
        const matchHyphen = title.match(/(20\d{2}-\d{2}-\d{2})/);
        if (matchHyphen) {
            lastModified = matchHyphen[1];
        } else if (matchYYYYMMDD) {
            lastModified = `${matchYYYYMMDD[1]}-${matchYYYYMMDD[2]}-${matchYYYYMMDD[3]}`;
        }

        return { title, url, text, lastModified };
    } catch (error) {
        console.error(`[HTML Content Error] ${url}:`, error.message);
        return {
            title,
            url,
            text: `Failed to fetch full content: ${error.message}`,
            lastModified: null
        };
    }
}

async function fetchMultiplePagesContent(urls) {
    const promises = urls.map(url => fetchPageContent(url));
    return await Promise.all(promises);
}

async function fetchChildPages(pageId) {
    if (!pageId) return [];

    let origin = getDomain();
    const apiUrl = `${origin}/rest/api/content/${pageId}/child/page`;

    try {
        console.log(`[Child Pages] Requesting API: ${apiUrl}`);
        const response = await axiosInstance.get(apiUrl, {
            headers: getHeaders(),
            timeout: 5000
        });

        if (response.data && response.data.results) {
            return response.data.results.map(page => {
                // Ensure URL is absolute
                let pageUrl = page._links?.webui || `/pages/viewpage.action?pageId=${page.id}`;
                if (!pageUrl.startsWith('http')) {
                    pageUrl = `${origin}${pageUrl}`;
                }
                return {
                    id: page.id,
                    title: page.title,
                    url: pageUrl
                };
            });
        }
    } catch (error) {
        console.error(`[Child Pages FAILED] ${apiUrl}:`, error.message);
    }
    return [];
}

module.exports = {
    fetchPageTitle,
    fetchPageContent,
    fetchMultiplePagesContent,
    fetchChildPages
};
