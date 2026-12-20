const path = require('path');
const fs = require('fs');
const wikiService = require('./wikiService');
const csvService = require('./csvService');

async function runBulkIngest() {
    try {
        console.log("========================================");
        console.log("  Starting Node.js Bulk Ingestion JS   ");
        console.log("========================================");

        // 1. Gather all files from raw/ directory
        const rawDir = path.join(__dirname, 'raw');
        if (!fs.existsSync(rawDir)) {
            console.log("raw/ directory does not exist.");
            return;
        }

        const files = fs.readdirSync(rawDir);
        const txtFiles = files.filter(f => f.endsWith('.txt'));
        const csvFiles = files.filter(f => f.endsWith('.csv'));

        console.log(`Found ${txtFiles.length} TXT files and ${csvFiles.length} CSV files in raw/.`);

        const allSources = [];
        
        // 2. Load and parse TXT files
        for (const file of txtFiles) {
            const filePath = path.join(rawDir, file);
            const content = fs.readFileSync(filePath, 'utf8');
            const stat = fs.statSync(filePath);
            
            let lastModified = stat.mtime.toISOString().substring(0, 10);
            const matchYYYYMMDD = file.match(/(20\d{2})(\d{2})(\d{2})/);
            const matchHyphen = file.match(/(20\d{2}-\d{2}-\d{2})/);
            if (matchHyphen) {
                lastModified = matchHyphen[1];
            } else if (matchYYYYMMDD) {
                lastModified = `${matchYYYYMMDD[1]}-${matchYYYYMMDD[2]}-${matchYYYYMMDD[3]}`;
            }

            allSources.push({
                title: file.replace('.txt', ''),
                snippet: content.substring(0, 100).replace(/\n/g, ' ') + '...',
                url: `raw://${file}`,
                text: content,
                lastModified: lastModified
            });
        }

        // 3. Load and parse CSV files (Special handling)
        const resourceCsvs = [];
        for (const file of csvFiles) {
            const filePath = path.join(rawDir, file);
            // Re-use parseCSV logic to guess headers/records and budget vs non-budget
            let fileName = file;
            try {
                // simple normalization similar to server.js
                fileName = fileName.normalize('NFC');
            } catch (e) {}

            const parsed = await csvService.parseCSV(filePath, fileName);
            const { text, isResourceData, projectColumn, headers, records } = parsed;

            let lastModified = fs.statSync(filePath).mtime.toISOString().substring(0, 10);
            const matchYYYYMMDD = fileName.match(/(20\d{2})(\d{2})(\d{2})/);
            const matchHyphen = fileName.match(/(20\d{2}-\d{2}-\d{2})/);
            if (matchHyphen) {
                lastModified = matchHyphen[1];
            } else if (matchYYYYMMDD) {
                lastModified = `${matchYYYYMMDD[1]}-${matchYYYYMMDD[2]}-${matchYYYYMMDD[3]}`;
            }

            const csvSrc = {
                title: fileName,
                text,
                url: `local://${fileName}`,
                isResourceData: isResourceData || false,
                projectColumn: projectColumn || null,
                headers: headers || [],
                records: records || [],
                lastModified: lastModified
            };

            allSources.push(csvSrc);
            
            if (csvSrc.isResourceData) {
                resourceCsvs.push(csvSrc);
            }
        }

        // 4. Standard ingestion for standard sources
        const standardSources = allSources.filter(src => !src.isResourceData);
        if (standardSources.length > 0) {
            console.log(`\n--- [Step 1] Running Main Ingestion Pipeline for ${standardSources.length} sources ---`);
            const result = await wikiService.processIngestion(standardSources);
            console.log(`Main Ingestion modified ${result.files_to_update ? result.files_to_update.length : 0} files.`);
        }

        // 5. Special handling for resource data (CSV/Wiki/TXT)
        const resourceSources = allSources.filter(src => {
            if (src.isResourceData !== undefined) return src.isResourceData;
            return csvService.isBudgetOrResourceCSV([src.title]);
        });
        
        if (resourceSources.length > 0) {
            console.log(`\n--- [Step 2] Processing ${resourceSources.length} Resource Files (Budget/Resource Sections) ---`);
            for (const src of resourceSources) {
                console.log(`[Resource Ingest] Processing: ${src.title}`);
                await wikiService.processCSVResourceIngestion(src);
            }
        }

        console.log("\n========================================");
        console.log("      Bulk Ingestion Completed          ");
        console.log("========================================");

    } catch (error) {
        console.error("Bulk ingestion failed:", error);
        process.exit(1);
    }
}

runBulkIngest();
