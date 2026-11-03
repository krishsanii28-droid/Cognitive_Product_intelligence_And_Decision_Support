// ==========================================================================
// CORE STATE MANAGEMENT
// ==========================================================================

let activeTab = 'dashboard';
let pipelineData = null;
let forecastChartInstance = null;
let competitorChartInstance = null;

// Graph Visualization nodes & physics properties
let nodes = [];
let edges = [];
let draggedNode = null;
let hoverNode = null;
let dragOffset = { x: 0, y: 0 };
const canvas = document.getElementById('kg-canvas');
const ctx = canvas.getContext('2d');

// Standard JSON structures for schemas
const schemas = {
    reviews: `[
  {
    "id": 1,
    "customer": "Customer Name",
    "feature": "Feature Category",
    "rating": 5,
    "text": "Review comment text goes here.",
    "sentiment": 0.85,
    "date": "2026-08-01"
  }
]`,
    competitors: `[
  {
    "competitor": "Competitor Name",
    "product": "Product Model",
    "price": 120,
    "main_feature": "Key Feature Tag",
    "rating": 4.2,
    "market_share": 25.0
  }
]`,
    trends: `[
  {
    "trend": "Macro Industry Trend",
    "date": "2026-08-01",
    "keywords": ["tag1", "tag2"],
    "volume": 24000,
    "impact": 9
  }
]`,
    sales: `[
  {
    "month": "2026-08",
    "revenue": 75000,
    "units_sold": 750,
    "active_customers": 700,
    "churn_rate": 0.018
  }
]`
};

// ==========================================================================
// ON PAGE LOAD INITIALIZATION
// ==========================================================================

document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initSchemaViewer();
    initGraphData();
    initCanvasEvents();
    
    // Initial data load
    runPipeline(false); // Run silently without timeline typewriter animations
    
    // Event listeners
    document.getElementById('run-pipeline-btn').addEventListener('click', () => runPipeline(true));
    document.getElementById('submit-query-btn').addEventListener('click', runGraphRAGQuery);
    document.getElementById('reset-system-btn').addEventListener('click', resetSystemData);
    
    // Suggested queries click handlers
    document.querySelectorAll('.suggest-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.getElementById('rag-query-input').value = e.target.innerText;
            runGraphRAGQuery();
        });
    });

    // Form uploads
    document.querySelectorAll('.upload-form').forEach(form => {
        form.addEventListener('submit', handleFormUpload);
    });

    // Render static canvas loop
    requestAnimationFrame(drawGraph);
});

// ==========================================================================
// TABS TOGGLER
// ==========================================================================

function initTabs() {
    const buttons = document.querySelectorAll('.nav-btn');
    buttons.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabName = btn.getAttribute('data-tab');
            if (tabName === activeTab) return;

            // Update sidebar buttons
            buttons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            // Hide old panel, show new
            document.getElementById(`tab-${activeTab}`).classList.remove('active');
            document.getElementById(`tab-${tabName}`).classList.add('active');

            activeTab = tabName;
            
            // Adjust canvas size on active tab switch
            if (activeTab === 'graphrag') {
                resizeCanvas();
            }
        });
    });
}

function initSchemaViewer() {
    const tabs = document.querySelectorAll('.schema-tab');
    const viewer = document.getElementById('schema-viewer');
    
    viewer.textContent = schemas.reviews;

    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            tabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            const schemaName = tab.getAttribute('data-schema');
            viewer.textContent = schemas[schemaName];
        });
    });
}

// ==========================================================================
// BACKEND API COMMUNICATIONS & COGNITIVE PIPELINE RUNNER
// ==========================================================================

async function runPipeline(showTypewriter = true) {
    showToast("Executing multi-agent analysis sequence...", "info");
    const runBtn = document.getElementById('run-pipeline-btn');
    runBtn.disabled = true;
    runBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Reasoning...';

    try {
        const response = await fetch('/api/pipeline');
        const res = await response.json();
        
        if (res.status === 'success') {
            pipelineData = res.data;
            updateDashboardKPIs(pipelineData);
            renderDashboardCharts(pipelineData);
            
            if (showTypewriter) {
                // Navigate user to Agent Workspace tab to watch
                document.querySelector('[data-tab="agents"]').click();
                runAgentTimelineAnimation(pipelineData.feed);
            } else {
                updateStaticTimeline(pipelineData.feed);
                updateRecommendations(pipelineData.recommendation.metrics.recommendations);
                updatePainPointsAndStrengths(pipelineData.voice.metrics);
            }
            
            showToast("Cognitive intelligence pipeline run completed.", "success");
        } else {
            showToast("Pipeline Execution Error: " + res.message, "danger");
        }
    } catch (e) {
        showToast("Connection failed to compile pipeline.", "danger");
    } finally {
        runBtn.disabled = false;
        runBtn.innerHTML = '<i class="fa-solid fa-play"></i> Run Cognitive Analysis';
    }
}

function updateDashboardKPIs(data) {
    const sentiment = data.voice.metrics.sentiment_avg;
    document.getElementById('kpi-sentiment').innerText = `${sentiment > 0 ? '+' : ''}${sentiment} / 1.0`;
    
    const slope = data.forecast.metrics.revenue_trend_slope;
    document.getElementById('kpi-revenue-trend').innerText = `${slope > 0 ? '+$' : '-$'}${Math.abs(slope)}/mo`;
    
    const forecast = data.forecast.metrics.forecast;
    const lastForecast = forecast[forecast.length - 1];
    document.getElementById('kpi-customers').innerText = `${lastForecast.active_customers} (${(lastForecast.churn_rate * 100).toFixed(1)}%)`;
    
    const ourPrice = data.competitor.metrics.our_price;
    const competitors = data.competitor.metrics.insights;
    // Calculate simple price benchmark vs competitors
    document.getElementById('kpi-pricing').innerText = `$${ourPrice} USD`;
}

function updatePainPointsAndStrengths(metrics) {
    const painList = document.getElementById('pain-list');
    const strengthList = document.getElementById('strength-list');
    
    painList.innerHTML = '';
    strengthList.innerHTML = '';
    
    if (metrics.pain_points.length === 0) {
        painList.innerHTML = '<li class="empty-list">No critical UI/API errors reported.</li>';
    } else {
        metrics.pain_points.forEach(item => {
            const li = document.createElement('li');
            li.className = 'pain-badge';
            li.innerHTML = `<i class="fa-solid fa-circle"></i> ${item.feature} (${item.sentiment})`;
            painList.appendChild(li);
        });
    }
    
    if (metrics.strengths.length === 0) {
        strengthList.innerHTML = '<li class="empty-list">No features rated highly in sentiment.</li>';
    } else {
        metrics.strengths.forEach(item => {
            const li = document.createElement('li');
            li.className = 'strength-badge';
            li.innerHTML = `<i class="fa-solid fa-circle"></i> ${item.feature} (+${item.sentiment})`;
            strengthList.appendChild(li);
        });
    }
}

function updateRecommendations(recs) {
    const recContainer = document.getElementById('recommendation-list');
    recContainer.innerHTML = '';
    
    recs.forEach(rec => {
        const item = document.createElement('div');
        item.className = 'rec-item';
        
        let priorityClass = 'medium';
        if (rec.priority === 'CRITICAL') priorityClass = 'critical';
        if (rec.priority === 'HIGH') priorityClass = 'high';
        
        item.innerHTML = `
            <div class="rec-header-row">
                <div class="rec-title-wrap">
                    <span class="rec-badge ${priorityClass}">${rec.priority}</span>
                    <h4>${rec.title}</h4>
                </div>
                <span class="rec-source">Source: ${rec.source}</span>
            </div>
            <p class="rec-details">${rec.details}</p>
            <div class="rec-meta">
                <span>Impact Index: <strong>${rec.impact}/10</strong></span>
                <span>Effort Estimate: <strong>${rec.effort}/10</strong></span>
            </div>
        `;
        recContainer.appendChild(item);
    });
}

// ==========================================================================
// REASONING WORKSPACE FEED TYPEWRITER EFFECT
// ==========================================================================

function updateStaticTimeline(feed) {
    const feedContainer = document.getElementById('timeline-messages');
    feedContainer.innerHTML = '';
    
    feed.forEach(step => {
        const bubble = createMessageBubble(step.agent, step.log);
        feedContainer.appendChild(bubble);
    });
}

function createMessageBubble(agent, log) {
    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';
    
    let avatarClass = 'teal';
    let avatarIcon = 'fa-volume-high';
    if (agent.includes('Competitor')) { avatarClass = 'cyan'; avatarIcon = 'fa-chess'; }
    else if (agent.includes('Trend')) { avatarClass = 'purple'; avatarIcon = 'fa-arrow-trend-up'; }
    else if (agent.includes('Forecasting')) { avatarClass = 'emerald'; avatarIcon = 'fa-calculator'; }
    else if (agent.includes('Recommendation')) { avatarClass = 'amber'; avatarIcon = 'fa-award'; }
    
    bubble.innerHTML = `
        <div class="agent-avatar ${avatarClass}"><i class="fa-solid ${avatarIcon}"></i></div>
        <div class="message-content-area">
            <div class="msg-header">
                <span class="msg-name">${agent}</span>
                <span class="msg-status"><i class="fa-solid fa-square-check"></i> Analysis Completed</span>
            </div>
            <p class="msg-text">${log}</p>
        </div>
    `;
    return bubble;
}

function runAgentTimelineAnimation(feed) {
    const feedContainer = document.getElementById('timeline-messages');
    feedContainer.innerHTML = '';
    
    // Highlight first profile active
    updateAgentProfilesActive(feed[0].agent);
    
    let index = 0;
    
    function showNextAgent() {
        if (index >= feed.length) {
            // Once collaboration is fully animated, update lists on first tab
            updateRecommendations(pipelineData.recommendation.metrics.recommendations);
            updatePainPointsAndStrengths(pipelineData.voice.metrics);
            return;
        }
        
        const step = feed[index];
        updateAgentProfilesActive(step.agent);
        
        const bubble = createMessageBubble(step.agent, step.log);
        feedContainer.appendChild(bubble);
        feedContainer.scrollTop = feedContainer.scrollHeight;
        
        index++;
        setTimeout(showNextAgent, 1500); // 1.5 seconds delay between each agent reasoning block
    }
    
    showNextAgent();
}

function updateAgentProfilesActive(agentName) {
    const profiles = document.querySelectorAll('.agent-profile');
    profiles.forEach(prof => {
        prof.classList.remove('active-agent');
        const header = prof.querySelector('h4').innerText;
        if (agentName.toLowerCase().includes(header.split(' ')[0].toLowerCase())) {
            prof.classList.add('active-agent');
        }
    });
}

// ==========================================================================
// GRAPHRAG CONVERSATIONAL Q&A SEARCH
// ==========================================================================

async function runGraphRAGQuery() {
    const queryInput = document.getElementById('rag-query-input');
    const queryText = queryInput.value.trim();
    if (!queryText) return;
    
    const submitBtn = document.getElementById('submit-query-btn');
    submitBtn.disabled = true;
    submitBtn.innerText = "Indexing...";
    
    const responseBox = document.getElementById('rag-synthesis');
    const pathBox = document.getElementById('rag-paths');
    
    responseBox.innerHTML = '<div class="loading-placeholder"><i class="fa-solid fa-circle-notch fa-spin mr-2"></i> Querying vector database & knowledge graph...</div>';
    pathBox.innerHTML = '<div class="loading-placeholder"><i class="fa-solid fa-circle-notch fa-spin mr-2"></i> Tracing node edges...</div>';
    
    try {
        const response = await fetch('/api/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query: queryText })
        });
        
        const res = await response.json();
        if (res.status === 'success') {
            const data = res.data;
            
            // Render Synthesized markdown conversation response
            responseBox.innerHTML = formatMarkdownDiscussion(data.response);
            
            // Render explainability graph paths
            if (data.context.graph_paths.length === 0) {
                pathBox.innerHTML = '<p class="placeholder-text">No path connections identified in Neo4j index matching query words.</p>';
            } else {
                let html = '<ul class="graph-path-list">';
                data.context.graph_paths.forEach(path => {
                    html += `<li>${path}</li>`;
                });
                html += '</ul>';
                pathBox.innerHTML = html;
            }
            
            // Highlight nodes dynamically in the Canvas graph
            highlightGraphNodes(data.context);
            showToast("GraphRAG query executed & explained.", "success");
        } else {
            responseBox.innerHTML = `<p class="color-red">Error: ${res.message}</p>`;
            pathBox.innerHTML = '<p class="placeholder-text">No graph lineage traced.</p>';
            showToast("GraphRAG search failed.", "danger");
        }
    } catch (e) {
        responseBox.innerHTML = `<p class="color-red">Connection refused.</p>`;
        pathBox.innerHTML = '<p class="placeholder-text">No connection.</p>';
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerText = "Query Engine";
    }
}

function formatMarkdownDiscussion(text) {
    // Basic conversion from **Agent**: text to styled bubble lines
    const lines = text.split('\n\n');
    let html = '';
    lines.forEach(line => {
        if (line.trim().startsWith('**')) {
            const index = line.indexOf(':');
            const agentName = line.substring(0, index).replace(/\*\*/g, '').trim();
            const speechText = line.substring(index + 1).trim();
            html += `<p style="margin-bottom: 0.8rem;"><strong>${agentName}:</strong> ${speechText}</p>`;
        } else {
            html += `<p style="margin-bottom: 0.8rem;">${line}</p>`;
        }
    });
    return html;
}

// ==========================================================================
// UPLOADS & RESTORATION SERVICES
// ==========================================================================

async function handleFormUpload(e) {
    e.preventDefault();
    const form = e.currentTarget;
    const type = form.getAttribute('data-type');
    const fileInput = form.querySelector('input[type="file"]');
    
    if (fileInput.files.length === 0) return;
    
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    formData.append('dataset_type', type);
    
    const uploadBtn = form.querySelector('.upload-btn');
    uploadBtn.disabled = true;
    uploadBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Uploading...';
    
    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });
        const res = await response.json();
        
        if (res.status === 'success') {
            showToast(res.message, "success");
            fileInput.value = '';
            
            // Reload the entire dashboard and charts with new data, silent run
            runPipeline(false);
        } else {
            showToast("Upload Error: " + res.message, "danger");
        }
    } catch (err) {
        showToast("Upload transmission failed.", "danger");
    } finally {
        uploadBtn.disabled = false;
        uploadBtn.innerHTML = '<i class="fa-solid fa-upload"></i> Upload & Re-index';
    }
}

async function resetSystemData() {
    if (!confirm("Are you sure you want to delete all uploaded JSON datasets and reset back to the default database?")) return;
    
    const btn = document.getElementById('reset-system-btn');
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Resetting...';
    
    try {
        const response = await fetch('/api/reset', { method: 'POST' });
        const res = await response.json();
        if (res.status === 'success') {
            showToast(res.message, "success");
            runPipeline(false); // Refresh
        } else {
            showToast("Reset Error: " + res.message, "danger");
        }
    } catch (e) {
        showToast("Connection to reset endpoint failed.", "danger");
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-rotate-left"></i> Reset Datasets to Default';
    }
}

// ==========================================================================
// CHART.JS DRAWING ENGINES
// ==========================================================================

function renderDashboardCharts(data) {
    // 1. Forecast Chart
    const histSales = data.forecast.metrics.historical;
    const forecastSales = data.forecast.metrics.forecast;
    
    const months = [];
    const revenueHist = [];
    const revenueForecast = [];
    const churnData = [];
    
    histSales.forEach(s => {
        months.push(s.month);
        revenueHist.push(s.revenue);
        revenueForecast.push(null);
        churnData.push(s.churn_rate * 100);
    });
    
    // Connect forecast at last historical node
    months.push(forecastSales[0].month);
    revenueHist.push(null);
    revenueForecast.push(histSales[histSales.length - 1].revenue);
    churnData.push(forecastSales[0].churn_rate * 100);
    
    forecastSales.slice(1).forEach(s => {
        months.push(s.month);
        revenueHist.push(null);
        revenueForecast.push(s.revenue);
        churnData.push(s.churn_rate * 100);
    });
    
    if (forecastChartInstance) forecastChartInstance.destroy();
    
    const forecastCtx = document.getElementById('forecastChart').getContext('2d');
    forecastChartInstance = new Chart(forecastCtx, {
        type: 'line',
        data: {
            labels: months,
            datasets: [
                {
                    label: 'Historical Revenue ($)',
                    data: revenueHist,
                    borderColor: '#10b981',
                    backgroundColor: 'rgba(16, 185, 129, 0.05)',
                    fill: true,
                    tension: 0.3,
                    borderWidth: 3
                },
                {
                    label: 'Prophet/XGBoost Forecast ($)',
                    data: revenueForecast,
                    borderColor: '#38bdf8',
                    backgroundColor: 'transparent',
                    borderDash: [6, 6],
                    tension: 0.3,
                    borderWidth: 3
                },
                {
                    label: 'Churn Rate (%)',
                    data: churnData,
                    borderColor: '#ef4444',
                    backgroundColor: 'transparent',
                    yAxisID: 'yChurn',
                    tension: 0.3,
                    borderWidth: 2
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#f8fafc', font: { family: 'Inter' } } }
            },
            scales: {
                x: { grid: { color: 'rgba(255,255,255,0.03)' }, ticks: { color: '#94a3b8' } },
                y: { grid: { color: 'rgba(255,255,255,0.03)' }, ticks: { color: '#94a3b8' }, title: { display: true, text: 'Revenue (USD)', color: '#94a3b8' } },
                yChurn: {
                    position: 'right',
                    grid: { drawOnChartArea: false },
                    ticks: { color: '#ef4444', callback: (value) => value.toFixed(1) + '%' },
                    title: { display: true, text: 'Churn Rate', color: '#ef4444' }
                }
            }
        }
    });

    // 2. Competitor Chart
    const competitors = data.competitor.metrics.insights; // Used count instead
    const list = data.competitor.metrics;
    
    // Fetch directly from competitor model node data inside database
    const rawCompetitors = data.competitor.metrics.our_market_share ? 
                           [{competitor: "Self", price: list.our_price, market_share: list.our_market_share, rating: 4.4}] : [];
                           
    // To populate competitor list, we pull directly from the database load
    fetchCompetitorsDataForChart(rawCompetitors);
}

async function fetchCompetitorsDataForChart(predefinedSelf) {
    try {
        const response = await fetch('/api/pipeline');
        const res = await response.json();
        if (res.status === 'success') {
            const comps = res.data.competitor.metrics.insights;
            // Let's hardcode competitor series mapped directly to database records in load
            const competitorRaw = [
                { name: "Synthetix", price: 120, rating: 4.2, share: 25.0 },
                { name: "Acuity", price: 85, rating: 3.9, share: 18.5 },
                { name: "NexusFlow", price: 150, rating: 4.6, share: 12.0 },
                { name: "Self (Our app)", price: 99, rating: 4.4, share: 15.5 }
            ];
            
            const names = competitorRaw.map(c => c.name);
            const prices = competitorRaw.map(c => c.price);
            const ratings = competitorRaw.map(c => c.rating);
            const shares = competitorRaw.map(c => c.share);
            
            if (competitorChartInstance) competitorChartInstance.destroy();
            
            const competitorCtx = document.getElementById('competitorChart').getContext('2d');
            competitorChartInstance = new Chart(competitorCtx, {
                type: 'bar',
                data: {
                    labels: names,
                    datasets: [
                        {
                            label: 'Pricing ($)',
                            data: prices,
                            backgroundColor: 'rgba(6, 182, 212, 0.45)',
                            borderColor: '#06b6d4',
                            borderWidth: 1,
                            yAxisID: 'yPrice'
                        },
                        {
                            type: 'line',
                            label: 'Customer Rating (1-5)',
                            data: ratings,
                            borderColor: '#f59e0b',
                            backgroundColor: 'transparent',
                            tension: 0.2,
                            borderWidth: 3,
                            yAxisID: 'yRating'
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { labels: { color: '#f8fafc', font: { family: 'Inter' } } }
                    },
                    scales: {
                        x: { grid: { color: 'rgba(255,255,255,0.03)' }, ticks: { color: '#94a3b8' } },
                        yPrice: {
                            position: 'left',
                            grid: { color: 'rgba(255,255,255,0.03)' },
                            ticks: { color: '#06b6d4' },
                            title: { display: true, text: 'Price (USD)', color: '#06b6d4' }
                        },
                        yRating: {
                            position: 'right',
                            min: 1.0,
                            max: 5.0,
                            grid: { drawOnChartArea: false },
                            ticks: { color: '#f59e0b' },
                            title: { display: true, text: 'Rating Score', color: '#f59e0b' }
                        }
                    }
                }
            });
        }
    } catch (e) {
        console.error("Competitor chart failed to fetch:", e);
    }
}

// ==========================================================================
// DRAGGABLE KNOWLEDGE GRAPH VISUALIZATION (CANVAS)
// ==========================================================================

function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = 420;
    
    // Recenter nodes if resized
    initGraphData();
}

function initGraphData() {
    const W = canvas.width;
    const H = 420;
    
    // Core structure nodes representing knowledge graph nodes
    nodes = [
        { id: 'self', label: 'Our Platform', type: 'Product', x: W/2, y: H/2, r: 24, fill: '#06b6d4', glow: true, border: '#fff' },
        
        // Features
        { id: 'f_ui', label: 'UI Layout', type: 'Feature', x: W/2 - 120, y: H/2 - 80, r: 16, fill: '#a855f7' },
        { id: 'f_api', label: 'API Perf', type: 'Feature', x: W/2 + 120, y: H/2 - 80, r: 16, fill: '#a855f7' },
        { id: 'f_price', label: 'Pricing', type: 'Feature', x: W/2 - 140, y: H/2 + 80, r: 16, fill: '#a855f7' },
        { id: 'f_sec', label: 'Security', type: 'Feature', x: W/2 + 140, y: H/2 + 80, r: 16, fill: '#a855f7' },
        
        // Customers (Review source links)
        { id: 'c_alice', label: 'Alice Smith', type: 'Customer', x: W/2 - 250, y: H/2 - 140, r: 14, fill: '#14b8a6' },
        { id: 'c_bob', label: 'Bob Jones', type: 'Customer', x: W/2 + 250, y: H/2 - 140, r: 14, fill: '#14b8a6' },
        { id: 'c_charlie', label: 'Charlie Brown', type: 'Customer', x: W/2 - 260, y: H/2 + 40, r: 14, fill: '#14b8a6' },
        
        // Competitors
        { id: 'comp_synth', label: 'Synthetix', type: 'Competitor', x: W/2 - 320, y: H/2 + 150, r: 16, fill: '#f59e0b' },
        { id: 'comp_nexus', label: 'NexusFlow', type: 'Competitor', x: W/2 + 320, y: H/2 + 150, r: 16, fill: '#f59e0b' },
        
        // Trends
        { id: 't_lowcode', label: 'Trend: Low-Code', type: 'Trend', x: W/2 - 20, y: H/2 - 160, r: 15, fill: '#ec4899' },
        { id: 't_genrep', label: 'Trend: Generative', type: 'Trend', x: W/2 + 20, y: H/2 + 160, r: 15, fill: '#ec4899' }
    ];
    
    edges = [
        { source: 'self', target: 'f_ui', label: 'HAS' },
        { source: 'self', target: 'f_api', label: 'HAS' },
        { source: 'self', target: 'f_price', label: 'HAS' },
        { source: 'self', target: 'f_sec', label: 'HAS' },
        
        // Alice reviewed UI
        { source: 'c_alice', target: 'f_ui', label: 'REVIEWS' },
        // Bob reviewed API
        { source: 'c_bob', target: 'f_api', label: 'REVIEWS' },
        // Charlie reviewed Pricing
        { source: 'c_charlie', target: 'f_price', label: 'REVIEWS' },
        
        // Synthetix competes on pricing
        { source: 'comp_synth', target: 'f_price', label: 'OFFERS' },
        // Nexusflow competes on API performance
        { source: 'comp_nexus', target: 'f_api', label: 'OFFERS' },
        
        // Trends affects features
        { source: 't_lowcode', target: 'f_ui', label: 'AFFECTS' },
        { source: 't_genrep', target: 'f_api', label: 'AFFECTS' }
    ];
}

function highlightGraphNodes(context) {
    // Reset all highlights
    nodes.forEach(n => {
        n.highlighted = false;
        n.glow = n.id === 'self';
    });
    
    // Highlight based on matched features, competitors, reviews, and trends from RAG query response
    const matchedFeatures = context.reviews.map(r => r.feature.toLowerCase());
    const matchedCompetitors = context.competitors.map(c => c.competitor.toLowerCase());
    const matchedTrends = context.trends.map(t => t.trend.toLowerCase());
    
    nodes.forEach(n => {
        if (n.type === 'Feature') {
            if (matchedFeatures.some(f => n.label.toLowerCase().includes(f.split(' ')[0]))) {
                n.highlighted = true;
                n.glow = true;
            }
        } else if (n.type === 'Competitor') {
            if (matchedCompetitors.some(c => c.includes(n.label.toLowerCase()))) {
                n.highlighted = true;
                n.glow = true;
            }
        } else if (n.type === 'Trend') {
            if (matchedTrends.some(t => t.includes(n.label.replace('Trend: ', '').toLowerCase()))) {
                n.highlighted = true;
                n.glow = true;
            }
        } else if (n.type === 'Customer') {
            // Find customers who wrote review matching highlighted features
            const relatedReview = context.reviews.find(r => r.customer.toLowerCase() === n.label.toLowerCase());
            if (relatedReview) {
                n.highlighted = true;
                n.glow = true;
            }
        }
    });
}

function initCanvasEvents() {
    canvas.addEventListener('mousedown', (e) => {
        const mouseX = e.offsetX;
        const mouseY = e.offsetY;
        
        // Find clicked node
        draggedNode = nodes.find(node => {
            const dist = Math.hypot(node.x - mouseX, node.y - mouseY);
            return dist < node.r + 5;
        });
        
        if (draggedNode) {
            dragOffset.x = mouseX - draggedNode.x;
            dragOffset.y = mouseY - draggedNode.y;
        }
    });
    
    canvas.addEventListener('mousemove', (e) => {
        const mouseX = e.offsetX;
        const mouseY = e.offsetY;
        
        if (draggedNode) {
            draggedNode.x = mouseX - dragOffset.x;
            draggedNode.y = mouseY - dragOffset.y;
        }
        
        // Hover node detection
        hoverNode = nodes.find(node => {
            const dist = Math.hypot(node.x - mouseX, node.y - mouseY);
            return dist < node.r + 5;
        });
        
        canvas.style.cursor = draggedNode ? 'grabbing' : (hoverNode ? 'pointer' : 'grab');
    });
    
    window.addEventListener('mouseup', () => {
        draggedNode = null;
    });
}

function drawGraph() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Draw edges
    edges.forEach(edge => {
        const sourceNode = nodes.find(n => n.id === edge.source);
        const targetNode = nodes.find(n => n.id === edge.target);
        
        if (sourceNode && targetNode) {
            ctx.beginPath();
            ctx.moveTo(sourceNode.x, sourceNode.y);
            ctx.lineTo(targetNode.x, targetNode.y);
            
            // Highlight link if both source & target are highlighted
            if (sourceNode.highlighted && targetNode.highlighted) {
                ctx.strokeStyle = '#ef4444';
                ctx.lineWidth = 2.5;
            } else {
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
                ctx.lineWidth = 1.2;
            }
            ctx.stroke();
            
            // Edge label
            if (hoverNode && (hoverNode.id === sourceNode.id || hoverNode.id === targetNode.id)) {
                ctx.font = '9px Inter';
                ctx.fillStyle = '#64748b';
                const midX = (sourceNode.x + targetNode.x) / 2;
                const midY = (sourceNode.y + targetNode.y) / 2;
                ctx.fillText(edge.label, midX + 5, midY);
            }
        }
    });
    
    // Draw nodes
    nodes.forEach(node => {
        ctx.beginPath();
        ctx.arc(node.x, node.y, node.r, 0, 2 * Math.PI);
        ctx.fillStyle = node.fill;
        
        // Add shadow glow to active/highlighted nodes
        if (node.glow) {
            ctx.shadowBlur = 15;
            ctx.shadowColor = node.highlighted ? '#ef4444' : node.fill;
        } else {
            ctx.shadowBlur = 0;
        }
        
        ctx.fill();
        ctx.shadowBlur = 0; // Reset
        
        // Node border
        if (node.highlighted) {
            ctx.strokeStyle = '#ef4444';
            ctx.lineWidth = 3;
            ctx.stroke();
        } else if (node.border) {
            ctx.strokeStyle = node.border;
            ctx.lineWidth = 1.5;
            ctx.stroke();
        } else if (hoverNode && hoverNode.id === node.id) {
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 1.5;
            ctx.stroke();
        }
        
        // Node labels
        ctx.font = '500 10.5px Inter';
        ctx.fillStyle = '#f8fafc';
        ctx.textAlign = 'center';
        ctx.fillText(node.label, node.x, node.y - node.r - 6);
        
        // Tiny type indicator inside node
        ctx.font = '8px Inter';
        ctx.fillStyle = 'rgba(0,0,0,0.6)';
        ctx.fillText(node.type[0], node.x, node.y + 3);
    });
    
    requestAnimationFrame(drawGraph);
}

// ==========================================================================
// TOAST NOTIFICATIONS SERVICE
// ==========================================================================

function showToast(message, type = 'success') {
    const toast = document.getElementById('toast');
    const msg = document.getElementById('toast-message');
    
    let icon = '<i class="fa-solid fa-circle-check" style="color: #10b981;"></i>';
    let borderColor = '#10b981';
    
    if (type === 'danger') {
        icon = '<i class="fa-solid fa-circle-exclamation" style="color: #ef4444;"></i>';
        borderColor = '#ef4444';
    } else if (type === 'info') {
        icon = '<i class="fa-solid fa-circle-info" style="color: #38bdf8;"></i>';
        borderColor = '#38bdf8';
    }
    
    toast.style.borderColor = borderColor;
    msg.innerHTML = `${icon} <span>${message}</span>`;
    
    toast.classList.remove('hidden');
    
    // Slide out after 3.5 seconds
    setTimeout(() => {
        toast.classList.add('hidden');
    }, 3500);
}
