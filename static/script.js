// API Base URL
const API_BASE = window.location.origin;

// DOM Elements
const textInput = document.getElementById('textInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const clearBtn = document.getElementById('clearBtn');
const loadingSpinner = document.getElementById('loadingSpinner');
const resultsContainer = document.getElementById('resultsContainer');
const modelStatus = document.getElementById('modelStatus');

// Results containers
const posResults = document.getElementById('posResults');
const nerResults = document.getElementById('nerResults');
const nerPosResults = document.getElementById('nerPosResults');
const comparisonTableBody = document.getElementById('comparisonTableBody');

// Model toggle buttons
const toggleBtns = document.querySelectorAll('.toggle-btn');
const nerResultPanels = document.querySelectorAll('.ner-result-panel');

// Example buttons
const exampleTags = document.querySelectorAll('.example-tag');

// State
let currentPredictions = null;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    checkModelStatus();
    setupEventListeners();
});

// Check model status
async function checkModelStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/models`);
        const data = await response.json();
        
        const allLoaded = data.available_models.pos && 
                         data.available_models.ner && 
                         data.available_models.ner_pos;
        
        const statusIndicator = modelStatus.querySelector('.status-indicator');
        const statusDot = statusIndicator.querySelector('.status-dot');
        const statusText = statusIndicator.querySelector('.status-text');
        
        if (allLoaded) {
            statusDot.style.background = '#48bb78';
            statusText.textContent = 'All models ready';
        } else {
            statusDot.style.background = '#f6ad55';
            statusText.textContent = 'Some models unavailable';
        }
    } catch (error) {
        console.error('Error checking model status:', error);
        const statusIndicator = modelStatus.querySelector('.status-indicator');
        const statusDot = statusIndicator.querySelector('.status-dot');
        const statusText = statusIndicator.querySelector('.status-text');
        statusDot.style.background = '#fc8181';
        statusText.textContent = 'Server error';
    }
}

// Setup event listeners
function setupEventListeners() {
    analyzeBtn.addEventListener('click', handleAnalyze);
    clearBtn.addEventListener('click', handleClear);
    
    exampleTags.forEach(tag => {
        tag.addEventListener('click', (e) => {
            const example = e.target.getAttribute('data-example');
            textInput.value = example;
            textInput.focus();
        });
    });
    
    toggleBtns.forEach(btn => {
        btn.addEventListener('click', (e) => {
            const model = e.target.getAttribute('data-model');
            switchNerModel(model);
        });
    });
    
    // Allow Enter+Ctrl to analyze
    textInput.addEventListener('keydown', (e) => {
        if (e.ctrlKey && e.key === 'Enter') {
            handleAnalyze();
        }
    });
}

// Handle analyze button click
async function handleAnalyze() {
    const text = textInput.value.trim();
    
    if (!text) {
        alert('Please enter some text to analyze');
        return;
    }
    
    // Show loading
    loadingSpinner.style.display = 'block';
    resultsContainer.style.display = 'none';
    analyzeBtn.disabled = true;
    
    try {
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text })
        });
        
        if (!response.ok) {
            throw new Error('Prediction failed');
        }
        
        const data = await response.json();
        currentPredictions = data.predictions;
        
        displayResults(data);
        
        // Hide loading, show results
        loadingSpinner.style.display = 'none';
        resultsContainer.style.display = 'block';
        
        // Smooth scroll to results
        resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
        
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred while analyzing the text. Please try again.');
        loadingSpinner.style.display = 'none';
    } finally {
        analyzeBtn.disabled = false;
    }
}

// Handle clear button click
function handleClear() {
    textInput.value = '';
    resultsContainer.style.display = 'none';
    currentPredictions = null;
    textInput.focus();
}

// Display all results
function displayResults(data) {
    // Display POS results
    if (data.predictions.pos && !data.predictions.pos.error) {
        displayPosResults(data.predictions.pos);
    }
    
    // Display NER results
    if (data.predictions.ner && !data.predictions.ner.error) {
        displayNerResults(data.predictions.ner, 'ner');
    }
    
    // Display NER+POS results
    if (data.predictions.ner_pos && !data.predictions.ner_pos.error) {
        displayNerResults(data.predictions.ner_pos, 'ner_pos');
    }
    
    // Display comparison table
    displayComparisonTable(data.predictions);
}

// Display POS tagging results
function displayPosResults(posData) {
    const { tokens, pos_tags } = posData;
    
    let html = '<div style="display: flex; flex-wrap: wrap; gap: 0.5rem;">';
    
    tokens.forEach((token, i) => {
        html += `
            <div class="pos-token">
                <span class="pos-word">${escapeHtml(token)}</span>
                <span class="pos-tag">${escapeHtml(pos_tags[i])}</span>
            </div>
        `;
    });
    
    html += '</div>';
    posResults.innerHTML = html;
}

// Display NER results
function displayNerResults(nerData, containerId) {
    const { tokens, ner_tags } = nerData;
    const container = document.getElementById(containerId === 'ner' ? 'nerResults' : 'nerPosResults');
    
    let html = '<div class="ner-text">';
    
    tokens.forEach((token, i) => {
        const tag = ner_tags[i];
        const entityClass = getEntityClass(tag);
        
        html += `<span class="entity ${entityClass}">${escapeHtml(token)}</span> `;
    });
    
    html += '</div>';
    container.innerHTML = html;
}

// Display comparison table
function displayComparisonTable(predictions) {
    let html = '';
    
    const posData = predictions.pos || {};
    const nerData = predictions.ner || {};
    const nerPosData = predictions.ner_pos || {};
    
    const tokens = posData.tokens || nerData.tokens || nerPosData.tokens || [];
    const posLength = tokens.length;
    
    for (let i = 0; i < posLength; i++) {
        const token = tokens[i];
        const posTag = posData.pos_tags ? posData.pos_tags[i] : '-';
        const nerTag = nerData.ner_tags ? nerData.ner_tags[i] : '-';
        const nerPosTag = nerPosData.ner_tags ? nerPosData.ner_tags[i] : '-';
        
        const nerClass = getEntityClass(nerTag);
        const nerPosClass = getEntityClass(nerPosTag);
        
        html += `
            <tr>
                <td class="token-cell">${escapeHtml(token)}</td>
                <td><span class="tag-cell pos-tag">${escapeHtml(posTag)}</span></td>
                <td><span class="tag-cell entity ${nerClass}">${escapeHtml(nerTag)}</span></td>
                <td><span class="tag-cell entity ${nerPosClass}">${escapeHtml(nerPosTag)}</span></td>
            </tr>
        `;
    }
    
    comparisonTableBody.innerHTML = html;
}

// Switch between NER models
function switchNerModel(model) {
    // Update button states
    toggleBtns.forEach(btn => {
        if (btn.getAttribute('data-model') === model) {
            btn.classList.add('active');
        } else {
            btn.classList.remove('active');
        }
    });
    
    // Update panel visibility
    nerResultPanels.forEach(panel => {
        if (panel.id === model + 'Results') {
            panel.classList.add('active');
        } else {
            panel.classList.remove('active');
        }
    });
}

// Get entity class based on tag
function getEntityClass(tag) {
    if (tag.includes('PER')) return 'entity-per';
    if (tag.includes('ORG')) return 'entity-org';
    if (tag.includes('LOC')) return 'entity-loc';
    return 'entity-o';
}

// Escape HTML to prevent XSS
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Add some visual feedback
analyzeBtn.addEventListener('mouseenter', () => {
    if (!analyzeBtn.disabled) {
        analyzeBtn.style.transform = 'translateY(-2px)';
    }
});

analyzeBtn.addEventListener('mouseleave', () => {
    analyzeBtn.style.transform = 'translateY(0)';
});
