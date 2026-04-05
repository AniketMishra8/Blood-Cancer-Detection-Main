/**
 * BloodScan AI — Frontend Application
 * Handles navigation, file upload, predictions, patient management, and history.
 */

// ============================================================================
// NAVIGATION
// ============================================================================

const navItems = document.querySelectorAll('.nav-item');
const pages = document.querySelectorAll('.page');
const menuToggle = document.getElementById('menuToggle');
const sidebar = document.getElementById('sidebar');

function navigateTo(pageName) {
    // Update nav
    navItems.forEach(item => {
        item.classList.toggle('active', item.dataset.page === pageName);
    });
    // Update pages
    pages.forEach(page => {
        page.classList.toggle('active', page.id === 'page' + capitalize(pageName));
    });
    // Close mobile sidebar
    sidebar.classList.remove('open');
    // Load page data
    if (pageName === 'patients') loadPatients();
    if (pageName === 'history') loadHistory();
    if (pageName === 'analysis') loadPatientDropdown();
    if (pageName === 'dashboard') refreshDashboard();
}

navItems.forEach(item => {
    item.addEventListener('click', (e) => {
        e.preventDefault();
        navigateTo(item.dataset.page);
    });
});

if (menuToggle) {
    menuToggle.addEventListener('click', () => {
        sidebar.classList.toggle('open');
    });
}

function capitalize(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

// ============================================================================
// FILE UPLOAD & PREDICTION
// ============================================================================

const uploadZone = document.getElementById('uploadZone');
const fileInput = document.getElementById('fileInput');
const imagePreview = document.getElementById('imagePreview');
const uploadPlaceholder = document.getElementById('uploadPlaceholder');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultsPanel = document.getElementById('resultsPanel');
const loadingOverlay = document.getElementById('loadingOverlay');
const resultsContent = document.getElementById('resultsContent');

let selectedFile = null;

if (uploadZone) {
    uploadZone.addEventListener('click', () => fileInput.click());
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });
    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });
    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });
}

if (fileInput) {
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });
}

function handleFile(file) {
    const allowed = ['image/bmp', 'image/jpeg', 'image/jpg', 'image/png', 'image/tiff'];
    if (!allowed.includes(file.type) && !file.name.match(/\.(bmp|jpg|jpeg|png|tif|tiff)$/i)) {
        alert('Please upload a valid image file (BMP, JPG, PNG, TIFF)');
        return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        imagePreview.classList.remove('hidden');
        uploadPlaceholder.classList.add('hidden');
        uploadZone.classList.add('has-image');
    };
    reader.readAsDataURL(file);
    analyzeBtn.disabled = false;
}

if (analyzeBtn) {
    analyzeBtn.addEventListener('click', startAnalysis);
}

async function startAnalysis() {
    if (!selectedFile) return;

    // Show results panel with loading
    resultsPanel.classList.remove('hidden');
    loadingOverlay.classList.remove('hidden');
    resultsContent.classList.add('hidden');
    analyzeBtn.disabled = true;

    const formData = new FormData();
    formData.append('image', selectedFile);

    const patientSelect = document.getElementById('analysisPatientSelect');
    if (patientSelect && patientSelect.value) {
        formData.append('patient_id', patientSelect.value);
    }

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (response.ok) {
            displayResults(result);
        } else {
            alert('Error: ' + (result.error || 'Analysis failed'));
        }
    } catch (error) {
        alert('Network error. Please check if the server is running.');
        console.error(error);
    } finally {
        loadingOverlay.classList.add('hidden');
        resultsContent.classList.remove('hidden');
        analyzeBtn.disabled = false;
    }
}

function displayResults(result) {
    const badge = document.getElementById('resultBadge');
    const label = document.getElementById('resultLabel');
    const desc = document.getElementById('resultDescription');
    const classification = document.getElementById('resultClassification');
    const confidence = document.getElementById('resultConfidence');
    const risk = document.getElementById('resultRisk');
    const probHem = document.getElementById('probHem');
    const probAll = document.getElementById('probAll');
    const probHemBar = document.getElementById('probHemBar');
    const probAllBar = document.getElementById('probAllBar');

    const isNormal = result.class_label === 'HEM';
    const isDemoMode = result.demo_mode;

    // Badge
    badge.textContent = isDemoMode ? 'DEMO MODE' : (isNormal ? 'NORMAL' : 'ALERT');
    badge.className = 'result-badge ' + (isDemoMode ? 'unknown' : (isNormal ? 'normal' : 'cancer'));

    // Main result
    label.textContent = result.prediction;
    label.style.color = isDemoMode ? 'var(--text-secondary)' : (isNormal ? 'var(--accent-green)' : 'var(--accent-red)');

    if (isDemoMode) {
        desc.textContent = result.message || 'Model not available. Please train the model first.';
    } else if (isNormal) {
        desc.textContent = 'The blood cell appears to be normal/healthy (Hematogone).';
    } else {
        desc.textContent = 'The blood cell shows characteristics of Acute Lymphoblastic Leukemia (ALL). Please consult a medical professional.';
    }

    // Details
    classification.textContent = result.class_label || 'N/A';
    confidence.textContent = result.confidence ? result.confidence + '%' : 'N/A';

    const riskText = result.risk_level || 'unknown';
    risk.textContent = capitalize(riskText);
    risk.className = 'result-value ' + (riskText === 'low' ? 'text-green' : riskText === 'high' ? 'text-red' : 'text-orange');

    // Probability bars
    if (result.probabilities) {
        const hemProb = result.probabilities['HEM (Normal)'] || 0;
        const allProb = result.probabilities['ALL (Cancer)'] || 0;
        probHem.textContent = hemProb + '%';
        probAll.textContent = allProb + '%';
        setTimeout(() => {
            probHemBar.style.width = hemProb + '%';
            probAllBar.style.width = allProb + '%';
        }, 300);
    }
}

// ============================================================================
// PATIENT MANAGEMENT
// ============================================================================

const patientForm = document.getElementById('patientForm');

if (patientForm) {
    patientForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const data = {
            name: document.getElementById('patientName').value.trim(),
            age: parseInt(document.getElementById('patientAge').value) || null,
            gender: document.getElementById('patientGender').value || null,
            blood_group: document.getElementById('patientBloodGroup').value || null,
            contact: document.getElementById('patientContact').value.trim() || null,
            medical_history: document.getElementById('patientHistory').value.trim() || ''
        };

        if (!data.name) {
            alert('Patient name is required');
            return;
        }

        try {
            const response = await fetch('/api/patients', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });

            if (response.ok) {
                patientForm.reset();
                loadPatients();
            } else {
                const err = await response.json();
                alert('Error: ' + (err.error || 'Failed to create patient'));
            }
        } catch (error) {
            alert('Network error.');
            console.error(error);
        }
    });
}

async function loadPatients() {
    try {
        const response = await fetch('/api/patients');
        const patients = await response.json();

        const list = document.getElementById('patientList');
        const badge = document.getElementById('patientCountBadge');

        if (badge) badge.textContent = patients.length;

        if (patients.length === 0) {
            list.innerHTML = '<p class="empty-state">No patients added yet. Create a patient profile above.</p>';
            return;
        }

        list.innerHTML = patients.map(p => `
            <div class="patient-card" data-id="${p.id}">
                <div class="patient-info">
                    <h4>${escapeHtml(p.name)}</h4>
                    <div class="patient-meta">
                        ${p.age ? '<span>Age: ' + p.age + '</span>' : ''}
                        ${p.gender ? '<span>' + p.gender + '</span>' : ''}
                        ${p.blood_group ? '<span>Blood: ' + p.blood_group + '</span>' : ''}
                        <span>Analyses: ${p.analysis_count || 0}</span>
                    </div>
                </div>
                <div class="patient-actions">
                    <button class="btn btn-danger" onclick="deletePatient('${p.id}')">
                        Delete
                    </button>
                </div>
            </div>
        `).join('');

    } catch (error) {
        console.error('Error loading patients:', error);
    }
}

async function deletePatient(id) {
    if (!confirm('Delete this patient and all their analyses?')) return;

    try {
        await fetch('/api/patients/' + id, { method: 'DELETE' });
        loadPatients();
    } catch (error) {
        console.error(error);
    }
}

async function loadPatientDropdown() {
    try {
        const response = await fetch('/api/patients');
        const patients = await response.json();
        const select = document.getElementById('analysisPatientSelect');
        if (!select) return;

        select.innerHTML = '<option value="">— Anonymous Analysis —</option>';
        patients.forEach(p => {
            const opt = document.createElement('option');
            opt.value = p.id;
            opt.textContent = p.name + (p.age ? ' (Age: ' + p.age + ')' : '');
            select.appendChild(opt);
        });
    } catch (error) {
        console.error(error);
    }
}

// ============================================================================
// ANALYSIS HISTORY
// ============================================================================

async function loadHistory() {
    try {
        const response = await fetch('/api/history');
        const history = await response.json();

        const list = document.getElementById('historyList');

        if (history.length === 0) {
            list.innerHTML = '<p class="empty-state">No analyses performed yet. Go to "New Analysis" to get started.</p>';
            return;
        }

        list.innerHTML = history.map(h => {
            const isNormal = h.prediction && h.prediction.includes('Normal');
            const isCancer = h.prediction && h.prediction.includes('Leukemia');
            const iconClass = isNormal ? 'normal' : (isCancer ? 'cancer' : 'unknown');
            const icon = isNormal ? '✅' : (isCancer ? '⚠️' : '❓');
            const confClass = isNormal ? 'text-green' : (isCancer ? 'text-red' : 'text-orange');
            const date = h.created_at ? new Date(h.created_at).toLocaleDateString() : 'N/A';
            const time = h.created_at ? new Date(h.created_at).toLocaleTimeString() : '';

            return `
                <div class="history-item">
                    <div class="history-icon ${iconClass}">${icon}</div>
                    <div class="history-info">
                        <h4>${escapeHtml(h.prediction || 'Unknown')}</h4>
                        <p>${h.patient_name ? 'Patient: ' + escapeHtml(h.patient_name) + ' • ' : ''}${date} ${time}</p>
                    </div>
                    <div class="history-result">
                        <span class="confidence ${confClass}">${h.confidence ? h.confidence + '%' : 'N/A'}</span>
                        <small>Confidence</small>
                    </div>
                </div>
            `;
        }).join('');

    } catch (error) {
        console.error('Error loading history:', error);
    }
}

// ============================================================================
// DASHBOARD
// ============================================================================

async function refreshDashboard() {
    try {
        const pResp = await fetch('/api/patients');
        const patients = await pResp.json();

        const hResp = await fetch('/api/history');
        const history = await hResp.json();

        const statPatients = document.getElementById('statPatients');
        const statAnalyses = document.getElementById('statAnalyses');

        if (statPatients) statPatients.textContent = patients.length;
        if (statAnalyses) statAnalyses.textContent = history.length;
    } catch (error) {
        console.error(error);
    }
}

// ============================================================================
// UTILITIES
// ============================================================================

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ============================================================================
// INITIALIZE
// ============================================================================

document.addEventListener('DOMContentLoaded', () => {
    refreshDashboard();
});
