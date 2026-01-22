let anomalyChart, rulChart;

document.addEventListener('DOMContentLoaded', function() {
    anomalyChart = initChart('anomalyChart', 'Anomaly Score', '#3498db', 1.0);
    rulChart = initChart('rulChart', 'RUL', '#2ecc71', 200);
    initializeFileUpload();
    initializeMachineData();
    loadHealthSummary();

    document.getElementById('machineSelector').addEventListener('change', function() {
        updateMachineData(parseInt(this.value));
    });
});

function initChart(canvasId, label, color, yMax) {
    const ctx = document.getElementById(canvasId).getContext('2d');
    return new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: label,
                data: [],
                borderColor: color,
                backgroundColor: color + '33',
                tension: 0.4,
                fill: true,
                pointRadius: 4,
                pointHoverRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { beginAtZero: true, max: yMax },
                x: {}
            }
        }
    });
}

async function loadHealthSummary() {
    try {
        console.log("Loading health summary...");
        
        const response = await fetch('/api/machine-ids');
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        console.log(" Machine IDs response:", data);
        
        if (!data.machine_ids || data.machine_ids.length === 0) {
            document.getElementById('healthSummary').innerHTML = `
                <div class="alert alert-warning">
                    No machines found in the dataset.
                </div>
            `;
            return;
        }
        
        // Load health data for all machines
        const healthPromises = data.machine_ids.map(async (machineId) => {
            try {
                console.log(`Fetching data for machine ${machineId}...`);
                const machineResponse = await fetch(`/api/machine/${machineId}`);
                
                if (!machineResponse.ok) {
                    console.error(`Error fetching machine ${machineId}: ${machineResponse.status}`);
                    return null;
                }
                
                const machineData = await machineResponse.json();
                console.log(`Machine ${machineId} data:`, {
                    health_score: machineData.health_score,
                    status: machineData.status,
                    rul: machineData.rul_data?.rul_values?.[machineData.rul_data.rul_values.length - 1]
                });
                return machineData;
            } catch (error) {
                console.error(`Error processing machine ${machineId}:`, error);
                return null;
            }
        });
        
        // Wait for all requests to complete
        const allMachineData = await Promise.all(healthPromises);
        const validMachineData = allMachineData.filter(data => data !== null);
        
        console.log(`Loaded ${validMachineData.length} machines data`);
        console.log("All machine health scores:", validMachineData.map(m => m.health_score));
        
        if (validMachineData.length === 0) {
            document.getElementById('healthSummary').innerHTML = `
                <div class="alert alert-danger">
                    Failed to load health data for all machines.
                </div>
            `;
            return;
        }
        
        updateHealthSummaryDisplay(validMachineData);
        
    } catch (error) {
        console.error('Error loading health summary:', error);
        document.getElementById('healthSummary').innerHTML = `
            <div class="alert alert-danger">
                Error loading data: ${error.message}
            </div>
        `;
    }
}

function updateHealthSummaryDisplay(machinesData) {
    const healthSummary = document.getElementById('healthSummary');
    
    const totalMachines = machinesData.length;
    const avgHealthScore = Math.round(machinesData.reduce((sum, machine) => sum + machine.health_score, 0) / totalMachines);
    const criticalMachines = machinesData.filter(m => m.health_score < 30).length;
    const warningMachines = machinesData.filter(m => m.health_score >= 30 && m.health_score < 60).length;
    const healthyMachines = machinesData.filter(m => m.health_score >= 60).length;
    
    const failSoonMachines = machinesData.filter(m => 
        m.fail_soon_data && m.fail_soon_data.fail_soon
    ).length;

    const avgRUL = Math.round(machinesData.reduce((sum, machine) => {
        if (machine.rul_data && machine.rul_data.rul_values) {
            return sum + machine.rul_data.rul_values[machine.rul_data.rul_values.length - 1];
        }
        return sum;
    }, 0) / totalMachines);


    let fleetStatus = 'Healthy';
    let statusClass = 'healthy';
    if (criticalMachines > 0) {
        fleetStatus = 'Critical';
        statusClass = 'critical';
    } else if (warningMachines > 0 || failSoonMachines > 0) {
        fleetStatus = 'Warning';
        statusClass = 'warning';
    }

    
    healthSummary.innerHTML = `
        <div class="fleet-status ${statusClass}">
            <h3>Fleet Status: ${fleetStatus}</h3>
            <div class="fleet-stats">
                <div class="stat">
                    <span class="stat-value">${totalMachines}</span>
                    <span class="stat-label">Total Machines</span>
                </div>
                <div class="stat">
                    <span class="stat-value">${avgHealthScore}</span>
                    <span class="stat-label">Avg Health Score</span>
                </div>
                <div class="stat">
                    <span class="stat-value">${avgRUL}</span>
                    <span class="stat-label">Avg RUL (Cycles)</span>
                </div>
            </div>
            <div class="health-breakdown">
                <div class="breakdown-item healthy">
                    <span class="count">${healthyMachines}</span>
                    <span class="label">Healthy</span>
                </div>
                <div class="breakdown-item warning">
                    <span class="count">${warningMachines}</span>
                    <span class="label">Warning</span>
                </div>
                <div class="breakdown-item critical">
                    <span class="count">${criticalMachines}</span>
                    <span class="label">Critical</span>
                </div>
            </div>
            <div class="alerts-summary">
                <div class="alert-item">
                    <i class="fas fa-exclamation-triangle"></i>
                    <span>${failSoonMachines} machines predicted to fail soon</span>
                </div>
            </div>
        </div>
    `;
}

async function updateMachineData(machineId) {
    try {
        
        document.getElementById('overallHealth').textContent = 'Loading...';
        document.getElementById('healthLabel').textContent = 'Loading predictions...';
        
        const response = await fetch(`/api/machine/${machineId}`);
        const data = await response.json();
        
        if (data.error) {
            throw new Error(data.error);
        }
        
        document.getElementById('overallHealth').textContent = data.health_score;
        document.getElementById('healthLabel').textContent = `Health Score | Today: ${data.health_score}`;

        const statusIndicator = document.getElementById('statusIndicator');
        statusIndicator.innerHTML = `<div class="status-dot ${data.status.toLowerCase()}"></div><span>Status: ${data.status}</span>`;

        updateMachineDetails(data);

        if (data.anomaly_data && data.anomaly_data.scores) {
            const cycles = data.anomaly_data.scores.map((_, index) => index + 1);
            anomalyChart.data.labels = cycles;
            anomalyChart.data.datasets[0].data = data.anomaly_data.scores;
            anomalyChart.update();
        }
        if (data.rul_data && data.rul_data.cycles && data.rul_data.rul_values) {
            rulChart.data.labels = data.rul_data.cycles;
            rulChart.data.datasets[0].data = data.rul_data.rul_values;
            rulChart.update();
        }

        
        updateMachineTable(data);

        
        updateTopAnomalies(data);

        
        updateRecommendationsBox(data);

        
        updateRecommendations(data);
        
    } catch (error) {
        console.error('Error fetching machine data:', error);
        document.getElementById('overallHealth').textContent = 'Error';
        document.getElementById('healthLabel').textContent = 'Error loading data';
    }
}

function updateMachineDetails(data) {
    
    const details = document.querySelector('.machine-details');
    if (details) {
        const failSoon = data.fail_soon_data ? 
            (data.fail_soon_data.fail_soon ? 'Yes' : 'No') : 'N/A';
        const currentRUL = data.rul_data && data.rul_data.rul_values ? 
            Math.round(data.rul_data.rul_values[data.rul_data.rul_values.length - 1]) : 'N/A';
        
        details.innerHTML = `
            <p><strong>Predicted RUL Trend:</strong> Decreasing</p>
            <p><strong>Danger Threshold:</strong> RUL = 80</p>
            <p><strong>Total Cycles:</strong> ${data.total_cycles} Cycles</p>
            <p><strong>Fail Soon:</strong> ${failSoon}</p>
            <p><strong>Current RUL:</strong> ${currentRUL} Cycles</p>
        `;
    }
}

function updateMachineTable(data) {
    const tableBody = document.getElementById('machineTableBody');
    if (!tableBody) return;
    
    const failSoon = data.fail_soon_data ? 
        (data.fail_soon_data.fail_soon ? 'Yes' : 'No') : 'N/A';
    const currentRUL = data.rul_data && data.rul_data.rul_values ? 
        Math.round(data.rul_data.rul_values[data.rul_data.rul_values.length - 1]) : 'N/A';
    const avgAnomalyScore = data.anomaly_data ? 
        data.anomaly_data.avg_score.toFixed(2) : 'N/A';
    
    tableBody.innerHTML = `
        <tr>
            <td>Machine ${data.machine_id}</td>
            <td><span class="status-badge ${data.status.toLowerCase()}">${data.status}</span></td>
            <td>${avgAnomalyScore}</td>
            <td>${currentRUL}</td>
            <td>${failSoon}</td>
            <td>${getRecommendationText(data.health_score)}</td>
        </tr>
    `;
}

function updateTopAnomalies(data) {
    const anomaliesList = document.getElementById('anomaliesList');
    if (!anomaliesList) return;
    
    anomaliesList.innerHTML = '';
    
    if (data.anomaly_data && data.anomaly_data.scores) {
        
        const scores = data.anomaly_data.scores.slice(-5); 
        scores.forEach((score, index) => {
            const cycle = data.anomaly_data.scores.length - 5 + index + 1;
            const status = score > 0.7 ? 'danger' : score > 0.4 ? 'warning' : 'healthy';
            anomaliesList.innerHTML += `
                <div class="anomaly-item">
                    <span class="anomaly-cycle">Cycle ${cycle}</span>
                    <span class="anomaly-score ${status}">${score.toFixed(2)}</span>
                </div>
            `;
        });
    }
}

function updateRecommendations(data) {
    const recommendationsDiv = document.getElementById('maintenanceRecommendations');
    if (!recommendationsDiv) return;
    
    recommendationsDiv.innerHTML = '<h2>Actionable Maintenance Recommendations</h2>';
    
    if (data.recommendations && data.recommendations.length > 0) {
        data.recommendations.forEach(rec => {
            recommendationsDiv.innerHTML += `<div class="recommendation-item">${rec}</div>`;
        });
    } else {
        recommendationsDiv.innerHTML += '<div class="recommendation-item">Continue regular monitoring</div>';
    }
}

function updateRecommendationsBox(data) {
    const recommendationsList = document.getElementById('recommendationsList');
    if (!recommendationsList) return;
    
    recommendationsList.innerHTML = '';
    
    if (data.recommendations && data.recommendations.length > 0) {
        data.recommendations.forEach(rec => {
            
            let type = 'info';
            if (rec.includes('🚨') || rec.includes('CRITICAL') || rec.includes('immediate')) {
                type = 'critical';
            } else if (rec.includes('⚠️') || rec.includes('Warning') || rec.includes('schedule')) {
                type = 'warning';
            }
            
            recommendationsList.innerHTML += `
                <div class="recommendation-item ${type}">
                    <i class="fas ${getRecommendationIcon(type)}"></i>
                    <span>${rec}</span>
                </div>
            `;
        });
    } else {
        recommendationsList.innerHTML = `
            <div class="recommendation-item info">
                <i class="fas fa-info-circle"></i>
                <span>No specific recommendations. Continue regular monitoring.</span>
            </div>
        `;
    }
}

function getRecommendationIcon(type) {
    switch(type) {
        case 'critical': return 'fa-exclamation-triangle';
        case 'warning': return 'fa-exclamation-circle';
        case 'info': return 'fa-info-circle';
        default: return 'fa-info-circle';
    }
}

function getRecommendationText(healthScore) {
    if (healthScore < 30) return 'Immediate action required';
    if (healthScore < 50) return 'Schedule maintenance soon';
    if (healthScore < 70) return 'Plan maintenance';
    return 'Continue monitoring';
}

function refreshData() {
    const machineId = parseInt(document.getElementById('machineSelector').value);
    updateMachineData(machineId);
}


function initializeFileUpload() {
    const fileInput = document.getElementById('fileInput');
    const uploadArea = document.getElementById('uploadArea');
    
    
    uploadArea.addEventListener('click', (e) => {
        if (e.target.tagName !== 'BUTTON') {
            fileInput.click();
        }
    });
    
    
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });
    
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });
}

async function handleFileUpload(file) {
    const uploadStatus = document.getElementById('uploadStatus');
    
    
    if (!file.name.toLowerCase().endsWith('.csv')) {
        uploadStatus.className = 'upload-status error';
        uploadStatus.innerHTML = '<i class="fas fa-exclamation-circle"></i> Please upload a CSV file';
        return;
    }
    
    
    uploadStatus.className = 'upload-status info';
    uploadStatus.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Uploading and processing file...';
    
    try {
        const formData = new FormData();
        formData.append('file', file);
        
        const response = await fetch('/api/upload-dataset', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        
        if (result.success) {
            uploadStatus.className = 'upload-status success';
            uploadStatus.innerHTML = `<i class="fas fa-check-circle"></i> ${result.message}`;
            
            
            updateMachineSelector(result.machine_ids);
            
            
            if (result.machine_ids && result.machine_ids.length > 0) {
                updateMachineData(result.machine_ids[0]);
            }

            
            loadHealthSummary();
        } else {
            uploadStatus.className = 'upload-status error';
            uploadStatus.innerHTML = `<i class="fas fa-exclamation-circle"></i> ${result.error}`;
        }
    } catch (error) {
        console.error('Upload error:', error);
        uploadStatus.className = 'upload-status error';
        uploadStatus.innerHTML = '<i class="fas fa-exclamation-circle"></i> Upload failed. Please try again.';
    }
}

function updateMachineSelector(machineIds) {
    const machineSelector = document.getElementById('machineSelector');
    
    
    machineSelector.innerHTML = '';
    
    
    machineIds.forEach(id => {
        const option = document.createElement('option');
        option.value = id;
        option.textContent = `Machine ID ${id}`;
        machineSelector.appendChild(option);
    });
    
    
    if (machineIds.length === 0) {
        const option = document.createElement('option');
        option.value = '';
        option.textContent = 'No machines found in dataset';
        machineSelector.appendChild(option);
    }
}

async function initializeMachineData() {
    try {
        const response = await fetch('/api/machine-ids');
        const data = await response.json();
        
        if (data.machine_ids && data.machine_ids.length > 0) {
            updateMachineSelector(data.machine_ids);
            updateMachineData(data.machine_ids[0]);
        } else {
            console.error('No machine IDs found');
            updateMachineSelector([1]);
            updateMachineData(1);
        }
    } catch (error) {
        console.error('Error initializing machine data:', error);
        updateMachineSelector([1]);
        updateMachineData(1);
    }
}