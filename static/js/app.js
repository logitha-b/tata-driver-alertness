// Global variables
let map = null;
let vehicleMarker = null;
let facilityMarkers = [];
let telemetryChart = null;

// Telemetry graph history arrays
const maxChartPoints = 40;
const chartLabels = Array(maxChartPoints).fill("");
const earHistory = Array(maxChartPoints).fill(0);
const marHistory = Array(maxChartPoints).fill(0);
const fatigueHistory = Array(maxChartPoints).fill(0);

// Web Audio API siren state variables
let audioCtx = null;
let osc = null;
let gainNode = null;
let sirenInterval = null;
let isSirenPlaying = false;

// Voice Assistant state variables
let voiceAssistantActive = false;
let speechRecognition = null;
let isCountdownRunning = false;

// Mock route coordinate path in Hinjawadi, Pune (near Tata Technologies)
const mockRoute = [
    { lat: 18.59130, lon: 73.73890 },
    { lat: 18.59250, lon: 73.74100 },
    { lat: 18.59380, lon: 73.74280 },
    { lat: 18.59560, lon: 73.74310 }, // Ruby Hall Clinic
    { lat: 18.59690, lon: 73.74600 },
    { lat: 18.59600, lon: 73.75000 },
    { lat: 18.59750, lon: 73.75500 },
    { lat: 18.59850, lon: 73.76810 }  // Lifepoint Hospital
];
let routeIndex = 0;
let lastRouteUpdate = 0;
let hasUserGPS = false;

// State transition tracking
let previousAlarmState = "SAFE";
let previousYawnCount = 0;

// Initialize Dashboard Application
document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initChart();
    initMap();
    initGPS();
    
    // Load config profiles
    fetchDriverDetails();
    fetchContactDetails();
    fetchTwilioDetails();
    fetchGoogleMapsDetails();
    fetchHistoryData();
    
    // Core polling loop (every 200ms - 5 FPS)
    setInterval(pollTelemetry, 200);
    
    // Slow simulation route tick (every 8 seconds)
    setInterval(simulateRouteMovement, 8000);
    
    // UI Event listeners
    document.getElementById("btn-alarm-respond").addEventListener("click", cancelAlarm);
    document.getElementById("btn-trigger-accident").addEventListener("click", triggerAccident);
    document.getElementById("btn-trigger-unconscious").addEventListener("click", triggerUnconscious);
    document.getElementById("btn-clear-logs").addEventListener("click", clearLogs);
    
    document.getElementById("driver-form").addEventListener("submit", saveDriverDetails);
    document.getElementById("contacts-form").addEventListener("submit", saveContactDetails);
    document.getElementById("twilio-form").addEventListener("submit", saveTwilioDetails);
    document.getElementById("google-maps-form").addEventListener("submit", saveGoogleMapsDetails);
});

// --- Tab Controller ---
function initTabs() {
    const navItems = document.querySelectorAll(".nav-item");
    const tabContents = document.querySelectorAll(".tab-content");
    
    navItems.forEach(item => {
        item.addEventListener("click", (e) => {
            e.preventDefault();
            const tabName = item.getAttribute("data-tab");
            
            navItems.forEach(nav => nav.classList.remove("active"));
            tabContents.forEach(content => content.classList.remove("active"));
            
            item.classList.add("active");
            document.getElementById(`tab-${tabName}`).classList.add("active");
            
            if (tabName === "history") {
                fetchHistoryData();
            }
        });
    });
}

// --- Console Logger Helper ---
function logEvent(message, type = "info") {
    const box = document.getElementById("telemetry-logs-box");
    const timestamp = new Date().toLocaleTimeString();
    
    let logClass = "log-info";
    if (type === "warning") logClass = "log-warning";
    else if (type === "error") logClass = "log-error";
    else if (type === "success") logClass = "log-success";
    
    const entry = document.createElement("div");
    entry.className = `log-entry ${logClass}`;
    entry.innerHTML = `[${timestamp}] ${message}`;
    
    box.appendChild(entry);
    box.scrollTop = box.scrollHeight;
}

function clearLogs() {
    document.getElementById("telemetry-logs-box").innerHTML = "";
    logEvent("Telemetry logs cleared.");
}

// --- Real-time Waveform Chart (Chart.js) ---
function initChart() {
    const ctx = document.getElementById("telemetryChart").getContext("2d");
    
    telemetryChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: chartLabels,
            datasets: [
                {
                    label: 'Fatigue Score',
                    data: fatigueHistory,
                    borderColor: '#4f46e5',
                    backgroundColor: 'rgba(79, 70, 229, 0.05)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.3,
                    yAxisID: 'y'
                },
                {
                    label: 'EAR',
                    data: earHistory,
                    borderColor: '#ef4444',
                    borderWidth: 1.5,
                    fill: false,
                    tension: 0.2,
                    yAxisID: 'y1'
                },
                {
                    label: 'MAR',
                    data: marHistory,
                    borderColor: '#f59e0b',
                    borderWidth: 1.5,
                    fill: false,
                    tension: 0.2,
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: { boxWidth: 12, font: { size: 10 } }
                }
            },
            scales: {
                x: {
                    display: false
                },
                y: {
                    min: 0,
                    max: 100,
                    title: { display: true, text: 'Score (%)', font: { size: 9 } }
                },
                y1: {
                    position: 'right',
                    min: 0.0,
                    max: 1.0,
                    grid: { drawOnChartArea: false },
                    title: { display: true, text: 'Aspect Ratio', font: { size: 9 } }
                }
            }
        }
    });
}

function updateChartData(ear, mar, fatigue) {
    earHistory.push(ear);
    earHistory.shift();
    
    marHistory.push(mar);
    marHistory.shift();
    
    fatigueHistory.push(fatigue);
    fatigueHistory.shift();
    
    telemetryChart.update("none"); // Update without animation for performance
}

// --- Map Visualizer (Leaflet.js) ---
function initMap() {
    // Center at Hinjawadi, Pune
    const centerLat = mockRoute[0].lat;
    const centerLon = mockRoute[0].lon;
    
    map = L.map('map-container').setView([centerLat, centerLon], 14);
    
    // CartoDB Voyager Light Tiles - Modern, premium light theme maps matching layout
    L.tileLayer('https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
        subdomains: 'abcd',
        maxZoom: 20
    }).addTo(map);
    
    // Create vehicle circle marker
    const vehicleIcon = L.divIcon({
        className: 'custom-vehicle-marker',
        html: '<div style="background-color: #4f46e5; width: 14px; height: 14px; border-radius: 50%; border: 3px solid #ffffff; box-shadow: 0 0 10px rgba(79, 70, 229, 0.6);"></div>',
        iconSize: [14, 14]
    });
    
    vehicleMarker = L.marker([centerLat, centerLon], { icon: vehicleIcon }).addTo(map);
    vehicleMarker.bindPopup("<strong>Vehicle Location</strong>").openPopup();
}

function updateMapMarker(lat, lon) {
    if (vehicleMarker) {
        vehicleMarker.setLatLng([lat, lon]);
    }
}

function fetchNearbyFacilities() {
    fetch("/api/nearby")
        .then(res => res.json())
        .then(data => {
            // Clear existing hospital & fire station pins
            facilityMarkers.forEach(m => map.removeLayer(m));
            facilityMarkers = [];
            
            // Marker styling icons
            const hospitalIcon = L.divIcon({
                className: 'custom-hospital-marker',
                html: '<div style="background-color: #ef4444; color: #ffffff; padding: 4px; border-radius: 50%; width: 22px; height: 22px; display: flex; align-items: center; justify-content: center; font-size: 11px; border: 2px solid #ffffff; box-shadow: 0 2px 5px rgba(0,0,0,0.3);"><i class="fa-solid fa-hospital"></i></div>',
                iconSize: [22, 22]
            });
            
            const fireIcon = L.divIcon({
                className: 'custom-fire-marker',
                html: '<div style="background-color: #f97316; color: #ffffff; padding: 4px; border-radius: 50%; width: 22px; height: 22px; display: flex; align-items: center; justify-content: center; font-size: 11px; border: 2px solid #ffffff; box-shadow: 0 2px 5px rgba(0,0,0,0.3);"><i class="fa-solid fa-fire-extinguisher"></i></div>',
                iconSize: [22, 22]
            });
            
            // Plot Hospitals
            data.hospitals.forEach(h => {
                const marker = L.marker([h.lat, h.lon], { icon: hospitalIcon })
                    .addTo(map)
                    .bindPopup(`<strong>${h.name}</strong><br>${h.address}<br>Ph: ${h.phone}<br>Distance: ${h.distance_km} km`);
                facilityMarkers.push(marker);
            });
            
            // Plot Fire Stations
            data.fire_stations.forEach(f => {
                const marker = L.marker([f.lat, f.lon], { icon: fireIcon })
                    .addTo(map)
                    .bindPopup(`<strong>${f.name}</strong><br>${f.address}<br>Ph: ${f.phone}<br>Distance: ${f.distance_km} km`);
                facilityMarkers.push(marker);
            });
        })
        .catch(err => console.error("Error fetching nearby locator facilities:", err));
}

// --- GPS Geolocation Controller ---
function initGPS() {
    if ("geolocation" in navigator) {
        // Query initial position immediately for instant synchronization
        navigator.geolocation.getCurrentPosition(
            (position) => {
                const lat = position.coords.latitude;
                const lon = position.coords.longitude;
                
                hasUserGPS = true;
                document.getElementById("map-gps-coord").innerText = `${lat.toFixed(4)}, ${lon.toFixed(4)}`;
                
                fetch("/api/gps", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ latitude: lat, longitude: lon })
                });
                
                updateMapMarker(lat, lon);
                if (map) {
                    map.setView([lat, lon], 14);
                }
                fetchNearbyFacilities();
            },
            (error) => {
                console.warn("Initial geolocation fetch failed, waiting for watchPosition.", error);
            },
            { enableHighAccuracy: true, timeout: 5000 }
        );

        navigator.geolocation.watchPosition(
            (position) => {
                const lat = position.coords.latitude;
                const lon = position.coords.longitude;
                
                hasUserGPS = true;
                document.getElementById("map-gps-coord").innerText = `${lat.toFixed(4)}, ${lon.toFixed(4)}`;
                
                // Send current coordinate payload to Flask backend
                fetch("/api/gps", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ latitude: lat, longitude: lon })
                });
                
                updateMapMarker(lat, lon);
            },
            (error) => {
                console.warn("Geolocation watch blocked or failed. Simulating Pune routes.", error);
            },
            { enableHighAccuracy: true, timeout: 10000 }
        );
    }
}

function simulateRouteMovement() {
    // Advance coordinates list if live GPS is not active
    if (!hasUserGPS) {
        routeIndex = (routeIndex + 1) % mockRoute.length;
        const currentCoord = mockRoute[routeIndex];
        
        document.getElementById("map-gps-coord").innerText = `${currentCoord.lat.toFixed(4)}, ${currentCoord.lon.toFixed(4)}`;
        
        fetch("/api/gps", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ latitude: currentCoord.lat, longitude: currentCoord.lon })
        });
        
        updateMapMarker(currentCoord.lat, currentCoord.lon);
        
        // Auto center map to track movement
        map.panTo([currentCoord.lat, currentCoord.lon]);
        
        // Fetch nearby OSM listings on map segment load
        fetchNearbyFacilities();
    }
}

// --- Core AJAX Telemetry Poller ---
function pollTelemetry() {
    fetch("/api/telemetry")
        .then(res => res.json())
        .then(data => {
            // Update performance FPS display
            document.getElementById("health-fps").innerText = data.fps.toFixed(1);
            
            // Update metric dials and texts
            updateDials(data);
            
            // Update line chart
            updateChartData(data.ear, data.mar, data.fatigue_score);
            
            // Check status transitions for console logging
            evaluateConsoleLogs(data);
            
            // Handle Alarm siren modal triggers
            handleAlarmState(data.alarm_status);
        })
        .catch(err => console.error("Error polling telemetry endpoint:", err));
}

function updateDials(data) {
    // 1. Fatigue Dial
    document.getElementById("val-fatigue").innerText = `${Math.round(data.fatigue_score)}%`;
    setCircleStrokeDash("dial-fatigue", data.fatigue_score);
    
    // Set fatigue dial color based on score thresholds
    const fatigueDialStroke = document.getElementById("dial-fatigue");
    if (data.fatigue_score >= 71) fatigueDialStroke.style.stroke = "#ef4444"; // Red
    else if (data.fatigue_score >= 41) fatigueDialStroke.style.stroke = "#f59e0b"; // Yellow
    else fatigueDialStroke.style.stroke = "#10b981"; // Green
    
    // 2. EAR Dial (scaled 0 to 0.4 where 0.4 represents 100%)
    const earPercentage = Math.min(100, (data.ear / 0.4) * 100);
    document.getElementById("val-ear").innerText = data.ear.toFixed(2);
    setCircleStrokeDash("dial-ear", earPercentage);
    
    const earDialStroke = document.getElementById("dial-ear");
    if (data.ear < 0.23) earDialStroke.style.stroke = "#ef4444"; // Closed
    else earDialStroke.style.stroke = "#10b981"; // Open
    
    // 3. MAR Dial (scaled 0 to 0.8 where 0.8 represents 100%)
    const marPercentage = Math.min(100, (data.mar / 0.8) * 100);
    document.getElementById("val-mar").innerText = data.mar.toFixed(2);
    setCircleStrokeDash("dial-mar", marPercentage);
    
    const marDialStroke = document.getElementById("dial-mar");
    if (data.mar >= 0.55) marDialStroke.style.stroke = "#ef4444"; // Yawning
    else marDialStroke.style.stroke = "#10b981"; // Normal
    
    // Text labels
    document.getElementById("val-head-pos").innerText = getHeadPositionLabel(data.pitch, data.yaw, data.roll);
    document.getElementById("val-head-angles").innerText = `P: ${data.pitch.toFixed(0)}° | Y: ${data.yaw.toFixed(0)}° | R: ${data.roll.toFixed(0)}°`;
    document.getElementById("val-yawns").innerText = `${data.yawn_count} yawns`;
    
    // Global Header status card
    const headerStatusBadge = document.getElementById("global-status-badge");
    const headerStatusText = document.getElementById("global-status-text");
    
    headerStatusBadge.className = "driver-status-badge"; // Reset classes
    
    if (data.alarm_status.state === "EMERGENCY_TRIGGERED") {
        headerStatusBadge.classList.add("danger");
        headerStatusText.innerText = "EMERGENCY ACTIVE";
    } else if (data.alarm_status.state === "DANGER_COUNTDOWN") {
        headerStatusBadge.classList.add("danger");
        headerStatusText.innerText = "CRITICAL WARNING";
    } else if (data.alarm_status.state === "WARNING") {
        headerStatusBadge.classList.add("caution");
        headerStatusText.innerText = "FATIGUE WARNING";
    } else {
        headerStatusBadge.classList.add("alert");
        headerStatusText.innerText = "DRIVER SAFE";
    }
}

function setCircleStrokeDash(elementId, percentage) {
    const circle = document.getElementById(elementId);
    const radius = circle.r.baseVal.value;
    const circumference = 2 * Math.PI * radius; // ~251.2
    
    const offset = circumference - (Math.max(0, Math.min(100, percentage)) / 100) * circumference;
    circle.style.strokeDashoffset = offset;
}

function getHeadPositionLabel(pitch, yaw, roll) {
    if (pitch > 20) return "Looking Down";
    if (pitch < -20) return "Looking Up";
    if (yaw > 25) return "Looking Left";
    if (yaw < -25) return "Looking Right";
    if (Math.abs(roll) > 20) return "Head Tilted";
    return "Looking Road";
}

function evaluateConsoleLogs(data) {
    // 1. Alarm status state transitions
    if (data.alarm_status.state !== previousAlarmState) {
        if (data.alarm_status.state === "WARNING") {
            logEvent("Drowsiness indicators detected! State Caution.", "warning");
        } else if (data.alarm_status.state === "DANGER_COUNTDOWN") {
            logEvent(`CRITICAL WARNING - ALARM TRIGGERED! Reason: ${data.alarm_status.reason}. 10s respond check active.`, "error");
        } else if (data.alarm_status.state === "EMERGENCY_TRIGGERED") {
            logEvent("No driver response received! Dispatching emergency SMS coordinates.", "error");
        } else if (data.alarm_status.state === "SAFE") {
            logEvent("System status reset to Safe.", "success");
        }
        previousAlarmState = data.alarm_status.state;
    }
    
    // 2. Telemetry Yawn changes
    if (data.yawn_count > previousYawnCount) {
        logEvent(`Yawns detected: ${data.yawn_count}. Driver exhibits fatigue.`, "warning");
        previousYawnCount = data.yawn_count;
    }
}

// --- Web Audio Warning Siren Synthesizer ---
function startBuzzerSiren() {
    if (isSirenPlaying) return;
    isSirenPlaying = true;
    
    try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        osc = audioCtx.createOscillator();
        gainNode = audioCtx.createGain();
        
        osc.type = "sine";
        osc.frequency.setValueAtTime(800, audioCtx.currentTime); // Pitch in Hz
        
        gainNode.gain.setValueAtTime(0.001, audioCtx.currentTime);
        
        osc.connect(gainNode);
        gainNode.connect(audioCtx.destination);
        osc.start();
        
        // Pulse siren sweep pitch and volume
        sirenInterval = setInterval(() => {
            if (audioCtx.state === "suspended") {
                audioCtx.resume();
            }
            
            const now = audioCtx.currentTime;
            // Alternating beeps
            osc.frequency.setValueAtTime(950, now);
            osc.frequency.exponentialRampToValueAtTime(650, now + 0.35);
            
            gainNode.gain.setValueAtTime(0.25, now);
            gainNode.gain.linearRampToValueAtTime(0.001, now + 0.4);
        }, 500);
        
    } catch(e) {
        console.error("Web Audio API failed to load synthesizer sound buzzer:", e);
    }
}

function stopBuzzerSiren() {
    if (!isSirenPlaying) return;
    isSirenPlaying = false;
    
    if (sirenInterval) {
        clearInterval(sirenInterval);
        sirenInterval = null;
    }
    
    if (osc) {
        try { osc.stop(); } catch(e) {}
        osc.disconnect();
        osc = null;
    }
    
    if (gainNode) {
        gainNode.disconnect();
        gainNode = null;
    }
    
    if (audioCtx) {
        try { audioCtx.close(); } catch(e) {}
        audioCtx = null;
    }
}

// --- Alarm Overlay Modals ---
function handleAlarmState(alarmStatus) {
    const alarmModal = document.getElementById("alarm-siren-modal");
    const timerLabel = document.getElementById("alarm-timer-countdown");
    const reasonLabel = document.getElementById("alarm-reason-text");
    
    if (alarmStatus.countdown_active) {
        alarmModal.style.display = "flex";
        timerLabel.innerText = Math.ceil(alarmStatus.remaining_time);
        
        // Show reason
        if (alarmStatus.reason === "ACCIDENT") {
            reasonLabel.innerText = "Sudden violent vehicle crash impact detected!";
        } else if (alarmStatus.reason === "UNCONSCIOUS") {
            reasonLabel.innerText = "Unconscious or unresponsive driver detected (eyes closed, no movement)!";
        } else {
            reasonLabel.innerText = "Critical driver fatigue and drowsiness detected!";
        }
        
        // Trigger voice assistant on countdown start
        if (!isCountdownRunning) {
            isCountdownRunning = true;
            startVoiceAssistant(alarmStatus.reason);
        }
        
        // Sound the siren
        startBuzzerSiren();
    } else if (alarmStatus.state === "EMERGENCY_TRIGGERED") {
        alarmModal.style.display = "flex";
        timerLabel.innerText = "SOS";
        reasonLabel.innerText = "Emergency services dispatched! Relatives & nearest hospital/fire station have been notified.";
        
        // Deactivate voice assistant on emergency trigger
        if (isCountdownRunning) {
            isCountdownRunning = false;
            stopVoiceAssistant();
        }
        
        // Siren continues pulsing rapidly in emergency mode
        startBuzzerSiren();
    } else {
        alarmModal.style.display = "none";
        
        // Reset states
        if (isCountdownRunning) {
            isCountdownRunning = false;
            stopVoiceAssistant();
        }
        stopBuzzerSiren();
    }
}

// --- Voice Assistant Emergency Response ---
function startVoiceAssistant(reason) {
    if (voiceAssistantActive) return;
    voiceAssistantActive = true;
    
    const statusText = document.getElementById("voice-status-text");
    const micIndicator = document.getElementById("voice-mic-indicator");
    const micIcon = document.getElementById("voice-mic-icon");
    
    // Set UI state
    statusText.innerText = "Initializing voice queries...";
    micIndicator.style.backgroundColor = "#4f46e5";
    micIndicator.style.color = "#ffffff";
    micIcon.className = "fa-solid fa-microphone";
    
    // Formulate audio text prompt
    let promptText = "";
    if (reason === "ACCIDENT") {
        promptText = "Accident detected. Are you okay? Please say YES within 10 seconds.";
    } else if (reason === "UNCONSCIOUS") {
        promptText = "Unresponsive driver detected. Are you okay? Please say YES within 10 seconds.";
    } else {
        promptText = "Drowsiness detected. Are you okay? Please say YES within 10 seconds.";
    }
    
    // Speak prompt
    try {
        window.speechSynthesis.cancel(); // Stop any ongoing speech
        const utterance = new SpeechSynthesisUtterance(promptText);
        utterance.rate = 1.0;
        utterance.pitch = 1.0;
        
        utterance.onend = () => {
            if (voiceAssistantActive) {
                startSpeechRecognition();
            }
        };
        window.speechSynthesis.speak(utterance);
        logEvent(`Voice prompt spoken: "${promptText}"`, "info");
    } catch (e) {
        console.error("Speech Synthesis failed:", e);
        // If speaking fails, start recognition anyway
        startSpeechRecognition();
    }
}

function startSpeechRecognition() {
    if (!voiceAssistantActive) return;
    
    const statusText = document.getElementById("voice-status-text");
    const micIndicator = document.getElementById("voice-mic-indicator");
    
    const SpeechRecObj = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecObj) {
        statusText.innerText = "Voice Recognition unsupported by browser.";
        micIndicator.style.backgroundColor = "#ef4444";
        logEvent("Speech recognition API not supported in this browser.", "error");
        return;
    }
    
    try {
        if (speechRecognition) {
            speechRecognition.abort();
        }
        
        speechRecognition = new SpeechRecObj();
        speechRecognition.continuous = true;
        speechRecognition.interimResults = true;
        speechRecognition.lang = 'en-US';
        
        speechRecognition.onstart = () => {
            statusText.innerText = "Listening for 'YES'...";
            micIndicator.style.backgroundColor = "#ea580c"; // Pulsing orange when listening
            micIndicator.style.color = "#ffffff";
            micIndicator.classList.add("mic-listening");
        };
        
        speechRecognition.onresult = (event) => {
            for (let i = event.resultIndex; i < event.results.length; ++i) {
                if (event.results[i].isFinal) {
                    const transcript = event.results[i][0].transcript.trim().toLowerCase();
                    logEvent(`Voice assistant detected: "${transcript}"`, "info");
                    
                    if (transcript.includes("yes") || transcript.includes("yeah") || transcript.includes("ok") || transcript.includes("fine")) {
                        statusText.innerText = "Response accepted! Cancelling alert...";
                        micIndicator.style.backgroundColor = "#22c55e"; // Green
                        micIndicator.classList.remove("mic-listening");
                        
                        // Speak confirmation
                        window.speechSynthesis.cancel();
                        const okUtterance = new SpeechSynthesisUtterance("Response received. Alarm cancelled.");
                        window.speechSynthesis.speak(okUtterance);
                        
                        cancelAlarm();
                        stopVoiceAssistant();
                        break;
                    }
                }
            }
        };
        
        speechRecognition.onerror = (event) => {
            console.error("Speech recognition error:", event.error);
            if (event.error !== "no-speech") {
                statusText.innerText = `Error: ${event.error}`;
            }
        };
        
        speechRecognition.onend = () => {
            // Keep listening until the voice assistant is deactivated
            if (voiceAssistantActive) {
                try {
                    speechRecognition.start();
                } catch (e) {}
            }
        };
        
        speechRecognition.start();
    } catch (e) {
        console.error("Speech Recognition initialization failed:", e);
        statusText.innerText = "Failed to start microphone listener.";
    }
}

function stopVoiceAssistant() {
    voiceAssistantActive = false;
    
    const micIndicator = document.getElementById("voice-mic-indicator");
    const statusText = document.getElementById("voice-status-text");
    
    if (micIndicator) {
        micIndicator.classList.remove("mic-listening");
        micIndicator.style.backgroundColor = "#cbd5e1";
        micIndicator.style.color = "#475569";
    }
    
    if (statusText) {
        statusText.innerText = "Inactive & Standby";
    }
    
    if (speechRecognition) {
        try {
            speechRecognition.abort();
        } catch (e) {}
        speechRecognition = null;
    }
    
    try {
        window.speechSynthesis.cancel();
    } catch (e) {}
}

// --- Alarm Cancel/Respond Actions ---
function cancelAlarm() {
    fetch("/api/respond", { method: "POST" })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                logEvent("Driver pressed responsive button. Safety alert canceled.", "success");
            }
        })
        .catch(err => console.error("Error canceling alarm alerts:", err));
}

// --- Hackathon Simulators ---
function triggerAccident() {
    let lat = null;
    let lon = null;
    if (vehicleMarker) {
        const pos = vehicleMarker.getLatLng();
        lat = pos.lat;
        lon = pos.lng;
    }
    fetch("/api/trigger_accident", { 
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ latitude: lat, longitude: lon })
    })
        .then(res => res.json())
        .then(data => {
            logEvent("Demo Override: Accident collision impact triggered.", "warning");
        });
}

function triggerUnconscious() {
    let lat = null;
    let lon = null;
    if (vehicleMarker) {
        const pos = vehicleMarker.getLatLng();
        lat = pos.lat;
        lon = pos.lng;
    }
    fetch("/api/trigger_unconscious", { 
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ latitude: lat, longitude: lon })
    })
        .then(res => res.json())
        .then(data => {
            logEvent("Demo Override: Driver fainting / unconscious state triggered.", "warning");
        });
}

// --- Configuration Form Fetchers ---
function fetchDriverDetails() {
    fetch("/api/driver")
        .then(res => res.json())
        .then(data => {
            if (data) {
                document.getElementById("driver-name").value = data.name || "Driver";
                document.getElementById("driver-license").value = data.license_number || "";
                document.getElementById("driver-plate").value = data.vehicle_plate || "";
                document.getElementById("driver-email").value = data.email || "";
                document.getElementById("driver-phone").value = data.phone || "";
            }
        });
}

function saveDriverDetails(e) {
    e.preventDefault();
    const payload = {
        name: document.getElementById("driver-name").value,
        license_number: document.getElementById("driver-license").value,
        vehicle_plate: document.getElementById("driver-plate").value,
        email: document.getElementById("driver-email").value,
        phone: document.getElementById("driver-phone").value
    };
    
    fetch("/api/driver", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    })
    .then(res => res.json())
    .then(data => {
        if (data.success) {
            logEvent("Driver details saved to SQLite.", "success");
            alert("Driver details saved successfully!");
        }
    });
}

function fetchContactDetails() {
    fetch("/api/contacts")
        .then(res => res.json())
        .then(data => {
            if (data && data.length >= 2) {
                const c1 = data[0];
                const c2 = data[1];
                
                const box1 = document.querySelector('.contact-entry-card[data-index="0"]');
                box1.querySelector(".contact-name").value = c1.name;
                box1.querySelector(".contact-relation").value = c1.relationship;
                box1.querySelector(".contact-phone").value = c1.phone_number;
                
                const box2 = document.querySelector('.contact-entry-card[data-index="1"]');
                box2.querySelector(".contact-name").value = c2.name;
                box2.querySelector(".contact-relation").value = c2.relationship;
                box2.querySelector(".contact-phone").value = c2.phone_number;
            }
        });
}

function saveContactDetails(e) {
    e.preventDefault();
    const box1 = document.querySelector('.contact-entry-card[data-index="0"]');
    const box2 = document.querySelector('.contact-entry-card[data-index="1"]');
    
    const payload = [
        {
            name: box1.querySelector(".contact-name").value,
            relationship: box1.querySelector(".contact-relation").value,
            phone_number: box1.querySelector(".contact-phone").value
        },
        {
            name: box2.querySelector(".contact-name").value,
            relationship: box2.querySelector(".contact-relation").value,
            phone_number: box2.querySelector(".contact-phone").value
        }
    ];
    
    fetch("/api/contacts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    })
    .then(res => res.json())
    .then(data => {
        if (data.success) {
            logEvent("Emergency contacts list synchronized with SQLite.", "success");
            alert("Emergency contacts updated successfully!");
        }
    });
}

function fetchHistoryData() {
    fetch("/api/history")
        .then(res => res.json())
        .then(data => {
            // Populate Incidents Table
            const incBody = document.getElementById("incidents-table-body");
            incBody.innerHTML = "";
            
            if (data.incidents.length === 0) {
                incBody.innerHTML = `<tr><td colspan="6" class="text-center">No safety incidents logged. Safe driving!</td></tr>`;
            } else {
                data.incidents.forEach(inc => {
                    const row = document.createElement("tr");
                    const date = new Date(inc.timestamp * 1000).toLocaleString();
                    const statusClass = inc.status === "ACTIVE" ? "text-danger" : "text-success";
                    
                    row.innerHTML = `
                        <td>${date}</td>
                        <td><strong>${inc.incident_type}</strong></td>
                        <td>${inc.fatigue_score.toFixed(0)}%</td>
                        <td>${inc.latitude.toFixed(4)}, ${inc.longitude.toFixed(4)}</td>
                        <td><span class="${statusClass}" style="font-weight: 700;">${inc.status}</span></td>
                        <td>${inc.status === "ACTIVE" ? `<button class="btn btn-sm btn-success" onclick="resolveIncident(${inc.id})">Resolve</button>` : `<i class="fa-solid fa-circle-check text-success"></i> Fixed`}</td>
                    `;
                    incBody.appendChild(row);
                });
            }
            
            // Populate Alerts Table
            const alertBody = document.getElementById("alerts-table-body");
            alertBody.innerHTML = "";
            
            if (data.alerts.length === 0) {
                alertBody.innerHTML = `<tr><td colspan="5" class="text-center">No alert transition logs.</td></tr>`;
            } else {
                data.alerts.forEach(al => {
                    const row = document.createElement("tr");
                    const date = new Date(al.timestamp * 1000).toLocaleString();
                    
                    let statusHtml = "N/A (Local Log)";
                    if (al.sms_sent && al.sms_sid && !al.sms_sid.startsWith("MOCK")) {
                        statusHtml = `<span id="status-sid-${al.sms_sid}" class="text-warning"><i class="fa-solid fa-spinner fa-spin"></i> Checking...</span>`;
                        
                        // Trigger async fetch for live Twilio API status
                        fetch(`/api/sms_status/${al.sms_sid}`)
                            .then(res => res.json())
                            .then(statusData => {
                                const badge = document.getElementById(`status-sid-${al.sms_sid}`);
                                if (badge) {
                                    if (statusData.status === "delivered") {
                                        badge.className = "text-success";
                                        badge.style.fontWeight = "700";
                                        badge.innerHTML = `<i class="fa-solid fa-circle-check"></i> Delivered`;
                                    } else if (statusData.status === "failed" || statusData.status === "undelivered" || statusData.status === "error") {
                                        badge.className = "text-danger";
                                        badge.style.fontWeight = "700";
                                        let err = statusData.error_message || "Failed";
                                        if (statusData.error_code) {
                                            err = `Error ${statusData.error_code}: ${err}`;
                                        }
                                        badge.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> ${err}`;
                                    } else {
                                        badge.className = "text-primary";
                                        badge.style.fontWeight = "600";
                                        badge.innerHTML = `<i class="fa-solid fa-circle-dot"></i> Queued (${statusData.status})`;
                                    }
                                }
                            })
                            .catch(err => {
                                const badge = document.getElementById(`status-sid-${al.sms_sid}`);
                                if (badge) badge.innerText = "Error querying status";
                            });
                    } else if (al.sms_sent && al.sms_sid) {
                        statusHtml = `<span class="text-success"><i class="fa-solid fa-circle-check"></i> Mock Sent</span>`;
                    }
                    
                    row.innerHTML = `
                        <td>${date}</td>
                        <td>${al.alert_type}</td>
                        <td>${al.fatigue_score.toFixed(0)}%</td>
                        <td>${al.sms_sent ? `<span class="text-success" style="font-weight:700;"><i class="fa-solid fa-check-double"></i> Yes</span>` : `No`}</td>
                        <td>${statusHtml}</td>
                    `;
                    alertBody.appendChild(row);
                });
            }
        })
        .catch(err => console.error("Error loading SQLite logs data:", err));
}

function resolveIncident(incidentId) {
    if (confirm("Are you sure you want to resolve this safety incident log?")) {
        fetch("/api/resolve_incident", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: incidentId })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                logEvent(`Incident #${incidentId} marked as resolved.`, "success");
                fetchHistoryData();
            } else {
                alert("Failed to resolve incident: " + (data.message || "Unknown error"));
            }
        })
        .catch(err => console.error("Error resolving incident:", err));
    }
}

function fetchTwilioDetails() {
    fetch("/api/twilio")
        .then(res => res.json())
        .then(data => {
            if (data) {
                document.getElementById("twilio-sid").value = data.account_sid || "";
                document.getElementById("twilio-token").value = data.auth_token || "";
                document.getElementById("twilio-from").value = data.from_number || "";
            }
        })
        .catch(err => console.error("Error fetching Twilio config details:", err));
}

function saveTwilioDetails(e) {
    e.preventDefault();
    const payload = {
        account_sid: document.getElementById("twilio-sid").value,
        auth_token: document.getElementById("twilio-token").value,
        from_number: document.getElementById("twilio-from").value
    };
    
    fetch("/api/twilio", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    })
    .then(res => res.json())
    .then(data => {
        if (data.success) {
            logEvent("Twilio credentials updated dynamically in SQLite.", "success");
            alert("Twilio credentials saved successfully!");
        } else {
            alert("Failed to save credentials: " + (data.message || "Unknown error"));
        }
    })
    .catch(err => console.error("Error saving Twilio credentials:", err));
}

function fetchGoogleMapsDetails() {
    fetch("/api/google_maps")
        .then(res => res.json())
        .then(data => {
            if (data) {
                document.getElementById("gmaps-key").value = data.api_key || "";
            }
        })
        .catch(err => console.error("Error fetching Google Maps config details:", err));
}

function saveGoogleMapsDetails(e) {
    e.preventDefault();
    const payload = {
        api_key: document.getElementById("gmaps-key").value
    };
    
    fetch("/api/google_maps", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
    })
    .then(res => res.json())
    .then(data => {
        if (data.success) {
            logEvent("Google Maps API Key updated dynamically in SQLite.", "success");
            alert("Google Maps API Key saved successfully!");
        } else {
            alert("Failed to save API key: " + (data.message || "Unknown error"));
        }
    })
    .catch(err => console.error("Error saving Google Maps API Key:", err));
}
