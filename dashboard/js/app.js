/* Smart Park — Dashboard JavaScript */
const API = '';
let ws = null, currentPage = 'dashboard';
let zoneDrawing = { active: false, type: null, points: [], zones: [] };
let zoneImage = null;
let chartInstances = {};

document.addEventListener('DOMContentLoaded', () => {
    setupNavigation(); setupUpload(); setupZoneEditor();
    updateDateTime(); setInterval(updateDateTime, 1000);
    connectWebSocket(); loadDashboardData(); loadSystemStatus();
});

// ── Navigation ─────────────────────────────
function setupNavigation() {
    document.querySelectorAll('.nav-item').forEach(item => {
        item.addEventListener('click', () => switchPage(item.dataset.page));
    });
    document.getElementById('menu-toggle').addEventListener('click', () => {
        document.getElementById('sidebar').classList.toggle('open');
    });
}

function switchPage(page) {
    currentPage = page;
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    document.querySelector(`[data-page="${page}"]`).classList.add('active');
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.getElementById(`page-${page}`).classList.add('active');
    const titles = { dashboard:'Dashboard', detect:'Detect Violations', violations:'Violation Log', zones:'Zone Editor', owners:'Owner Database', analytics:'Analytics' };
    document.getElementById('page-title').textContent = titles[page] || page;
    if (page === 'violations') loadViolations();
    if (page === 'owners') loadOwners();
    if (page === 'analytics') loadAnalytics();
    if (page === 'dashboard') loadDashboardData();
}

// The API stores naive UTC timestamps (datetime.utcnow) and serialises them
// without a zone; mark them as UTC so the browser shows local time.
function utcDate(s) {
    return new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(s) ? s : s + 'Z');
}

function updateDateTime() {
    document.getElementById('datetime').textContent = new Date().toLocaleString('en-IN', { dateStyle:'medium', timeStyle:'short' });
}

// ── WebSocket ──────────────────────────────
function connectWebSocket() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${location.host}/ws`);
    ws.onopen = () => { document.querySelector('.status-dot').classList.add('online'); document.querySelector('.connection-status span:last-child').textContent = 'Connected'; };
    ws.onmessage = (event) => { const data = JSON.parse(event.data); if (data.type === 'violations') { showToast(`${data.violations.length} new violation(s)!`, 'warning'); loadDashboardData(); } };
    ws.onclose = () => { document.querySelector('.status-dot').classList.remove('online'); document.querySelector('.connection-status span:last-child').textContent = 'Disconnected'; setTimeout(connectWebSocket, 3000); };
}

// ── Dashboard Data ─────────────────────────
async function loadDashboardData() {
    try {
        const stats = await fetch(`${API}/api/violations/stats`).then(r => r.json());
        document.getElementById('stat-total-violations').textContent = stats.total || 0;
        document.getElementById('stat-active').textContent = stats.by_status?.active || 0;
        document.getElementById('stat-notified').textContent = stats.notified || 0;
        document.getElementById('stat-overnight').textContent = stats.by_type?.OVERNIGHT || 0;
        document.getElementById('violation-badge').textContent = stats.by_status?.active || 0;
        updateBreakdown(stats);
        loadRecentViolations();
        loadLeaderboard();
        loadZoneCapacity();
    } catch (e) { console.log('Dashboard data not available yet'); }
}

function updateBreakdown(stats) {
    const types = ['OUT_OF_SLOT','MISALIGNED','WRONG_DIRECTION','BLOCKING_ACCESS','DOUBLE_PARKED','UNREGISTERED','OVERNIGHT'];
    const colors = ['red','orange','purple','purple','blue','red','blue'];
    const labels = ['Out of Slot','Tilted','Wrong Direction','Blocking Access','Double Parked','Unregistered','Overnight'];
    const total = stats.total || 1;
    const container = document.getElementById('violation-breakdown');
    container.innerHTML = types.map((t,i) => {
        const count = stats.by_type?.[t] || 0;
        const pct = Math.round((count/total)*100);
        return `<div class="breakdown-item"><div class="breakdown-bar-container">
            <span class="breakdown-label">${labels[i]}</span>
            <div class="breakdown-bar"><div class="breakdown-fill ${colors[i]}" style="width:${pct}%"></div></div>
            <span class="breakdown-count">${count}</span>
        </div></div>`;
    }).join('');
}

async function loadRecentViolations() {
    try {
        const violations = await fetch(`${API}/api/violations?limit=10`).then(r => r.json());
        const tbody = document.getElementById('recent-violations-body');
        if (!violations.length) { tbody.innerHTML = '<tr><td colspan="6" class="empty-state">No violations yet</td></tr>'; return; }
        tbody.innerHTML = violations.map(v => `<tr>
            <td>${v.detected_at ? utcDate(v.detected_at).toLocaleString('en-IN',{dateStyle:'short',timeStyle:'short'}) : '-'}</td>
            <td><span class="badge badge-${getTypeBadge(v.violation_type)}">${v.label || v.violation_type}</span></td>
            <td style="font-family:monospace;font-weight:600;color:var(--accent-cyan)">${v.plate_number || 'N/A'}</td>
            <td>${v.zone_id || '-'}</td>
            <td><span class="badge badge-${v.status==='active'?'red':'green'}">${v.status}</span></td>
            <td>${v.status==='active' ? `<button class="btn-outline btn-sm" onclick="resolveViolation(${v.id})">Resolve</button>` : '-'}</td>
        </tr>`).join('');
    } catch(e) {}
}

async function loadLeaderboard() {
    try {
        const data = await fetch(`${API}/api/violations/leaderboard?limit=5`).then(r => r.json());
        const container = document.getElementById('leaderboard-container');
        if (!data.leaderboard?.length) { container.innerHTML = '<div class="empty-state">No repeat offenders yet (needs violations linked to a registered plate)</div>'; return; }
        container.innerHTML = data.leaderboard.map((v,i) => {
            const medals = ['🥇','🥈','🥉','4️⃣','5️⃣'];
            return `<div class="leaderboard-item">
                <span class="lb-rank">${medals[i] || (i+1)}</span>
                <div class="lb-info">
                    <span class="lb-plate">${v.plate_number}</span>
                    <span class="lb-owner">${v.owner_name}${v.department ? ' • '+v.department : ''}</span>
                </div>
                <span class="lb-count">${v.violation_count}</span>
            </div>`;
        }).join('');
    } catch(e) {}
}

async function loadZoneCapacity() {
    try {
        const data = await fetch(`${API}/api/zones/capacity`).then(r => r.json());
        const container = document.getElementById('zone-capacity-container');
        if (!data.zones?.length) { container.innerHTML = '<div class="empty-state">No zones configured. Use Zone Editor to define parking areas.</div>'; return; }
        // NOTE: this shows ACTIVE VIOLATIONS per zone, not live occupancy.
        // Occupancy is not measured by the system — see /api/zones/capacity.
        container.innerHTML = data.zones.map(z => {
            const n = z.active_violations || 0;
            const color = n === 0 ? 'var(--accent-green)' : n > 5 ? 'var(--accent-red)' : 'var(--accent-orange)';
            const pct = z.total_slots > 0 ? Math.min(100, Math.round((n / z.total_slots) * 100)) : 0;
            return `<div class="capacity-zone">
                <div class="capacity-header">
                    <strong>${z.name}</strong>
                    <span>${z.total_slots} slots defined • ${z.entry_exit_zones} entry/exit</span>
                </div>
                <div class="capacity-bar"><div class="capacity-fill" style="width:${pct}%;background:${color}"></div></div>
                <div class="capacity-footer">
                    <span style="color:${color}">${n} active violation${n === 1 ? '' : 's'}</span>
                    <span style="color:var(--text-muted);font-size:0.75rem">occupancy not measured</span>
                </div>
            </div>`;
        }).join('');
    } catch(e) {}
}

function getTypeBadge(type) {
    const map = { OUT_OF_SLOT:'red', MISALIGNED:'orange', WRONG_DIRECTION:'purple', BLOCKING_ACCESS:'purple', DOUBLE_PARKED:'blue', UNREGISTERED:'red', OVERNIGHT:'blue' };
    return map[type] || 'red';
}

async function resolveViolation(id) {
    await fetch(`${API}/api/violations/${id}?status=resolved`, { method:'PATCH' });
    showToast('Violation resolved', 'success');
    loadDashboardData();
    if (currentPage === 'violations') loadViolations();
}

// ── Upload & Detection ─────────────────────
function setupUpload() {
    const zone = document.getElementById('upload-zone');
    const input = document.getElementById('image-input');
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('drag-over'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
    zone.addEventListener('drop', (e) => { e.preventDefault(); zone.classList.remove('drag-over'); handleFile(e.dataTransfer.files[0]); });
    input.addEventListener('change', (e) => { if (e.target.files[0]) handleFile(e.target.files[0]); });
}

function resetUpload() {
    window._uploadedFile = null;
    document.getElementById('image-input').value = '';
    document.getElementById('upload-preview').style.display = 'none';
    document.getElementById('upload-zone').style.display = '';
    document.getElementById('detection-results').style.display = 'none';
    const warnBox = document.getElementById('detect-warnings');
    if (warnBox) { warnBox.innerHTML = ''; warnBox.style.display = 'none'; }
}

function handleFile(file) {
    if (!file || !file.type.startsWith('image/')) { showToast('Please upload an image file', 'error'); return; }
    const reader = new FileReader();
    reader.onload = (e) => { document.getElementById('preview-img').src = e.target.result; document.getElementById('upload-preview').style.display = 'block'; document.getElementById('upload-zone').style.display = 'none'; };
    reader.readAsDataURL(file);
    window._uploadedFile = file;
}

async function runDetection() {
    if (!window._uploadedFile) return;
    const loading = document.getElementById('loading-overlay');
    loading.style.display = 'flex';
    const formData = new FormData();
    formData.append('file', window._uploadedFile);
    try {
        const res = await fetch(`${API}/api/detect?extract_plates=true`, { method:'POST', body: formData });
        const data = await res.json().catch(() => ({}));
        loading.style.display = 'none';
        if (!res.ok) { showToast(`Detection failed: ${data.detail || res.statusText}`, 'error'); return; }
        displayResults(data);
    } catch (e) { loading.style.display = 'none'; showToast('Detection failed: ' + e.message, 'error'); }
}

function displayResults(data) {
    document.getElementById('detection-results').style.display = 'block';
    document.getElementById('result-vehicles').textContent = `${data.detections_count} Vehicles`;
    // Count both engines. Showing only the geometric count read as
    // "0 Violations" on frames where the learned stage had in fact flagged
    // vehicles, which is contradictory on screen.
    const nLearned = (data.learned_violations || []).length;
    const nTotal = (data.violations_count || 0) + nLearned;
    document.getElementById('result-violations').textContent =
        `${nTotal} Violation${nTotal === 1 ? '' : 's'}`;
    if (data.annotated_image) document.getElementById('annotated-img').src = `data:image/jpeg;base64,${data.annotated_image}`;

    // Surface server-side warnings (e.g. no zones configured) instead of
    // letting "0 violations" be read as "everything is compliant".
    const warnBox = document.getElementById('detect-warnings');
    if (warnBox) {
        const warns = data.warnings || [];
        warnBox.innerHTML = warns.length
            ? warns.map(w => `<div class="notice notice-warning">⚠️ ${w}</div>`).join('')
            : '';
        warnBox.style.display = warns.length ? 'block' : 'none';
    }

    const vCards = document.getElementById('violation-cards');
    const geomMsg = data.zones_configured === false
        ? '<p style="color:var(--accent-orange)">Geometric rules: not assessed — no parking zones configured.</p>'
        : '<p style="color:var(--text-muted)">Geometric rules: no violations ✅</p>';
    // Vehicle number, matching the #n labels on the annotated image.
    const dets = data.attribute_results || [];
    const vehNo = (v) => {
        const k = dets.findIndex(d => JSON.stringify(d.bbox) === JSON.stringify(v.bbox));
        return k >= 0 ? `Vehicle ${k + 1}: ` : '';
    };
    const card = (v, tag) => `<div class="violation-card"><h5>${vehNo(v)}${v.violation_type.replace(/_/g,' ')}
        <span style="float:right;font-size:0.7rem;opacity:.7">${tag}</span></h5>
        <p>${v.details?.message || ''}</p></div>`;
    const geomHtml = data.violations.map(v => card(v, 'geometric')).join('') || geomMsg;
    const learnHtml = (data.learned_violations || []).map(v => card(v, 'learned')).join('');
    vCards.innerHTML = geomHtml + learnHtml;

    // Learned per-vehicle attributes. Shown for every detected vehicle, with
    // the attributes that are reliable enough to act on marked as such.
    const aCards = document.getElementById('attribute-cards');
    if (aCards) {
        const rs = data.attribute_results || [];
        if (!data.learned_available) {
            aCards.innerHTML = '<p style="color:var(--accent-orange)">Learned compliance model not loaded.</p>';
        } else if (!rs.length) {
            aCards.innerHTML = '<p style="color:var(--text-muted)">No vehicles detected.</p>';
        } else {
            aCards.innerHTML = rs.map((r, i) => {
                const pr = r.probabilities || {};
                // p is the probability of the positive class (outside,
                // wrong_angle, yes); show the confidence of the displayed value.
                const chip = (label, val, p, actionable) => {
                    const bad = (val === 'outside' || val === 'wrong_angle' || val === 'yes');
                    const col = bad ? 'var(--accent-red)' : 'var(--accent-green)';
                    const tag = actionable ? '' : ' <span style="opacity:.55">(info only)</span>';
                    return `<div style="font-size:0.78rem;margin:2px 0">
                        <span style="color:var(--text-muted)">${label}:</span>
                        <strong style="color:${col}">${val}</strong>
                        <span style="color:var(--text-muted)">${((bad ? p : 1 - p)*100).toFixed(0)}%</span>${tag}</div>`;
                };
                // Only actionable attributes (position) make a vehicle a violation;
                // angle and clutter are informational.
                const viol = r.actionable_violation ?? (r.position_status === 'outside');
                return `<div class="violation-card" style="border-left:4px solid ${viol?'var(--accent-red)':'var(--accent-green)'}">
                    <h5 style="margin-bottom:6px;color:var(--text-primary)">Vehicle ${i+1}
                      <span style="float:right;color:${viol?'var(--accent-red)':'var(--accent-green)'}">${viol ? 'violation' : 'proper'}</span></h5>
                    ${chip('position', r.position_status, pr.position_status ?? 0, true)}
                    ${chip('angle', r.angle_status, pr.angle_status ?? 0, false)}
                    ${chip('clutter', r.clutter_status, pr.clutter_status ?? 0, false)}
                </div>`;
            }).join('');
        }
    }

    // Plates of flagged vehicles: the located plate, the OCR reading, and a
    // box for the operator to confirm or correct the number. Confirming links
    // the violation to the registered owner and sends the notice.
    const pCards = document.getElementById('plate-cards');
    pCards.innerHTML = (data.plates || []).filter(p => (p.violation_ids || []).length).map((p, k) => {
        const veh = vehNo({ bbox: p.violation_bbox }).replace(': ', '');
        const guess = p.is_valid ? p.plate_text : (p.preentered_plate || '');
        let ocr = p.plate_text ? `OCR read: <strong>${p.plate_text}</strong> ${p.is_valid ? '✅ valid format' : '⚠️ not a valid plate'}`
                               : 'OCR could not read this plate';
        if (!p.is_valid && p.preentered_plate) ocr += ' • <span style="color:var(--accent-cyan)">pre-entered by operator</span>';
        return `<div class="plate-card" style="display:flex;gap:12px;align-items:center;flex-wrap:wrap">
            ${p.plate_crop ? `<img src="data:image/jpeg;base64,${p.plate_crop}" alt="plate" style="height:60px;border-radius:4px;border:1px solid var(--border)">` : ''}
            <div style="flex:1;min-width:200px">
                <div style="font-size:0.85rem;font-weight:600">${veh || 'Vehicle'} — plate located</div>
                <div style="font-size:0.75rem;color:var(--text-muted);margin:2px 0 6px">${ocr}</div>
                <div style="display:flex;gap:6px">
                    <input id="plate-input-${k}" class="search-input" style="width:150px;text-transform:uppercase" placeholder="e.g. TN01AB1234" value="${guess || ''}">
                    <button class="btn-primary btn-sm" data-vid="${p.violation_ids[0]}" data-k="${k}" onclick="confirmPlate(${p.violation_ids[0]}, ${k})">✔ Confirm &amp; Notify</button>
                </div>
                <div id="plate-result-${k}" style="font-size:0.78rem;margin-top:6px"></div>
            </div></div>`;
    }).join('') || '<p style="color:var(--text-muted)">No flagged vehicles, so no plates were read</p>';
    // One click for every plate that already has a number in its box.
    if ((data.plates || []).some(p => (p.violation_ids || []).length)) {
        pCards.insertAdjacentHTML('afterbegin',
            `<div style="margin-bottom:10px"><button class="btn-primary" onclick="confirmAllPlates()">✔ Confirm all filled plates &amp; notify owners</button></div>`);
    }

    if (data.zones_configured === false) {
        showToast(nLearned
            ? `No zones configured — ${nLearned} violation(s) found by the learned model`
            : 'Detection ran. No zones configured, and the learned model found no violations',
            nLearned ? 'warning' : 'info');
    } else {
        showToast(`Detection complete: ${data.violations_count} violation(s)`, data.violations_count > 0 ? 'warning' : 'success');
    }
    loadSystemStatus();
}

// Confirms every plate box that has a number, once per plate: two detections
// of the same bike carry the same number and should produce one notice.
async function confirmAllPlates() {
    const seen = new Set();
    let n = 0;
    for (const btn of document.querySelectorAll('#plate-cards button[data-vid]')) {
        const k = btn.dataset.k;
        const val = (document.getElementById(`plate-input-${k}`).value || '').toUpperCase().replace(/[^A-Z0-9]/g, '');
        if (!val) continue;
        if (seen.has(val)) {
            document.getElementById(`plate-result-${k}`).innerHTML =
                `<span style="color:var(--text-muted)">Same vehicle as an earlier card (${val}) — no second notice</span>`;
            continue;
        }
        seen.add(val);
        await confirmPlate(Number(btn.dataset.vid), k);
        n++;
    }
    showToast(n ? `${n} plate(s) confirmed` : 'No plate numbers filled in', n ? 'success' : 'warning');
}

async function confirmPlate(violationId, k) {
    const input = document.getElementById(`plate-input-${k}`);
    const out = document.getElementById(`plate-result-${k}`);
    const plate = (input.value || '').trim();
    if (!plate) { showToast('Type the plate number first', 'warning'); return; }
    out.innerHTML = '<span style="color:var(--text-muted)">Saving…</span>';
    try {
        const res = await fetch(`${API}/api/violations/${violationId}/plate`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ plate_number: plate }) });
        const d = await res.json();
        if (!res.ok) { out.innerHTML = `<span style="color:var(--accent-red)">${d.detail || 'Failed'}</span>`; return; }
        input.value = d.plate_number;
        if (d.registered) {
            out.innerHTML = `Owner: <strong>${d.owner.name}</strong>${d.owner.department ? ' • ' + d.owner.department : ''}<br>` +
                (d.notified ? `<span style="color:var(--accent-green)">📧 Notice e-mailed to ${d.owner.email}</span>`
                            : `<span style="color:var(--accent-orange)">E-mail not sent: ${d.email_error}</span>`);
            showToast(d.notified ? `Notice sent to ${d.owner.name}` : `Linked to ${d.owner.name}; e-mail not sent`, d.notified ? 'success' : 'warning');
        } else {
            out.innerHTML = `<span style="color:var(--accent-red)">${d.plate_number} is not registered — UNREGISTERED violation recorded</span>`;
            showToast(`${d.plate_number}: unregistered vehicle recorded`, 'warning');
        }
        loadDashboardData();
    } catch (e) { out.innerHTML = `<span style="color:var(--accent-red)">${e.message}</span>`; }
}

// ── System Status Banner ───────────────────
async function loadSystemStatus() {
    try {
        const s = await fetch(`${API}/api/system/status`).then(r => r.json());
        const el = document.getElementById('system-status-bar');
        if (!el) return;
        const bits = [];
        if (s.vehicle_model?.loaded) {
            bits.push(`<span>Detector: <strong>${s.vehicle_model.loaded}</strong>${s.vehicle_model.is_custom ? ' (fine-tuned)' : ' (stock COCO)'}</span>`);
        }
        const z = s.zones || {};
        bits.push(z.configured
            ? `<span>Zones: <strong>${z.slots} slots</strong>, ${z.entry_exit_zones} entry/exit</span>`
            : `<span style="color:var(--accent-orange)"><strong>No zones configured</strong> — zone rules off</span>`);
        const ac = s.attribute_classifier || {};
        bits.push(ac.available
            ? `<span>Learned compliance: <strong>active</strong> (no zones needed, ${ac.trained_on_instances} training instances)</span>`
            : `<span style="color:var(--accent-orange)">Learned compliance: <strong>not loaded</strong></span>`);
        bits.push(`<span>Email: ${s.email_configured ? `<strong>configured</strong>${s.email_server ? ' (' + s.email_server + ')' : ''}` : '<span style="color:var(--text-muted)">not configured</span>'}</span>`);
        el.innerHTML = bits.join(' &nbsp;•&nbsp; ');
        el.style.display = 'block';
    } catch(e) {}
}

// ── Violations Page ────────────────────────
async function loadViolations() {
    try {
        const type = document.getElementById('filter-type')?.value || '';
        const status = document.getElementById('filter-status')?.value || '';
        let url = `${API}/api/violations?limit=100`;
        if (type) url += `&violation_type=${type}`;
        if (status) url += `&status=${status}`;
        const data = await fetch(url).then(r => r.json());
        const tbody = document.getElementById('violations-table-body');
        if (!data.length) { tbody.innerHTML = '<tr><td colspan="10" class="empty-state">No violations found</td></tr>'; return; }
        tbody.innerHTML = data.map(v => `<tr>
            <td>#${v.id}</td>
            <td>${v.detected_at ? utcDate(v.detected_at).toLocaleString('en-IN',{dateStyle:'short',timeStyle:'short'}) : '-'}</td>
            <td><span class="badge badge-${getTypeBadge(v.violation_type)}">${v.label}</span></td>
            <td style="font-family:monospace;font-weight:600;color:var(--accent-cyan)">${v.plate_number || 'N/A'}</td>
            <td>${v.zone_id || '-'}</td>
            <td>${v.angle_deviation ? v.angle_deviation.toFixed(1) + '°' : '-'}</td>
            <td>${v.image_url ? `<a href="${v.image_url}" target="_blank" rel="noopener" title="Open evidence image"><img src="${v.image_url}" alt="evidence" style="height:40px;border-radius:4px;border:1px solid var(--border,#333)"></a>` : '—'}</td>
            <td><span class="badge badge-${v.status==='active'?'red':v.status==='resolved'?'green':'orange'}">${v.status}</span></td>
            <td>${v.notified ? '✅' : '—'}</td>
            <td>${v.status==='active' ? `<button class="btn-outline btn-sm" onclick="resolveViolation(${v.id})">Resolve</button> <button class="btn-danger btn-sm" onclick="dismissViolation(${v.id})">Dismiss</button>` : '-'}</td>
        </tr>`).join('');
    } catch(e) {}
}

async function dismissViolation(id) {
    await fetch(`${API}/api/violations/${id}?status=dismissed`, { method:'PATCH' });
    showToast('Violation dismissed', 'info'); loadViolations();
}

// ── Owners Page ────────────────────────────
async function loadOwners(search = '') {
    try {
        let url = `${API}/api/owners?limit=100`;
        if (search) url += `&search=${encodeURIComponent(search)}`;
        const data = await fetch(url).then(r => r.json());
        const tbody = document.getElementById('owners-table-body');
        if (!data.length) { tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No owners registered</td></tr>'; return; }
        tbody.innerHTML = data.map(o => `<tr>
            <td><strong>${o.name}</strong></td>
            <td style="font-family:monospace;font-weight:600;color:var(--accent-cyan)">${o.plate_number}</td>
            <td>${o.email || '-'}</td><td>${o.phone || '-'}</td><td>${o.department || '-'}</td>
            <td><span class="badge badge-${o.role==='faculty'?'purple':o.role==='staff'?'orange':'blue'}">${o.role}</span></td>
            <td><button class="btn-danger btn-sm" onclick="deleteOwner(${o.id})">Delete</button></td>
        </tr>`).join('');
    } catch(e) {}
}

function searchOwners() { loadOwners(document.getElementById('owner-search').value); }
function showAddOwnerModal() { document.getElementById('add-owner-modal').style.display = 'flex'; }
function hideModal(id) { document.getElementById(id).style.display = 'none'; }

async function addOwner() {
    const body = { name: document.getElementById('owner-name').value, plate_number: document.getElementById('owner-plate').value.toUpperCase(), email: document.getElementById('owner-email').value || null, phone: document.getElementById('owner-phone').value || null, department: document.getElementById('owner-dept').value || null, role: document.getElementById('owner-role').value, registration_id: document.getElementById('owner-regid').value || null };
    if (!body.name || !body.plate_number) { showToast('Name and plate required', 'error'); return; }
    try {
        const res = await fetch(`${API}/api/owners`, { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
        if (res.ok) { hideModal('add-owner-modal'); showToast('Owner added!', 'success'); loadOwners(); }
        else { const err = await res.json(); showToast(err.detail || 'Failed', 'error'); }
    } catch(e) { showToast('Error: ' + e.message, 'error'); }
}

async function deleteOwner(id) {
    if (!confirm('Delete this owner?')) return;
    await fetch(`${API}/api/owners/${id}`, { method:'DELETE' });
    showToast('Owner deleted', 'success'); loadOwners();
}

// ── Analytics (Chart.js) ───────────────────
async function loadAnalytics() {
    try {
        const stats = await fetch(`${API}/api/violations/stats`).then(r => r.json());
        document.getElementById('analytics-total').textContent = stats.total || 0;
        document.getElementById('analytics-recent').textContent = stats.recent_24h || 0;
        document.getElementById('analytics-notified').textContent = stats.notified || 0;
        renderTypeChart(stats);
        renderStatusDoughnut(stats);
        loadTimelineChart();
        loadAnalyticsLeaderboard();
    } catch(e) {}
}

function renderTypeChart(stats) {
    const ctx = document.getElementById('chart-type-distribution');
    if (chartInstances.typeChart) chartInstances.typeChart.destroy();
    const types = ['OUT_OF_SLOT','MISALIGNED','WRONG_DIRECTION','BLOCKING_ACCESS','DOUBLE_PARKED','UNREGISTERED','OVERNIGHT'];
    const labels = ['Out of Slot','Tilted','Wrong Dir.','Blocking','Double Park','Unregistered','Overnight'];
    const colors = ['#ef4444','#f97316','#8b5cf6','#a855f7','#3b82f6','#dc2626','#06b6d4'];
    chartInstances.typeChart = new Chart(ctx, {
        type: 'bar',
        data: { labels, datasets: [{ label: 'Violations', data: types.map(t => stats.by_type?.[t] || 0), backgroundColor: colors, borderRadius: 8, borderSkipped: false }] },
        options: { responsive: true, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }, x: { ticks: { color: '#94a3b8' }, grid: { display: false } } } }
    });
}

function renderStatusDoughnut(stats) {
    const ctx = document.getElementById('chart-status-doughnut');
    if (chartInstances.statusChart) chartInstances.statusChart.destroy();
    chartInstances.statusChart = new Chart(ctx, {
        type: 'doughnut',
        data: { labels: ['Active','Resolved','Dismissed'], datasets: [{ data: [stats.by_status?.active||0, stats.by_status?.resolved||0, stats.by_status?.dismissed||0], backgroundColor: ['#ef4444','#22c55e','#f97316'], borderWidth: 0 }] },
        options: { responsive: true, cutout: '65%', plugins: { legend: { position: 'bottom', labels: { color: '#94a3b8', padding: 16 } } } }
    });
}

async function loadTimelineChart() {
    try {
        const data = await fetch(`${API}/api/violations/timeline?days=7`).then(r => r.json());
        const ctx = document.getElementById('chart-timeline');
        if (chartInstances.timelineChart) chartInstances.timelineChart.destroy();
        const timeline = data.timeline || [];
        chartInstances.timelineChart = new Chart(ctx, {
            type: 'line',
            data: { labels: timeline.map(d => d.date), datasets: [{ label: 'Violations', data: timeline.map(d => d.count), borderColor: '#8b5cf6', backgroundColor: 'rgba(139,92,246,0.1)', fill: true, tension: 0.4, pointRadius: 5, pointBackgroundColor: '#8b5cf6' }] },
            options: { responsive: true, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }, x: { ticks: { color: '#94a3b8' }, grid: { display: false } } } }
        });
    } catch(e) {}
}

async function loadAnalyticsLeaderboard() {
    try {
        const data = await fetch(`${API}/api/violations/leaderboard?limit=5`).then(r => r.json());
        const container = document.getElementById('analytics-leaderboard');
        if (!data.leaderboard?.length) { container.innerHTML = '<div class="empty-state">No repeat offenders yet (needs violations linked to a registered plate)</div>'; return; }
        container.innerHTML = data.leaderboard.map((v,i) => `<div class="leaderboard-item"><span class="lb-rank">${i+1}</span><div class="lb-info"><span class="lb-plate">${v.plate_number}</span><span class="lb-owner">${v.owner_name}</span></div><span class="lb-count">${v.violation_count}</span></div>`).join('');
    } catch(e) {}
}

// ── Zone Editor ────────────────────────────
function setupZoneEditor() {
    document.getElementById('zone-image-input').addEventListener('change', (e) => {
        if (!e.target.files[0]) return;
        window._zoneFile = e.target.files[0];   // kept so it can be sent for calibration
        const reader = new FileReader();
        reader.onload = (ev) => { zoneImage = new Image(); zoneImage.onload = () => initZoneCanvas(); zoneImage.src = ev.target.result; };
        reader.readAsDataURL(e.target.files[0]);
    });
}

function initZoneCanvas() {
    document.getElementById('zone-upload').style.display = 'none';
    document.getElementById('zone-canvas-container').style.display = 'block';
    const canvas = document.getElementById('zone-canvas');
    canvas.width = zoneImage.naturalWidth; canvas.height = zoneImage.naturalHeight;
    drawZoneCanvas();
    // Attach once — initZoneCanvas() runs again whenever a new reference image
    // is loaded, and duplicate listeners would add each clicked point twice.
    if (!canvas.dataset.listenersAttached) {
        canvas.addEventListener('click', onCanvasClick);
        canvas.addEventListener('dblclick', onCanvasDblClick);
        canvas.dataset.listenersAttached = '1';
    }
    loadExistingZones();
}

// Pull the zones already saved on the server into the editor. Without this the
// editor always started empty and saveZones() replaced the stored config, so
// re-opening the editor and saving silently discarded previously drawn zones.
async function loadExistingZones() {
    try {
        const data = await fetch(`${API}/api/zones`).then(r => r.json());
        const zones = data.zones || {};
        const loaded = [];
        Object.values(zones).forEach(z => {
            (z.slots || []).forEach(s => {
                if (s.polygon && s.polygon.length >= 3) loaded.push({ id: s.id, type: 'slot', points: s.polygon });
            });
            (z.entry_exit_zones || []).forEach(e => {
                if (e.polygon && e.polygon.length >= 3) {
                    loaded.push({ id: e.id, type: (e.type === 'exit' ? 'exit' : 'entry'), points: e.polygon });
                }
            });
        });
        if (loaded.length) {
            zoneDrawing.zones = loaded;
            drawZoneCanvas();
            updateZoneList();
            showToast(`Loaded ${loaded.length} existing zone(s) for editing`, 'info');
        }
        // Restore the expected angle already stored on a saved slot, so
        // re-editing does not silently reset it to the default.
        const savedAngle = Object.values(zones)
            .flatMap(z => z.slots || [])
            .map(sl => sl.orientation_angle)
            .find(a => typeof a === 'number');
        if (savedAngle !== undefined) {
            document.getElementById('zone-expected-angle').value = savedAngle;
        } else {
            // Nothing stored yet - calibrate from this image automatically.
            // Leaving the default of 90 here caused correctly parked vehicles
            // to be reported as MISALIGNED, because the underlying angle is a
            // bounding-box aspect ratio that reads ~52-65 for an upright bike.
            await calibrateExpectedAngle({ silent: true });
        }
        updateDrawStatus();
    } catch (e) { /* editor still usable with an empty canvas */ }
}

function drawZoneCanvas() {
    // Nothing to draw on until a reference image is loaded; the toolbar
    // buttons (Clear All, Undo) can be pressed before that.
    if (!zoneImage) return;
    const canvas = document.getElementById('zone-canvas');
    const ctx = canvas.getContext('2d');
    ctx.drawImage(zoneImage, 0, 0);
    zoneDrawing.zones.forEach(z => {
        ctx.beginPath();
        z.points.forEach((p,j) => j===0 ? ctx.moveTo(p[0],p[1]) : ctx.lineTo(p[0],p[1]));
        ctx.closePath();
        const colors = { slot: 'rgba(34,197,94,0.25)', entry: 'rgba(59,130,246,0.25)', exit: 'rgba(239,68,68,0.25)' };
        const strokes = { slot: '#22c55e', entry: '#3b82f6', exit: '#ef4444' };
        ctx.fillStyle = colors[z.type] || colors.slot; ctx.fill();
        ctx.strokeStyle = strokes[z.type] || strokes.slot; ctx.lineWidth = 2; ctx.stroke();
        const cx = z.points.reduce((s,p) => s+p[0],0)/z.points.length;
        const cy = z.points.reduce((s,p) => s+p[1],0)/z.points.length;
        ctx.fillStyle = '#fff'; ctx.font = 'bold 14px Inter';
        const labelMap = { slot: z.id, entry: `▶ ${z.id} IN`, exit: `◀ ${z.id} OUT` };
        ctx.fillText(labelMap[z.type] || z.id, cx-20, cy+5);
    });
    if (zoneDrawing.points.length > 0) {
        ctx.beginPath();
        zoneDrawing.points.forEach((p,i) => i===0 ? ctx.moveTo(p[0],p[1]) : ctx.lineTo(p[0],p[1]));
        ctx.strokeStyle = '#8b5cf6'; ctx.lineWidth = 2; ctx.stroke();
        zoneDrawing.points.forEach(p => { ctx.beginPath(); ctx.arc(p[0],p[1],5,0,Math.PI*2); ctx.fillStyle='#8b5cf6'; ctx.fill(); });
    }
}

function onCanvasClick(e) {
    if (!zoneDrawing.active) return;
    const canvas = document.getElementById('zone-canvas');
    const rect = canvas.getBoundingClientRect();
    const x = Math.round((e.clientX-rect.left)*(canvas.width/rect.width));
    const y = Math.round((e.clientY-rect.top)*(canvas.height/rect.height));
    zoneDrawing.points.push([x,y]); drawZoneCanvas(); updateDrawStatus();
}

// Commit the polygon currently being drawn into the saved zone list.
// Returns true if a zone was added.
function commitShape(points) {
    if (!points || points.length < 3) {
        showToast('Place at least 3 corners first', 'warning');
        return false;
    }
    const type = zoneDrawing.type || 'slot';
    const prefix = { slot:'S', entry:'EN', exit:'EX' };
    const id = `${prefix[type]}${zoneDrawing.zones.filter(z=>z.type===type).length+1}`;
    zoneDrawing.zones.push({ id, type, points: points.map(p => [p[0], p[1]]) });
    zoneDrawing.points = [];
    zoneDrawing.active = false;
    drawZoneCanvas(); updateZoneList(); updateDrawStatus();
    showToast(`${type === 'slot' ? 'Slot' : type} ${id} added (${zoneDrawing.zones.length} total)`, 'success');
    return true;
}

// Explicit button. Clearer than relying on a double-click, which is easy to
// miss and was the reason drawn shapes were never committed before saving.
function finishShape() {
    if (!zoneDrawing.active) { showToast('Click "+ Add Slot" first', 'warning'); return; }
    commitShape(zoneDrawing.points);
}

function onCanvasDblClick(e) {
    if (!zoneDrawing.active) return;
    // A double-click also fires two ordinary click events first, so two spurious
    // corners have already been appended by the time we get here. Drop them.
    commitShape(zoneDrawing.points.slice(0, -2));
}

function undoPoint() {
    if (zoneDrawing.points.length) { zoneDrawing.points.pop(); drawZoneCanvas(); updateDrawStatus(); }
    else showToast('Nothing to undo', 'info');
}

// Keeps the instruction line honest about what the editor is actually holding,
// so an uncommitted shape can never be mistaken for a saved one.
function updateDrawStatus(msg) {
    const el = document.getElementById('zone-instructions');
    if (!el) return;
    if (msg) { el.textContent = msg; return; }
    const n = zoneDrawing.points.length;
    if (zoneDrawing.active) {
        el.textContent = n === 0
            ? `Drawing ${zoneDrawing.type}: click each corner of the bay on the image.`
            : `Drawing ${zoneDrawing.type}: ${n} corner${n===1?'':'s'} placed. ` +
              `${n >= 3 ? 'Click "Finish Shape" (or double-click) to complete it.' : 'Place at least 3.'}`;
    } else {
        el.textContent = zoneDrawing.zones.length
            ? `${zoneDrawing.zones.length} zone(s) ready. Add more, or click "Save Zones".`
            : 'Click "+ Add Slot" to begin tracing a parking bay.';
    }
}

function startDrawingSlot() { zoneDrawing.active=true; zoneDrawing.type='slot'; zoneDrawing.points=[]; updateDrawStatus(); }
function startDrawingEntry() { zoneDrawing.active=true; zoneDrawing.type='entry'; zoneDrawing.points=[]; updateDrawStatus(); }
function startDrawingExit() { zoneDrawing.active=true; zoneDrawing.type='exit'; zoneDrawing.points=[]; updateDrawStatus(); }
function clearZones() { zoneDrawing.zones=[]; zoneDrawing.points=[]; zoneDrawing.active=false; drawZoneCanvas(); updateZoneList(); updateDrawStatus(); }

function updateZoneList() {
    const list = document.getElementById('zone-list');
    const colorMap = { slot:'var(--accent-green)', entry:'var(--accent-blue)', exit:'var(--accent-red)' };
    const labelMap = { slot:'Parking Slot', entry:'Entry Point', exit:'Exit Point' };
    list.innerHTML = zoneDrawing.zones.map(z => `<div class="zone-item"><strong style="color:${colorMap[z.type]}">${z.id}</strong><span style="font-size:0.8rem;color:var(--text-muted);margin-left:8px">${labelMap[z.type]} • ${z.points.length} points</span></div>`).join('');
}

// Expected orientation written onto each slot. Compared against the detector's
// bounding-box aspect-ratio proxy — see calibrateExpectedAngle() and the README.
function getExpectedAngle() {
    const v = parseFloat(document.getElementById('zone-expected-angle')?.value);
    return Number.isFinite(v) ? v : 90;
}

async function calibrateExpectedAngle(opts = {}) {
    if (!window._zoneFile) {
        if (!opts.silent) showToast('Upload a reference image first', 'warning');
        return;
    }
    const fd = new FormData();
    fd.append('file', window._zoneFile);
    try {
        const r = await fetch(`${API}/api/zones/calibrate`, { method:'POST', body: fd });
        const d = await r.json();
        if (d.suggested_angle === null || d.suggested_angle === undefined) {
            if (!opts.silent) showToast(d.message || 'Could not calibrate', 'warning');
            return;
        }
        document.getElementById('zone-expected-angle').value = d.suggested_angle;
        showToast(`Expected angle calibrated to ${d.suggested_angle}° from ${d.vehicles_detected} vehicle(s) in this image`, 'success');
    } catch(e) { if (!opts.silent) showToast('Calibration failed', 'error'); }
}

async function saveZones() {
    // Commit whatever is still being drawn. Previously an unfinished polygon was
    // silently discarded, so a user who traced bays and pressed Save got
    // "Saved 0 slot(s)" while their shapes were still on screen.
    if (zoneDrawing.active && zoneDrawing.points.length >= 3) {
        commitShape(zoneDrawing.points);
    }
    if (!zoneDrawing.zones.length) {
        // Saving nothing removes every zone, which switches the rule-based
        // engine off. Allowed, but only on purpose.
        if (!confirm('No zones drawn. Save anyway and remove all saved zones? Zone-based checking will be switched off; the learned model keeps working.')) return;
        try {
            const res = await fetch(`${API}/api/zones`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({zones:{}}) });
            if (!res.ok) { showToast('Failed to save zones', 'error'); return; }
            showToast('All zones removed - zone-based checking is off', 'success');
            loadSystemStatus(); loadZoneCapacity();
        } catch(e) { showToast('Failed to save zones', 'error'); }
        return;
    }
    const expectedAngle = getExpectedAngle();
    const zones = { zone_custom: { name:'Custom Zone', slots:[], entry_exit_zones:[], boundary:[] } };
    zoneDrawing.zones.forEach(z => {
        if (z.type==='slot') zones.zone_custom.slots.push({ id:z.id, polygon:z.points, orientation_angle:expectedAngle, type:'two_wheeler' });
        else zones.zone_custom.entry_exit_zones.push({ id:z.id, polygon:z.points, type:z.type, direction: z.type==='entry'?'in':'out' });
    });
    try {
        const res = await fetch(`${API}/api/zones`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({zones}) });
        if (!res.ok) { showToast('Failed to save zones', 'error'); return; }
        const nSlots = zones.zone_custom.slots.length;
        const nEntry = zones.zone_custom.entry_exit_zones.length;
        showToast(`Saved ${nSlots} slot(s) and ${nEntry} entry/exit zone(s)`, 'success');
        loadSystemStatus();
        loadZoneCapacity();
    } catch(e) { showToast('Failed to save zones', 'error'); }
}

// ── Toast ──────────────────────────────────
function showToast(message, type='info') {
    const container = document.getElementById('toast-container');
    const icons = { success:'✅', error:'❌', warning:'⚠️', info:'ℹ️' };
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `<span>${icons[type]||''}</span><span>${message}</span>`;
    container.appendChild(toast);
    setTimeout(() => { toast.style.opacity='0'; toast.style.transform='translateX(100%)'; setTimeout(()=>toast.remove(),300); }, 4000);
}
