const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const save = (name, text, type) => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; a.click(); };

function openTab(id) {
  $$('nav button').forEach(b => b.classList.toggle('on', b.dataset.tab === id));
  $$('.tab').forEach(t => t.classList.toggle('on', t.id === id));
  if (id === 'hospitals') initMap();
  if (id === 'askdoc') chatOpened();
}
$$('nav button').forEach(b => b.onclick = () => openTab(b.dataset.tab));
$('#toHosp').onclick = () => openTab('hospitals');
$('#toDoctor').onclick = () => { $('#sharefirst').checked = !!data; openTab('askdoc'); };
$('#nolungsDoctor').onclick = () => { $('#nolungs').hidden = true; $('#sharefirst').checked = true; openTab('askdoc'); };
$('#nolungsClose').onclick = () => { $('#nolungs').hidden = true; };

/* the top bar stays in view; the X-ray viewer sits just below it */
const headerHeight = () => document.documentElement.style.setProperty('--head', $('header').offsetHeight + 'px');
addEventListener('resize', headerHeight); headerHeight();

/* ---------- analysis ---------- */
let file = null, data = null, mode = 'original', preview = '', history_ = [];
let unreadable = null;    // an X-ray the app could not read (no lungs found): it can still go to a doctor
let request = 0;          // answers to older requests are ignored, so a result never sits beside the wrong scan

function showImage(src) { $('#img').src = src || ''; $('#img').hidden = !src; $('#empty').hidden = !!src; }

function clearResult() {
  request++; data = null; unreadable = null; mode = 'original';
  $('#label').textContent = file ? 'Ready to check' : 'No X-ray yet';
  $('#verdict').className = 'verdict';
  $('#hint').hidden = false; $('#result').hidden = true; $('#caption').textContent = '';
  $('#modes').hidden = true; $('#force').hidden = true; $('#warnings').innerHTML = '';
  $('#insights').className = 'mut'; $('#insights').textContent = 'The report appears here with the result.';
  $('#dl').hidden = true; $('#msg').textContent = '';
  $('#go').disabled = !file; $('#go').textContent = 'Check X-ray';
  $$('#history button').forEach(b => b.classList.remove('on'));
  showImage(preview);
}

function setFile(f) {
  if (!f) return;
  if (!f.type.startsWith('image/')) { $('#msg').textContent = 'Choose a JPG or PNG image.'; return; }
  file = f; preview = URL.createObjectURL(f); clearResult();
}
$('#file').onchange = e => { setFile(e.target.files[0]); e.target.value = ''; };
const viewer = $('#viewer');
['dragenter', 'dragover'].forEach(n => viewer.addEventListener(n, e => { e.preventDefault(); viewer.classList.add('hot'); }));
['dragleave', 'drop'].forEach(n => viewer.addEventListener(n, e => { e.preventDefault(); viewer.classList.remove('hot'); }));
viewer.addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
['#name', '#age', '#sex'].forEach(s => $(s).addEventListener('input', () => { if (data) clearResult(); }));

async function analyze({force = false} = {}) {
  const mine = ++request, scan = file;
  const body = new FormData();
  body.append('file', scan); body.append('name', $('#name').value);
  body.append('age', $('#age').value); body.append('sex', $('#sex').value);
  body.append('force', force);
  $('#go').disabled = true; $('#go').textContent = 'Checking…'; $('#msg').textContent = '';
  try {
    const r = await fetch('/api/analyze', {method: 'POST', body});
    const d = await r.json();
    if (mine !== request) return;
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : 'The check did not work. Try again.');
    if (d.rejected) {
      clearResult();
      $('#label').textContent = 'Check this picture';
      $('#hint').hidden = true;
      $('#warnings').innerHTML = `<p>${esc(d.rejected)}</p>`;
      if (d.no_lungs) {                   // no result at all: send the X-ray to a doctor instead
        unreadable = d.original;
        $('#label').textContent = 'Please ask a doctor';
        $('#nolungsText').textContent = d.rejected;
        $('#nolungs').hidden = false; $('#nolungsDoctor').focus();
      } else $('#force').hidden = false;
      return;
    }
    const entry = {d, file: scan, preview};
    const old = history_.findIndex(h => h.file === scan);
    if (old >= 0) history_[old] = entry; else history_.unshift(entry);
    show(entry); drawHistory(scan);
  } catch (e) {
    if (mine !== request) return;
    clearResult(); $('#msg').textContent = e.message;
  } finally {
    if (mine === request || data) { $('#go').disabled = !file; $('#go').textContent = 'Check X-ray'; }
  }
}
$('#go').onclick = () => analyze();
$('#force').onclick = () => analyze({force: true});
function show(entry) {
  const d = entry.d, pneu = d.label === 'Pneumonia', pct = Math.round(d.confidence * 100);
  data = entry; mode = 'original';
  $('#verdict').className = 'verdict ' + (pneu ? 'pneu' : 'ok');
  $('#label').textContent = d.label;
  $('#hint').hidden = true; $('#result').hidden = false; $('#force').hidden = true;
  $('#score').textContent = pct + '%'; $('#bar').style.width = pct + '%';
  $('#warnings').innerHTML = d.warnings.map(w => `<p>${esc(w)}</p>`).join('');
  $('#insights').className = ''; $('#insights').innerHTML = reportHtml(d.report); $('#dl').hidden = false;
  $('#modes').hidden = false;
  $$('.modes button').forEach(b => { b.disabled = !d[b.dataset.mode]; });
  setMode(d.heatmap && d.marked ? 'heatmap' : 'original');
}
/* The report text (also the download) has sections in capitals. Shown in the sidebar from the findings on,
   because the result itself is already in the box above it. */
const SECTION_TITLES = {'WHAT WAS SEEN': 'Findings', 'WHAT TO DO': 'Recommended next steps',
  'GET URGENT HELP IF YOU HAVE': 'Seek urgent care if you have', 'PLEASE NOTE': 'Important'};
function reportHtml(text) {
  const blocks = text.split('\n\n'), who = blocks[0].split('\n').filter(l => /^(Patient|Details):/.test(l));
  let html = who.length ? `<p class="mut">${who.map(esc).join('<br>')}</p>` : '';
  for (const block of blocks.slice(1)) {
    const [head, ...lines] = block.split('\n');
    if (!(head in SECTION_TITLES)) continue;
    const items = lines.filter(l => l.startsWith('- ')).map(l => `<li>${esc(l.slice(2))}</li>`).join('');
    const prose = lines.filter(l => !l.startsWith('- ')).map(l => `<p>${esc(l)}</p>`).join('');
    html += `<h3>${SECTION_TITLES[head]}</h3>${prose}${items ? `<ul>${items}</ul>` : ''}`;
  }
  return html;
}
function setMode(m) {
  mode = m;
  showImage(data.d[m]);
  $('#legend').hidden = !(m === 'heatmap' && data.d.marked);
  $('#caption').textContent = {original: '',
    heatmap: !data.d.marked ? 'Nothing in this X-ray looked like pneumonia, so nothing is coloured.'
      : data.d.label === 'Pneumonia' ? 'Red and yellow show the parts that looked most like pneumonia.'
      : 'Faint colours show parts that looked a little like pneumonia. This is not enough for a diagnosis.'}[m];
  $$('.modes button').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
}
$$('.modes button').forEach(b => b.onclick = () => setMode(b.dataset.mode));
$('#dl').onclick = () => data && save('lungcare_report.txt', data.d.report, 'text/plain');

function drawHistory(current) {
  $('#scans').hidden = !history_.length;
  $('#history').innerHTML = history_.map((h, i) =>
    `<button data-i="${i}" class="${h.file === current ? 'on' : ''}"><img src="${h.d.original}" alt=""><span>${esc(h.d.label)} ${Math.round(h.d.confidence * 100)}%</span></button>`).join('');
}
$('#history').onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  const h = history_[+b.dataset.i];
  file = h.file; preview = h.preview; clearResult(); show(h); drawHistory(file); $('#go').disabled = false;
};

/* ---------- model performance (real numbers saved by the training notebook) ---------- */
fetch('/api/metrics').then(r => r.json()).then(m => {
  const t = m.at_final_threshold, box = $('#perf');
  if (!t) { box.textContent = 'No test results yet. Put classifier_test_metrics.json from the training notebook in the models folder.'; return; }
  const tiles = [
    ['Accuracy', (t.accuracy * 100).toFixed(1) + '%', 'How often the answer was right.'],
    ['Sensitivity', (t.recall * 100).toFixed(1) + '%', 'Of the X-rays with pneumonia, how many it found.'],
    ['Specificity', (t.specificity * 100).toFixed(1) + '%', 'Of the normal X-rays, how many it called normal.'],
    ['AUC score', m.roc_auc.toFixed(3), 'How well it tells the two apart. 1.0 is perfect, 0.5 is guessing.']];
  let html = '<div class="scores">' + tiles.map(([k, v, why]) => `<div><span>${k}</span><b>${v}</b><small>${why}</small></div>`).join('') + '</div>';
  html += '<p class="mut">Measured on test X-rays the computer never saw while learning. On other X-rays, results can be lower.</p>';
  if (m.split !== 'by patient') html += '<p>These results come from an older training run. Retrain before quoting them.</p>';
  if (m.roc) {
    const pts = m.roc.fpr.map((x, i) => `${30 + x * 260},${220 - m.roc.tpr[i] * 200}`).join(' ');
    html += `<details><summary>Show the ROC curve and more numbers</summary>
      <p class="mut">Precision ${(t.precision * 100).toFixed(1)}% · F1 score ${(t.f1 * 100).toFixed(1)}% · cut-off ${t.threshold}</p>
      <svg viewBox="0 0 300 250" role="img" aria-label="ROC curve">
      <path d="M30 20V220H290" fill="none" stroke="#b9a3a3"/><path d="M30 220L290 20" stroke="#b9a3a3" stroke-dasharray="4 4"/>
      <polyline points="${pts}" fill="none" stroke="#6674b4" stroke-width="2.5"/>
      <text x="160" y="242" text-anchor="middle">False alarm rate</text>
      <text transform="translate(16 120) rotate(-90)" text-anchor="middle">Pneumonia found</text></svg></details>`;
  }
  box.innerHTML = html;
}).catch(() => $('#perf').textContent = 'Test results could not be loaded.');

/* ---------- hospital finder ---------- */
let map, pin, circle, layer, markers = [], found = [], center = [30.0444, 31.2357];
const perKm = () => $('#unit').value === 'mi' ? 0.621371 : 1;
const radiusKm = () => $('#rad').value / perKm();
let shownFactor = 1;

function initMap() {
  if (map) { setTimeout(() => map.invalidateSize(), 60); return; }
  map = L.map('map').setView(center, 11);
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 19, attribution: '© OpenStreetMap contributors'}).addTo(map);
  layer = L.layerGroup().addTo(map);
  pin = L.circleMarker(center, {radius: 8, color: '#fff', weight: 3, fillColor: '#2f3966', fillOpacity: 1}).addTo(map);
  circle = L.circle(center, {radius: 10000, color: '#6674b4', fillOpacity: .1}).addTo(map);
  map.on('click', e => setPoint(e.latlng.lat, e.latlng.lng, false));
  setTimeout(() => map.invalidateSize(), 60);
}
function drawRadius() {
  $('#radv').textContent = `${$('#rad').value} ${$('#unit').value}`;
  if (circle) circle.setRadius(radiusKm() * 1000);
}
function setPoint(lat, lon, pan = true) {
  center = [lat, lon]; mapsLink(); pin.setLatLng(center); circle.setLatLng(center);
  if (pan) map.setView(center, 12);
}
$('#rad').oninput = drawRadius;
$('#unit').onchange = () => {
  const km = $('#rad').value / shownFactor;
  shownFactor = perKm();
  $('#rad').max = shownFactor === 1 ? 50 : 31; $('#rad').value = Math.max(1, Math.round(km * shownFactor));
  drawRadius(); if (found.length) drawList();
};
drawRadius();

async function getJSON(url, options) {
  const r = await fetch(url, options), d = await r.json();
  if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : 'The search failed.');
  return d;
}
const listMessage = t => $('#list').innerHTML = `<p class="mut">${esc(t)}</p>`;
const mapsLink = () => $('#gmaps').href = `https://www.google.com/maps/search/hospitals/@${center[0]},${center[1]},13z`;
mapsLink();
async function geocode() {
  const q = $('#q').value.trim(); if (!q) return;
  try {
    let d;
    try { d = await getJSON('/api/geocode?q=' + encodeURIComponent(q)); }
    catch (serverError) {
      const f = (await outside('https://photon.komoot.io/api/?limit=1&q=' + encodeURIComponent(q))).features[0];
      if (!f) throw serverError;
      d = {lat: f.geometry.coordinates[1], lon: f.geometry.coordinates[0]};
    }
    setPoint(d.lat, d.lon); await find();
  } catch (e) { listMessage(e.message); }
}
$('#sq').onclick = geocode;
$('#q').onkeydown = e => { if (e.key === 'Enter') geocode(); };
$('#gps').onclick = () => navigator.geolocation
  ? navigator.geolocation.getCurrentPosition(p => { setPoint(p.coords.latitude, p.coords.longitude); find(); },
      () => listMessage('Location access was denied. Type a place name instead.'))
  : listMessage('This browser cannot share a location. Type a place name instead.');

/* Place-name backup: if the app's server cannot find a place, the browser asks Photon itself. */
async function outside(url, options = {}) {
  const r = await fetch(url, {...options, signal: AbortSignal.timeout(8000)});
  if (!r.ok) throw new Error('A map service is not available.');
  return r.json();
}
/* Hospitals come from the app's server (hospitals.py), which tries several map servers in turn.
   If it fails, Google's own map of nearby hospitals is shown. */
function search(lat, lon, km) {
  return getJSON(`/api/hospitals?lat=${lat}&lon=${lon}&radius_km=${km}`);
}
function showGoogle() {
  $('#gframe').src = `https://maps.google.com/maps?q=${encodeURIComponent(`hospitals near ${center[0]},${center[1]}`)}&z=13&output=embed`;
  $('#google').hidden = false;
}
function hideGoogle() { $('#google').hidden = true; setTimeout(() => map.invalidateSize(), 60); }
$('#gclose').onclick = hideGoogle;

async function find() {
  const b = $('#find'); b.disabled = true; b.textContent = 'Searching…';
  hideGoogle(); found = []; drawList(); listMessage('Searching…');
  try {
    const d = await search(center[0], center[1], radiusKm());
    found = d.hospitals; drawList(); map.fitBounds(circle.getBounds());
    if (d.note) $('#list').insertAdjacentHTML('afterbegin', `<p class="mut">${esc(d.note)}</p>`);
  } catch (e) {
    showGoogle();
    listMessage('The free hospital list is not available right now, so Google Maps is shown with hospitals near you. In an emergency, call your local emergency number.');
  } finally { b.disabled = false; b.textContent = 'Find hospitals'; }
}
$('#find').onclick = find;

function drawList() {
  const unit = $('#unit').value, dist = h => `${(h.distance_km * perKm()).toFixed(2)} ${unit}`;
  layer.clearLayers(); $('#csv').disabled = !found.length;
  $('#count').textContent = found.length ? `${found.length} found` : 'Hospitals';
  markers = found.map((h, i) => L.circleMarker([h.lat, h.lon], {radius: i < 3 ? 10 : 6, color: '#fff', weight: 2, fillColor: '#c27890', fillOpacity: 1})
    .bindPopup(`<b>${esc(h.name)}</b><br>${dist(h)} away`).addTo(layer));
  $('#list').innerHTML = found.length ? found.map((h, i) =>
    `<div class="hc" data-i="${i}" tabindex="0"><b>${esc(h.name)}</b>${dist(h)} away<br>${h.address ? esc(h.address) + '<br>' : ''}${h.phone ? 'Tel: ' + esc(h.phone) + '<br>' : ''}
     ${i < 3 ? '<span class="tag">Nearest ' + (i + 1) + '</span>' : ''}${h.emergency ? '<span class="tag">Emergency</span>' : ''}<a href="${esc(h.directions)}" target="_blank" rel="noopener">Get directions</a></div>`).join('')
    : '<p class="mut">No hospitals in this radius. Try a larger one.</p>';
}
$('#list').onclick = e => {
  const c = e.target.closest('.hc'); if (!c || e.target.tagName === 'A') return;
  const i = +c.dataset.i; map.setView([found[i].lat, found[i].lon], 15); markers[i].openPopup();
};
$('#csv').onclick = () => {
  const q = v => { let s = String(v ?? ''); if (/^[=+\-@]/.test(s) && isNaN(s)) s = "'" + s; return '"' + s.replace(/"/g, '""') + '"'; };
  save('hospitals.csv', ['name,distance_km,address,phone,emergency,lat,lon',
    ...found.map(h => [h.name, h.distance_km.toFixed(2), h.address, h.phone, h.emergency, h.lat, h.lon].map(q).join(','))].join('\n'), 'text/csv');
};


/* ---- start page ---- */
function enter() { $('#home').hidden = true; try { sessionStorage.setItem('entered', '1'); } catch (e) {} }
$('#start').onclick = enter;
const goHome = () => { $('#home').hidden = false; window.scrollTo(0, 0); };
document.querySelector('header .brand').onclick = goHome;
$('#homeBtn').onclick = goHome;
try { if (sessionStorage.getItem('entered')) $('#home').hidden = true; } catch (e) {}

/* ---- app guide ---- */
$$('[data-guide]').forEach(b => b.onclick = () => { $('#guide').hidden = false; $('#guideClose').focus(); });
$('#guideClose').onclick = () => { $('#guide').hidden = true; };
$('#guide').addEventListener('click', e => { if (e.target.id === 'guide') $('#guide').hidden = true; });

document.addEventListener('keydown', e => { if (e.key === 'Escape') { $('#guide').hidden = true; $('#nolungs').hidden = true; } });

/* ---- chat with a real doctor (the user stays anonymous) ---- */
let chatCode = '', lastSeen = 0, chatTimer = null, chatBusy = false;
try { chatCode = localStorage.getItem('chatCode') || ''; } catch (e) {}
const chatSays = t => $('#chatmsg').textContent = t || '';
const when = t => new Date(t * 1000).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'});

async function chatApi(url, body) {
  const r = await fetch(url, {method: body ? 'POST' : 'GET', headers: {'X-Chat-Code': chatCode, ...(body ? {'Content-Type': 'application/json'} : {})},
                              body: body ? JSON.stringify(body) : undefined});
  const d = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(typeof d.detail === 'string' ? d.detail : 'The chat is not available right now. Try again.'); e.status = r.status; throw e; }
  return d;
}
function rememberCode(code) {
  chatCode = code; lastSeen = 0; $('#thread').innerHTML = '';
  try { code ? localStorage.setItem('chatCode', code) : localStorage.removeItem('chatCode'); } catch (e) {}
}
function drawChatPanels() {
  const live = !!chatCode;
  $('#chatstart').hidden = live; $('#chatlive').hidden = !live;
  $('#codebox').hidden = !live; $('#opencode').hidden = live; $('#mycode').value = chatCode;
  const can = !!(data || unreadable);
  $('#sharefirst').disabled = !can; $('#sharenow').disabled = !can;
  if (!can) $('#sharefirst').checked = false;
  $('#sharelabel').textContent = data ? `Share my latest X-ray result (${data.d.label}) with the doctor`
    : unreadable ? 'Share the X-ray the app could not read with the doctor'
    : 'Share my latest X-ray result with the doctor (check an X-ray first)';
}
// a shared result shows its first line; the full report opens on click
const body = m => {
  if (m.kind !== 'result') return `<p>${esc(m.text)}</p>`;
  const [head, ...rest] = m.text.split('\n');
  return `<p><b>${esc(head)}</b></p><details><summary>Show the full report</summary><p>${esc(rest.join('\n').trim())}</p></details>`;
};
function bubble(m) {
  const who = m.sender === 'doctor' ? (m.doctor || 'Doctor') : 'You';
  const img = m.image ? `<img src="${esc(m.image)}" alt="Shared chest X-ray">` : '';
  return `<div class="msg ${m.sender === 'doctor' ? 'them' : 'me'} ${m.kind}"><small>${esc(who)} · ${esc(when(m.created))}</small>
    ${body(m)}${img}</div>`;
}
async function loadChat() {
  if (!chatCode || chatBusy) return;
  chatBusy = true;
  try {
    const d = await chatApi('/api/chat/messages?after=' + lastSeen);
    if (d.messages.length) {
      const box = $('#thread'), atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
      box.insertAdjacentHTML('beforeend', d.messages.map(bubble).join(''));
      if (atEnd || !lastSeen) { box.scrollTop = box.scrollHeight;
        box.querySelectorAll('img').forEach(i => i.complete || i.addEventListener('load', () => box.scrollTop = box.scrollHeight, {once: true})); }
      if (lastSeen && d.messages.some(m => m.sender === 'doctor') && !$('#askdoc').classList.contains('on')) $('#askTab').classList.add('new');
      lastSeen = d.messages[d.messages.length - 1].id;
    }
    if (!$('#thread').children.length) $('#thread').innerHTML = '<p class="mut" id="nomsg">No messages yet.</p>';
    else $('#nomsg')?.remove();
    const last = $('#thread .msg:last-child');
    $('#chatstatus').textContent = d.status === 'closed' ? 'Closed by the doctor (write again to reopen)'
      : last && last.classList.contains('them') ? 'Doctor replied' : 'Waiting for a doctor';
  } catch (e) {
    if (e.status === 404) { rememberCode(''); drawChatPanels(); chatSays(e.message); }
  } finally { chatBusy = false; }
}
function chatOpened() {
  $('#askTab').classList.remove('new'); drawChatPanels(); loadChat();
}
async function shareResult() {
  if (!data && unreadable) {
    await chatApi('/api/chat/share', {label: 'Not readable', confidence: 0, report: '', image: unreadable});
    return;
  }
  const d = data.d;
  await chatApi('/api/chat/share', {label: d.label, confidence: d.confidence, report: d.report, image: d.original});
}
$('#startchat').onclick = async () => {
  const text = $('#firstmsg').value.trim();
  if (!text) { chatSays('Write your question first.'); return; }
  const b = $('#startchat'); b.disabled = true; chatSays('');
  try {
    rememberCode((await chatApi('/api/chat/start', {})).code);
    if ($('#sharefirst').checked && (data || unreadable)) await shareResult();
    await chatApi('/api/chat/send', {text});
    $('#firstmsg').value = ''; drawChatPanels(); await loadChat();
  } catch (e) { chatSays(e.message); } finally { b.disabled = false; }
};
async function sendChat() {
  const text = $('#chattext').value.trim(); if (!text) return;
  const b = $('#send'); b.disabled = true; chatSays('');
  try { await chatApi('/api/chat/send', {text}); $('#chattext').value = ''; await loadChat(); }
  catch (e) { chatSays(e.message); } finally { b.disabled = false; }
}
$('#send').onclick = sendChat;
$('#chattext').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); } };
$('#sharenow').onclick = async () => {
  if (!data && !unreadable) return;
  const b = $('#sharenow'); b.disabled = true; chatSays('');
  try { await shareResult(); await loadChat(); } catch (e) { chatSays(e.message); } finally { b.disabled = !(data || unreadable); }
};
$('#copycode').onclick = () => { $('#mycode').select(); navigator.clipboard?.writeText(chatCode).then(() => chatSays('Chat code copied.'), () => {}); };
$('#forget').onclick = () => {
  if (!$('#forget').dataset.sure) { $('#forget').dataset.sure = '1'; $('#forget').textContent = 'Press again to forget (copy the code first if you want to return)'; return; }
  delete $('#forget').dataset.sure; $('#forget').textContent = 'Forget this chat on this device';
  rememberCode(''); drawChatPanels(); chatSays('');
};
$('#usecode').onclick = async () => {
  const code = $('#codein').value.trim(); if (!code) return;
  const old = chatCode; rememberCode(code);
  try { await chatApi('/api/chat/messages'); $('#codein').value = ''; chatSays(''); drawChatPanels(); loadChat(); }
  catch (e) { rememberCode(old); chatSays(e.message); }
};
$('#codein').onkeydown = e => { if (e.key === 'Enter') $('#usecode').click(); };
// new replies: every 4 seconds while the chat is open, every 20 seconds otherwise
(function poll() {
  const open = $('#askdoc').classList.contains('on');
  if (!document.hidden) loadChat();
  chatTimer = setTimeout(poll, open ? 4000 : 20000);
})();
drawChatPanels();
