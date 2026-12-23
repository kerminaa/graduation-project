const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const when = t => new Date(t * 1000).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'});
const say = t => $('#chatmsg').textContent = t || '';

let current = null, lastSeen = 0, busy = false, me = null;
const show = id => ['setup', 'login', 'desk', 'accounts'].forEach(s => $('#' + s).hidden = s !== id);

async function api(url, body) {
  const r = await fetch(url, {method: body ? 'POST' : 'GET', credentials: 'same-origin',
    headers: body ? {'Content-Type': 'application/json'} : {}, body: body ? JSON.stringify(body) : undefined});
  const d = await r.json().catch(() => ({}));
  if (r.status === 401 && !url.endsWith('/login')) { signedOut(); throw new Error('Please sign in again.'); }
  if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : 'Something went wrong. Try again.');
  return d;
}

function signedOut() {
  current = null; me = null; show('login');
  $('#logout').hidden = true; $('#accountsBtn').hidden = true; $('#who').textContent = '';
}
async function signedIn() {
  me = await api('/api/doctor/me');
  show('desk'); $('#logout').hidden = false; $('#accountsBtn').hidden = !me.admin;
  $('#who').textContent = 'Signed in as ' + me.name; loadList();
}

$('#loginForm').onsubmit = async e => {
  e.preventDefault(); $('#loginMsg').textContent = '';
  try {
    await api('/api/doctor/login', {username: $('#user').value, password: $('#pass').value});
    $('#pass').value = ''; await signedIn();
  } catch (err) { $('#loginMsg').textContent = err.message; }
};
$('#logout').onclick = async () => { await api('/api/doctor/logout', {}).catch(() => {}); signedOut(); };

async function loadList() {
  if ($('#desk').hidden) return;
  try {
    const {chats} = await api('/api/doctor/chats');
    const waiting = chats.filter(c => c.waiting).length;
    $('#waiting').textContent = waiting ? `${waiting} waiting` : '';
    document.title = (waiting ? `(${waiting}) ` : '') + 'LungCare AI · Doctors';
    $('#chats').innerHTML = chats.length ? chats.map(c => `<button data-id="${c.id}" class="${c.id === current ? 'on' : ''}">
      <span class="tag ${c.waiting ? 'wait' : c.status === 'closed' ? 'done' : ''}">${c.waiting ? 'Waiting' : c.status === 'closed' ? 'Closed' : 'Answered'}</span>
      <b>Visitor #${c.id}</b><small>${esc(when(c.updated))} · ${esc(c.last_text)}</small></button>`).join('')
      : '<p class="mut">No chats yet.</p>';
  } catch (e) {}
}
$('#chats').onclick = e => { const b = e.target.closest('button'); if (b) openChat(+b.dataset.id); };

// a shared result shows its first line; the full report opens on click
const body = m => {
  if (m.kind !== 'result') return `<p>${esc(m.text)}</p>`;
  const [head, ...rest] = m.text.split('\n');
  return `<p><b>${esc(head)}</b></p><details><summary>Show the full report</summary><p>${esc(rest.join('\n').trim())}</p></details>`;
};
function bubble(m) {
  const who = m.sender === 'doctor' ? (m.doctor || 'Doctor') : 'Visitor';
  const img = m.image ? `<a href="${esc(m.image)}" target="_blank" rel="noopener"><img src="${esc(m.image)}" alt="Shared chest X-ray"></a>` : '';
  return `<div class="msg ${m.sender === 'doctor' ? 'me doc' : 'them'} ${m.kind}"><small>${esc(who)} · ${esc(when(m.created))}</small>
    ${body(m)}${img}</div>`;
}
function openChat(id) {
  current = id; lastSeen = 0; say('');
  $('#pick').hidden = true; $('#chatlive').hidden = false;
  $('#chatTitle').textContent = `Visitor #${id}`; $('#thread').innerHTML = '';
  document.querySelectorAll('#chats button').forEach(b => b.classList.toggle('on', +b.dataset.id === id));
  loadChat(); $('#reply').focus();
}
async function loadChat() {
  if (!current || busy) return;
  busy = true; const id = current;
  try {
    const d = await api(`/api/doctor/chats/${id}/messages?after=${lastSeen}`);
    if (id !== current) return;
    if (d.messages.length) {
      const box = $('#thread'), atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
      box.insertAdjacentHTML('beforeend', d.messages.map(bubble).join(''));
      if (atEnd || !lastSeen) { box.scrollTop = box.scrollHeight;
        box.querySelectorAll('img').forEach(i => i.complete || i.addEventListener('load', () => box.scrollTop = box.scrollHeight, {once: true})); }
      lastSeen = d.messages[d.messages.length - 1].id;
    }
    $('#close').hidden = d.status === 'closed';
  } catch (e) { say(e.message); } finally { busy = false; }
}
async function send() {
  const text = $('#reply').value.trim(); if (!text || !current) return;
  const b = $('#send'); b.disabled = true; say('');
  try { await api(`/api/doctor/chats/${current}/reply`, {text}); $('#reply').value = ''; await loadChat(); loadList(); }
  catch (e) { say(e.message); } finally { b.disabled = false; }
}
$('#send').onclick = send;
$('#reply').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } };
$('#close').onclick = async () => {
  if (!current) return;
  try { await api(`/api/doctor/chats/${current}/close`, {}); $('#close').hidden = true; loadList(); } catch (e) { say(e.message); }
};

setInterval(() => { if (!document.hidden) { loadList(); loadChat(); } }, 4000);
/* ---- first account, and doctor accounts (admins only) ---- */
$('#setupForm').onsubmit = async e => {
  e.preventDefault(); $('#setupMsg').textContent = '';
  try {
    await api('/api/doctor/setup', {name: $('#sName').value, username: $('#sUser').value, password: $('#sPass').value});
    $('#sPass').value = ''; await signedIn();
  } catch (err) { $('#setupMsg').textContent = err.message; }
};
async function loadAccounts() {
  const {doctors} = await api('/api/doctor/accounts');
  $('#doctorList').innerHTML = doctors.map(d => `<div class="acct">
    <div><b>${esc(d.name)}</b><small>${esc(d.username)}${d.admin ? ' · admin' : ''}${d.active ? '' : ' · disabled'}</small></div>
    ${d.username === me.username ? '<span class="mut">You</span>'
      : `<button class="ghost" data-user="${esc(d.username)}" data-active="${d.active ? 0 : 1}">${d.active ? 'Disable' : 'Enable'}</button>`}</div>`).join('');
}
$('#doctorList').onclick = async e => {
  const b = e.target.closest('button'); if (!b) return;
  try { await api(`/api/doctor/accounts/${encodeURIComponent(b.dataset.user)}/active`, {active: b.dataset.active === '1'}); loadAccounts(); }
  catch (err) { $('#addMsg').textContent = err.message; }
};
$('#addForm').onsubmit = async e => {
  e.preventDefault(); $('#addMsg').textContent = '';
  try {
    await api('/api/doctor/accounts', {name: $('#aName').value, username: $('#aUser').value,
                                       password: $('#aPass').value, admin: $('#aAdmin').checked});
    $('#addMsg').textContent = `${$('#aName').value} can now sign in on this page with the username ${$('#aUser').value}.`;
    $('#addForm').reset(); loadAccounts();
  } catch (err) { $('#addMsg').textContent = err.message; }
};
$('#accountsBtn').onclick = () => { show('accounts'); loadAccounts().catch(err => $('#addMsg').textContent = err.message); };
$('#backBtn').onclick = () => { show('desk'); loadList(); };

api('/api/doctor/me').then(() => signedIn()).catch(async () => {
  const {needed} = await api('/api/doctor/setup').catch(() => ({needed: false}));
  if (needed) show('setup');
});
