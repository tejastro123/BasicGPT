const chat = document.getElementById('chat');
const promptBox = document.getElementById('prompt');
const sendBtn = document.getElementById('send');
const statusText = document.getElementById('status-text');
const modelName = document.getElementById('model-name');
const runtime = document.getElementById('runtime');

function setStatus(text) { statusText.textContent = text; }

function addMessage(role, text, pending=false) {
  const empty = chat.querySelector('.empty');
  if (empty) empty.remove();
  const wrapper = document.createElement('div');
  wrapper.className = `message ${role}`;
  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = role === 'user' ? 'You' : 'GPT';
  const right = document.createElement('div');
  const content = document.createElement('div');
  content.className = 'content';
  content.textContent = text;
  const meta = document.createElement('div');
  meta.className = 'meta';
  meta.textContent = pending ? 'Generating…' : (role === 'user' ? 'Prompt' : 'Model output');
  right.appendChild(content);
  right.appendChild(meta);
  wrapper.appendChild(avatar);
  wrapper.appendChild(right);
  chat.appendChild(wrapper);
  chat.scrollTop = chat.scrollHeight;
  return { wrapper, content, meta };
}

function renderEmpty() {
  chat.innerHTML = `
    <div class="empty">
      <h2>Local GPT, ready to think.</h2>
      <p>Your browser is talking directly to the FastAPI inference server running your GPT-style Transformer.</p>
    </div>`;
}

async function loadHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    modelName.textContent = data.model;
    runtime.textContent = `${data.device} · ${data.parameters.toLocaleString()} params · context ${data.context_length}`;
  } catch (e) {
    modelName.textContent = 'Offline';
    runtime.textContent = 'Server unavailable';
  }
}

async function send() {
  const prompt = promptBox.value.trim();
  if (!prompt || sendBtn.disabled) return;

  addMessage('user', prompt);
  promptBox.value = '';
  sendBtn.disabled = true;
  setStatus('Generating…');
  const pending = addMessage('assistant', '…', true);

  const payload = {
    prompt,
    max_new_tokens: Number(document.getElementById('max-tokens').value),
    temperature: Number(document.getElementById('temperature').value),
    top_p: Number(document.getElementById('top-p').value),
    top_k: Number(document.getElementById('top-k').value),
  };

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Generation failed');
    pending.content.textContent = data.text || '(empty response)';
    pending.meta.textContent = 'Model output';
  } catch (err) {
    pending.content.textContent = `Error: ${err.message}`;
    pending.meta.textContent = 'Request failed';
  } finally {
    sendBtn.disabled = false;
    setStatus('Ready');
    promptBox.focus();
  }
}

sendBtn.addEventListener('click', send);
promptBox.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    send();
  }
});
document.getElementById('new-chat').addEventListener('click', () => {
  renderEmpty();
  promptBox.value = '';
  promptBox.focus();
});

renderEmpty();
loadHealth();
