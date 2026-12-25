'use strict';

const $ = id => document.getElementById(id);
const {core, event, window: appWindow} = window.__TAURI__;
const win = appWindow.getCurrentWindow();
const defaults = {temperature:.7, penalty:1, maxTokens:2048, historySize:6, speed:false};
const groups = {
  math:['Calculator','Evaluate arithmetic expressions.'],
  clock:['Date and time','Look up local time or another time zone.'],
  files:['Read and search','Find passages in files attached to this chat.'],
  plan:['Task planning','Create checklists and mark progress.'],
  notes:['Create notes','Prepare Markdown files for you to save.']
};
const names = {calculate_math:'Calculate', get_current_time:'Get time', search_files:'Search attachments',
  read_file:'Read attachment', update_plan:'Task plan', create_note:'Create note'};
const prefs = {...defaults, enabled:Object.keys(groups), ...JSON.parse(localStorage.getItem('settings') || '{}')};
const chats = JSON.parse(localStorage.getItem('chats') || '[]');
const drafts = new Map(), attachments = new Map();
let chat, models = [], busy = false, current, toastTimer, viewingArchive = false;

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function button(text, action, image) {
  const node = el('button', text);
  if (image) node.prepend(icon(image));
  node.onclick = action;
  return node;
}
function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').hidden = true, 4600);
}
function save(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; }
  catch { toast('Local storage is full. Export your chat before closing.'); return false; }
}
const settings = () => save('settings', prefs);
const persist = () => save('chats', chats);

$('minimize').onclick = () => win.minimize();
$('maximize').onclick = () => win.toggleMaximize();
$('close').onclick = () => win.close();
$('expand').onclick = $('collapse').onclick = () => document.body.classList.toggle('compact');
function theme() {
  document.documentElement.classList.toggle('dark', !!prefs.dark);
  $('theme').replaceChildren(icon(prefs.dark ? 'sun' : 'moon'));
}
$('theme').onclick = () => { prefs.dark = !prefs.dark; theme(); settings(); };
theme();
function openPanel(id) {
  document.querySelector('dialog[open]')?.close();
  $(id).showModal();
}
for (const dialog of document.querySelectorAll('dialog')) {
  const close = button('', () => dialog.close(), 'x');
  close.title = 'Close dialog';
  close.className = 'dismiss icon';
  dialog.append(close);
  dialog.addEventListener('click', e => {
    if (e.target.closest('[data-dismiss]')) dialog.close();
    if (e.target !== dialog) return;
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
  });
}
document.querySelectorAll('button[title]').forEach(b => b.setAttribute('aria-label',b.title));

function controls() {
  $('controls').replaceChildren();
  for (const [key, label, min, max, step] of [
    ['temperature','Temperature',0,1.5,.05], ['penalty','Repetition penalty',1,1.5,.05],
    ['maxTokens','Max reply tokens',128,65536,128], ['historySize','Previous turns',0,20,1]
  ]) {
    const row = el('label', label), input = el('input'), out = el('output', prefs[key]);
    Object.assign(input,{type:'range', min, max, step, value:prefs[key]});
    input.oninput = () => { out.textContent = input.value; prefs[key] = Number(input.value); settings(); };
    row.append(input, out);
    $('controls').append(row);
  }
  $('speed').checked = prefs.speed;
}
$('reset').onclick = () => { Object.assign(prefs, defaults); controls(); settings(); };
$('speed').onchange = () => { prefs.speed = $('speed').checked; settings(); };
$('settings').onclick = $('tune').onclick = () => { controls(); openPanel('preferences'); };
$('preferences').onclose = () => { if (!busy) renderThread(); };

function mode(id, on) {
  if (id === 'agent' && on && !prefs.enabled.length) { $('tools').click(); return; }
  chat[id] = on;
  $(id).setAttribute('aria-pressed', on);
  $('prompt').placeholder = chat.agent ? 'Give Instinct a task…' : 'Message Instinct…';
  if (chat.turns.length) persist();
}
for (const key of ['think','agent']) $(key).onclick = () => mode(key, !chat[key]);
$('tools').onclick = () => {
  $('permissions').replaceChildren();
  for (const [key,[title,description]] of Object.entries(groups)) {
    const line = el('label'), titleNode = el('span',title), box = el('input');
    titleNode.append(el('small',description));
    Object.assign(box,{type:'checkbox', value:key, checked:prefs.enabled.includes(key)});
    line.append(titleNode,box);
    $('permissions').append(line);
  }
  $('useAgent').textContent = chat.agent ? 'Save tools' : 'Enable Agent';
  openPanel('toolbox');
};
$('useAgent').onclick = () => {
  prefs.enabled = Array.from($('permissions').querySelectorAll(':checked'), c => c.value);
  mode('agent', !!prefs.enabled.length);
  settings();
  $('toolbox').close();
};

function modelLabel(path) {
  if (!path) return 'Select model';
  const name = path.split('/').pop().replace(/\.(pth|npz)$/i, '');
  const version = name.match(/v[123](?!\d)/i)?.[0];
  if (!version) return name;
  const tag = /sft/i.test(name) ? ' · SFT' : /pretrain/i.test(name) ? ' · Base' : '';
  return 'Instinct ' + version.toUpperCase() + tag;
}
function showModel() {
  $('modelName').textContent = modelLabel(prefs.model);
  $('model').title = prefs.model || 'Choose a model';
  const list = $('weights');
  list.replaceChildren();
  for (const path of models.filter(p => p.toLowerCase().includes($('modelFilter').value.toLowerCase()))) {
    const selected = prefs.model === path;
    const row = button('', () => {
      prefs.model = path; settings(); showModel(); $('models').close(); $('prompt').focus();
    }, selected ? 'check' : 'device');
    const details = el('span', modelLabel(path));
    details.append(el('small',path));
    row.append(details);
    row.classList.toggle('active',selected);
    row.disabled = busy;
    list.append(row);
  }
  if (!list.childElementCount) list.append(el('p',models.length ? 'No matching checkpoints.' :
    'Place local .pth weights with their JSON config or native .npz files in out/ or checkpoints/, then refresh.'));
}
$('modelFilter').oninput = showModel;
$('runtime').onclick = $('model').onclick = () => {
  $('modelFilter').value = '';
  showModel(); openPanel('models');
};
$('refresh').onclick = () => send({op:'models'});
$('unload').onclick = () => send({op:'unload'});

function chatAction(item, label, image, handler) {
  const control = button('', () => handler(item), image);
  control.className = 'icon';
  control.title = label;
  control.setAttribute('aria-label', label + ' ' + item.title);
  return control;
}
function showList(archived = viewingArchive) {
  const list = $('chatList');
  if (archived !== viewingArchive) list.scrollTop = 0;
  viewingArchive = archived;
  $('recent').setAttribute('aria-pressed', !archived);
  $('archived').setAttribute('aria-pressed', archived);
  list.replaceChildren();
  let count = 0;
  for (const item of chats) {
    if (item.archived) count++;
    if (!!item.archived !== archived) continue;
    const row = el('div', null, 'chat-item');
    const title = button('', () => selectChat(item), 'chat');
    title.className = 'chat-title';
    title.append(el('span',item.title,'clip'));
    title.title = item.title;
    title.disabled = busy;
    row.classList.toggle('active',item === chat);
    row.append(title);
    if (!busy) {
      const remove = chatAction(item, 'Delete', 'trash', confirmDelete);
      remove.classList.add('danger');
      row.append(archived ? chatAction(item, 'Restore', 'restore', toggleArchive) :
        chatAction(item, 'Archive', 'archive', toggleArchive), remove);
    }
    list.append(row);
  }
  $('archiveCount').textContent = count || '';
  if (!list.childElementCount) list.append(el('p', archived ? 'No archived chats.' : 'Your chats will appear here.'));
  $('more').hidden = !chat.turns.length;
}
$('recent').onclick = () => showList(false);
$('archived').onclick = () => showList(true);
function selectChat(next) {
  if (busy) return;
  if (chat?.turns.length) drafts.set(chat.id, $('prompt').value);
  else if (chat) attachments.delete(chat.id);
  chat = next || {id:crypto.randomUUID(), turns:[], agent:false, think:false};
  $('prompt').value = drafts.get(chat.id) || '';
  mode('agent',chat.agent && !!prefs.enabled.length);
  mode('think',chat.think);
  showList(!!chat.archived); showFiles(); renderThread(); resize(); $('prompt').focus();
}
$('new').onclick = () => selectChat();
$('search').onclick = () => { $('query').value = ''; search(); openPanel('library'); };
$('query').oninput = search;
function search() {
  const query = $('query').value.trim().toLowerCase();
  $('results').replaceChildren();
  for (const item of chats) {
    const text = item.turns.flatMap(t => [t.user, t.answer]).find(s => s?.toLowerCase().includes(query));
    if (!text && !item.title.toLowerCase().includes(query)) continue;
    const row = button('', () => { $('library').close(); selectChat(item); },item.archived ? 'archive' : 'chat');
    const block = el('span', item.title);
    const preview = [item.archived && 'Archived', text?.slice(0,105)].filter(Boolean).join(' · ');
    if (preview) block.append(el('small',preview));
    row.append(block); $('results').append(row);
  }
  if (!$('results').childElementCount) $('results').append(el('p','No matching chats.'));
}
$('more').onclick = () => {
  $('rename').value = chat.title;
  const label = chat.archived ? 'Restore' : 'Archive';
  $('archive').replaceChildren(icon(label.toLowerCase()), label);
  openPanel('options');
};
$('save').onclick = () => {
  chat.title = $('rename').value.trim() || chat.title;
  showList(); persist(); $('options').close();
};
$('rename').onkeydown = e => { if (e.key === 'Enter' && !e.isComposing) $('save').click(); };
$('archive').onclick = () => { $('options').close(); toggleArchive(chat); };
function toggleArchive(item) {
  const previous = item.archived;
  item.archived = !previous;
  if (!persist()) { item.archived = previous; return; }
  if (item === chat && item.archived) selectChat();
  else showList(item === chat ? false : viewingArchive);
  toast(item.archived ? 'Chat archived' : 'Chat restored to Recent');
}
$('delete').onclick = () => confirmDelete(chat);
function confirmDelete(item) {
  $('deleteTitle').textContent = item.title;
  $('remove').onclick = () => {
    $('confirm').close();
    const index = chats.indexOf(item);
    if (index === -1) return;
    chats.splice(index,1);
    if (!persist()) { chats.splice(index,0,item); return; }
    attachments.delete(item.id); drafts.delete(item.id);
    if (item === chat) { chat = null; selectChat(); }
    else showList();
  };
  openPanel('confirm');
}
$('confirm').onclose = () => {
  if (!$('confirm').open) $('remove').onclick = null;
};
function download(filename,text) {
  const a = el('a');
  a.href = URL.createObjectURL(new Blob([text],{type:'text/markdown;charset=utf-8'}));
  a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),30000);
}
$('export').onclick = () => {
  download('Instinct chat.md','# ' + chat.title + '\n\n' + chat.turns.map(
    t => '## You\n\n' + t.user + '\n\n## Instinct\n\n' + answerText(t)).join('\n\n'));
  $('options').close();
};

const files = () => attachments.get(chat.id) || [];
function showFiles() {
  $('attachments').replaceChildren();
  for (const file of files()) {
    const row = button('', () => {
      attachments.set(chat.id, files().filter(f => f !== file)); showFiles(); resize();
    },'file');
    row.title = 'Remove ' + file.name; row.disabled = busy;
    row.append(el('span',file.name,'clip'), icon('x'));
    $('attachments').append(row);
  }
}
async function attach(list) {
  const owner = chat;
  try {
    const next = files().slice();
    for (const file of list) {
      if (file.size > 262144 || next.length >= 6) throw Error('Attach up to six files of 256 KiB each.');
      if (next.some(item => item.name === file.name)) throw Error('That filename is already attached.');
      const text = new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer());
      if (text.includes('\0')) throw Error('Attach UTF-8 text or code files only.');
      next.push({name:file.name, text});
    }
    if (owner === chat && !busy) {
      attachments.set(chat.id, next); showFiles(); resize(); $('prompt').focus();
    }
  } catch (error) { toast(error.message); }
}
$('attach').onclick = () => $('file').click();
$('file').onchange = () => { attach([...$('file').files]); $('file').value = ''; };
document.ondragover = e => { e.preventDefault(); $('composer').classList.add('drag'); };
document.ondragleave = () => $('composer').classList.remove('drag');
document.ondrop = e => {
  e.preventDefault(); $('composer').classList.remove('drag');
  if (!busy) attach(e.dataTransfer.files);
};

// Model and file text are untrusted. Build DOM nodes for formatting and never
// interpret HTML, external images, links or scripts from a response.
function inline(node, text) {
  for (const piece of text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/)) {
    if (piece.startsWith('`') && piece.endsWith('`') && piece.length > 1) node.append(el('code',piece.slice(1,-1)));
    else if (/^\*\*.+\*\*$/.test(piece)) node.append(el('strong',piece.slice(2,-2)));
    else node.append(piece);
  }
}
function codeBlock(language) {
  const box = el('div', null, 'code-block'), bar = el('div', null, 'code-bar');
  const pre = el('pre');
  const copy = button('Copy', async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(pre);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      toast('Code selected. Press Ctrl C to copy.');
      return;
    }
    copy.replaceChildren(icon('check'),'Copied');
    copy.disabled = true;
    setTimeout(() => {
      copy.replaceChildren(icon('copy'),'Copy');
      copy.disabled = !pre.hasChildNodes();
    }, 1600);
  }, 'copy');
  copy.setAttribute('aria-label', 'Copy code');
  copy.disabled = true;
  bar.append(el('span', language || 'Code', 'clip'), copy);
  box.append(bar,pre);
  return {box, pre, copy};
}

const reasoningOpen = new WeakMap();
function reasoningPanel(part, index, streaming) {
  const panel = el('details',null,'reasoning'), summary = el('summary');
  const body = el('div', null, 'reasoning-body');
  body.tabIndex = 0;
  summary.append(icon('think'),'Reasoning',el('small',streaming ? 'Thinking…' : 'Incomplete'),icon('down'));
  panel.append(summary,body);
  if (!reasoningOpen.has(part)) reasoningOpen.set(part, []);
  const choices = reasoningOpen.get(part);
  panel.open = choices[index] ?? streaming;
  summary.onclick = () => { choices[index] = !panel.open; };
  return panel;
}

// Commit complete lines once. Only the unfinished line can change its Markdown
// structure as more characters arrive. History and live replies use the same parser.
function markdown(node,part,streaming) {
  let block, fence, thought, preview, offset = 0, index = 0, plainEnd = 0;

  function content(line, partial) {
    const target = thought || node;
    if (!line.trim()) { if (!partial) block = null; return; }
    const heading = line.match(/^(#{1,6})\s+(.*)/);
    const bullet = line.match(/^\s*([-*+]|\d+\.)\s+(.*)/);
    if (heading) {
      const h = el('h'+Math.min(4,1+heading[1].length));
      inline(h,heading[2]); target.append(h);
      if (!partial) block = null;
      return h;
    }
    const tag = bullet ? (bullet[1].length === 1 ? 'ul' : 'ol') : 'p';
    const reuse = block?.localName === tag;
    const group = reuse ? block : el(tag);
    const child = bullet ? el('li') : partial && reuse ? el('span') : group;
    if (reuse && !bullet) child.append('\n');
    inline(child,bullet ? bullet[2] : line);
    if (child !== group) group.append(child);
    if (!reuse) target.append(group);
    if (!partial) block = group;
    return reuse ? child : group;
  }

  // Batch code lines into a single text node per update. Preserve CRLF for Copy.
  function appendCode(end) {
    if (end <= fence.start) return;
    if (!fence.pre.hasChildNodes()) fence.copy.disabled = false;
    fence.pre.append(part.text.slice(fence.start,end));
    fence.start = end;
  }

  function update(live) {
    const text = part.text;
    // Long unbroken paragraphs can arrive in hundreds of chunks. Keep their
    // text node until a line break or potential formatting delimiter arrives.
    if (live && plainEnd) {
      const extra = text.slice(plainEnd);
      if (!/[\r\n*`<]/.test(extra)) {
        preview.lastChild.appendData(extra);
        plainEnd = text.length;
        return;
      }
    }
    plainEnd = 0;
    preview?.remove();
    preview = null;
    if (fence && !fence.pre.hasChildNodes()) fence.copy.disabled = true;
    while (offset < text.length) {
      const newline = text.indexOf('\n',offset);
      const end = newline < 0 ? text.length : newline + 1;
      const partial = live && newline < 0;
      const raw = text.slice(offset,end);
      const line = raw.replace(/\r?\n$/, '');
      const ticks = line.match(/^\s*(`{3,}|~{3,})(.*)$/);
      if (fence) {
        if (ticks && ticks[1].startsWith(fence.ticks) && !ticks[2].trim()) {
          appendCode(offset);
          if (!partial) fence = null;
        } else if (partial) {
          appendCode(offset);
          preview = document.createTextNode(raw);
          if (!fence.pre.hasChildNodes()) fence.copy.disabled = false;
          fence.pre.append(preview);
        }
      } else if (ticks) {
        const code = codeBlock(ticks[2].trim().split(/\s+/)[0]);
        (thought || node).append(code.box);
        if (partial) preview = code.box;
        else {
          fence = {...code, ticks:ticks[1], start:end};
          block = null;
        }
      } else {
        const opening = !thought && line.match(/^\s*<think>/);
        if (opening) {
          const panel = reasoningPanel(part,index++,live);
          node.append(panel);
          thought = panel.lastElementChild;
          offset += opening[0].length;
          block = null;
          continue;
        }
        // A quoted closing tag inside inline code is ordinary text.
        const unquoted = thought && line.includes('</think>') ?
          line.replace(/`[^`]*`/g, s => ' '.repeat(s.length)) : '';
        const close = unquoted.indexOf('</think>');
        if (close >= 0 && (!partial || !unquoted.slice(0,close).includes('`'))) {
          if (line.slice(0,close).trim()) inline(thought,line.slice(0,close));
          const panel = thought.parentElement;
          if (!thought.hasChildNodes()) panel.remove();
          else {
            panel.querySelector('small').remove();
            panel.open = reasoningOpen.get(part)[index-1] ?? false;
          }
          offset += close+8;
          thought = block = null;
          continue;
        }
        const tail = content(line,partial);
        if (partial) {
          preview = tail;
          if (tail?.localName === 'p' && /^\p{L}/u.test(line) && !/[*`<]/.test(line)) plainEnd = end;
        }
      }
      if (partial) break;
      offset = end;
    }
    if (fence) appendCode(offset);
    if (!live && thought) {
      const panel = thought.parentElement;
      panel.querySelector('small').textContent = 'Incomplete';
      panel.open = reasoningOpen.get(part)[index-1] ?? false;
    }
  }
  update(streaming);
  return {part, update, get thought() { return thought; }};
}
function planData(action) {
  if (action?.name !== 'update_plan' || action.error) return;
  const data = action.result || action.arguments;
  const steps = typeof data?.steps === 'string'
    ? data.steps.split(/\r\n?|\n/).map(s => s.trim()).filter(Boolean) : data?.steps;
  if (!Array.isArray(steps) || !steps.length || steps.length > 12 ||
      !steps.every(s => typeof s === 'string' && s.trim()) ||
      !Number.isInteger(data.completed) || data.completed < 0 || data.completed > steps.length) return;
  return {steps:steps.map(s => s.replace(/^(?:\d+[.)、]|[-*•])\s+(?:\[[ xX]\]\s+)?/, '') || s),
    completed:data.completed};
}

// Older approved plans were saved as a fenced proposal, a tool and a JSON echo.
// Hide only the matching wrappers, keeping ordinary code examples and prose intact.
function planParts(turn) {
  return turn.parts.filter((part,i,parts) => {
    if (!part.text) return true;
    const before = parts[i-1]?.tool;
    if (planData(before) && part.text === JSON.stringify(before.result,null,2)) return false;
    const after = i === parts.length-1 ? turn.proposal : parts[i+1]?.tool;
    if (!after?.arguments || !planData(after)) return true;
    const match = part.text.trim().match(/^```(?:json)?\s*(\{[\s\S]*\})\s*```$/i);
    if (!match) return true;
    try {
      const obj = JSON.parse(match[1]);
      const value = v => v?.value ?? v;
      return obj.name !== after.name || value(obj.arguments?.steps) !== after.arguments.steps ||
        value(obj.arguments?.completed) !== after.arguments.completed;
    } catch { return true; }
  });
}

function planText(plan) {
  return plan.steps.map((step,i) => (i < plan.completed ? '- [x] ' : '- [ ] ') + step).join('\n');
}

function answerText(turn) {
  const parts = planParts(turn);
  const proposal = planData(turn.proposal);
  const lastPlan = parts.findLast(p => planData(p.tool));
  const lines = parts.map(p => p === lastPlan ? planText(planData(p.tool)) : p.text);
  if (proposal) lines.push(planText(proposal));
  return lines.filter(Boolean).join('\n\n').trim();
}

function planCard(action,plan,proposed=false) {
  const {steps,completed} = plan;
  const card = el('section',null,'plan-card');
  const details = el('details',null,'plan-steps'), summary = el('summary');
  details.open = true;
  const title = proposed ? 'Proposed plan' : 'Task plan';
  const count = el('span',completed + ' of ' + steps.length + ' done','plan-count');
  card.classList.toggle('complete',completed === steps.length);
  summary.append(icon('list'),title,count,icon('down'));
  if (steps.length > 1) {
    const bar = el('progress');
    bar.max = steps.length;
    bar.value = completed;
    bar.setAttribute('aria-label','Steps completed');
    summary.append(bar);
  }
  const list = el('ol');
  steps.forEach((text,i) => {
    const done = i < completed, next = i === completed;
    const step = el('li',null,done ? 'done' : next ? 'next' : '');
    const marker = el('span',done ? null : i+1,'step-number');
    if (done) marker.append(icon('check'));
    marker.setAttribute('aria-label',done ? 'Completed' : 'Step ' + (i+1));
    const label = el('span');
    inline(label,text);
    step.append(marker,label);
    if (next && !proposed) {
      step.setAttribute('aria-current','step');
      step.append(el('small','Up next'));
    }
    list.append(step);
  });
  details.append(summary,list);
  const footer = el('div',null,'plan-footer');
  const source = el('details',null,'plan-source'), toggle = el('summary','View JSON');
  toggle.prepend(icon('code'));
  const code = codeBlock('json');
  code.pre.textContent = JSON.stringify(action,null,2);
  code.copy.disabled = false;
  source.append(toggle,code.box);
  footer.append(source);
  card.append(details,footer);
  return card;
}

function toolCard(node,tool) {
  const plan = planData(tool);
  if (plan) {
    const previous = node.querySelector('.task-plan');
    const card = planCard(tool,plan);
    card.classList.add('task-plan');
    if (previous) {
      card.firstElementChild.open = previous.firstElementChild.open;
      previous.replaceWith(card);
    } else node.append(card);
    return;
  }
  const details = el('details');
  const title = names[tool.name] || tool.name || 'Tool request';
  const summary = el('summary',title + ' · ' + (tool.error ? 'Failed' : 'Completed'));
  if (tool.error) summary.className = 'error';
  details.append(summary,el('pre',JSON.stringify({arguments:tool.arguments,result:tool.result},null,2)));
  node.append(details);
  if (tool.error) return;
  if (tool.name === 'create_note') {
    const file = button(tool.result.filename, () => download(tool.result.filename,tool.arguments.content),'download');
    file.className = 'file';
    node.append(file);
  }
}
function turnNode(turn, last) {
  const row = el('div',null,'turn'), reply = el('div',null,'reply');
  const user = el('div',turn.user,'user');
  if (turn.files.length) user.append(el('small',turn.files.join(' · ')));
  const author = el('div',null,'author'), mark = el('img');
  mark.src = 'webui_logo.png'; mark.alt = '';
  author.append(mark,'Instinct',el('small',turn.agent ? 'Agent' : ''));
  reply.append(author);
  row.append(user,reply);
  if (last && busy) {
    liveReply = {reply, index:0};
    writeParts();
  } else {
    for (const part of planParts(turn)) {
      if (part.tool) toolCard(reply,part.tool);
      else markdown(reply,part,false);
    }
    turnActions(reply,turn,last);
  }
  return row;
}
function turnActions(reply,turn,last) {
  const plan = planData(turn.proposal);
  const preview = plan && planCard(turn.proposal,plan,true);
  if (preview) reply.append(preview);
  if (last && turn.proposal) {
    const run = button(plan ? 'Use plan' : 'Run · ' + names[turn.proposal.name], () => {
      if (!chat.agent) { toast('Enable Agent to run this tool.'); return; }
      current = turn;
      current.status = 'Running tool…';
      const control = preview || run;
      while (control.nextSibling) control.nextSibling.remove();
      control.remove();
      liveReply = {reply, index:turn.parts.length};
      setBusy(true); updatePending();
      send({op:'run', action:turn.proposal, files:files(), tools:prefs.enabled});
    }, plan ? 'check' : 'bot');
    run.className = 'run-tool';
    (preview?.querySelector('.plan-footer') || reply).append(run);
  }
  if (turn.error) reply.append(el('div',turn.error,'error'));
  if (turn.cancelled) reply.append(el('small','Stopped'));
  const actions = el('div',null,'row');
  if (turn.answer || plan || reply.querySelector('.task-plan')) actions.append(button('Copy',async () => {
    try { await navigator.clipboard.writeText(answerText(turn)); toast('Copied'); }
    catch { toast('Select the reply and press Ctrl C to copy.'); }
  },'copy'));
  if (last) actions.append(button('Regenerate',() => submit(turn),'refresh'));
  if (prefs.speed && turn.stats) actions.append(el('span',turn.stats.tokens+' tokens · '+
    turn.stats.tokens_per_second.toFixed(1)+' tokens/s'));
  reply.append(actions);
}
let liveReply, frameId = null;
const halo = $('pending').querySelector('svg');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
function updatePending() {
  $('pending').hidden = !busy;
  const label = busy ? current.status || 'Generating…' : '';
  if ($('pendingText').textContent !== label) $('pendingText').textContent = label;
  if (!busy || reducedMotion.matches) halo.pauseAnimations();
  else if (halo.animationsPaused()) halo.unpauseAnimations();
}
reducedMotion.addEventListener('change', updatePending);
function renderThread() {
  liveReply = null;
  const filled = !!chat.turns.length;
  document.querySelector('main').classList.toggle('filled',filled);
  $('thread').hidden = !filled;
  $('turns').replaceChildren(...chat.turns.map((t,i) => turnNode(t,i === chat.turns.length-1)));
  updatePending();
  $('thread').scrollTop = $('thread').scrollHeight;
}
// Only the last text part is mutable. Tool cards and previous rounds stay mounted.
function writeParts() {
  const state = liveReply;
  const {reply} = state;
  while (state.index < current.parts.length) {
    const part = current.parts[state.index];
    if (part.tool) toolCard(reply,part.tool);
    else {
      const streaming = busy && state.index === current.parts.length-1;
      // Only the worker can designate a standalone code block as a proposal.
      const preview = state.index === current.parts.length-1 && planData(current.proposal);
      if (state.writer && (preview || state.writer.part !== part)) {
        // Replace just the active part, preserving earlier tool rounds.
        while (reply.lastChild !== state.anchor) reply.lastChild.remove();
        state.writer = null;
      }
      if (preview) break;
      if (state.writer) state.writer.update(streaming);
      else {
        state.anchor = reply.lastChild;
        state.writer = markdown(reply,part,streaming);
      }
      if (streaming) break;
      state.writer = null;
    }
    state.index++;
  }
}

function queueReply() {
  if (frameId === null) frameId = requestAnimationFrame(updateLast);
}

function updateLast() {
  frameId = null;
  const thread = $('thread'), body = liveReply.writer?.thought;
  const follow = thread.scrollHeight - thread.clientHeight - thread.scrollTop < 72;
  const followThought = !body || body.scrollHeight - body.clientHeight - body.scrollTop < 16;
  writeParts();
  if (!busy) {
    turnActions(liveReply.reply,current,true);
    liveReply = null;
  }
  updatePending();
  const nextBody = liveReply?.writer?.thought;
  if (nextBody && (nextBody !== body || followThought)) nextBody.scrollTop = nextBody.scrollHeight;
  if (follow) thread.scrollTop = thread.scrollHeight;
}

function resize() {
  const area = $('prompt');
  area.style.height = 'auto';
  area.style.height = area.scrollHeight+'px';
  $('send').disabled = !busy && !area.value.trim() && !files().length;
}
function setBusy(value) {
  busy = value;
  for (const id of ['new','search','more','prompt','agent','think','attach','tools','model','runtime']) $(id).disabled = value;
  $('send').replaceChildren(icon(busy ? 'stop' : 'up'));
  $('send').title = busy ? 'Stop generating' : 'Send message';
  $('send').setAttribute('aria-label',$('send').title);
  showList(busy ? !!chat.archived : viewingArchive); showFiles(); resize();
}
function submit(retry) {
  if (busy) return;
  if (!prefs.model) { $('model').click(); return; }
  const user = retry?.user || $('prompt').value.trim() || (files().length ? 'Summarize the attached files.' : '');
  if (!user) return;
  if (chat.agent && files().length && !prefs.enabled.includes('files')) {
    toast('Enable Read and search in Agent tools to use attachments.'); return;
  }
  if (retry) chat.turns.pop();
  else { $('prompt').value = ''; drafts.delete(chat.id); }
  const history = prefs.historySize ? chat.turns.filter(t => t.answer && !t.error && !t.cancelled)
    .slice(-prefs.historySize).map(t => ({user:t.user, answer:t.answer})) : [];
  current = {user, files:files().map(f => f.name), parts:[], answer:'', agent:chat.agent, status:'Starting…'};
  chat.turns.push(current);
  if (!chat.title) chat.title = user.replace(/\s+/g,' ').slice(0,55);
  if (chats.includes(chat)) chats.splice(chats.indexOf(chat),1);
  chats.unshift(chat);
  setBusy(true); renderThread(); persist();
  send({op:'generate', streamDeltas:true, text:user, history, files:files(), model:prefs.model,
    tools:chat.agent ? prefs.enabled : [], thinking:chat.think,
    temperature:prefs.temperature, penalty:prefs.penalty, maxTokens:prefs.maxTokens, historySize:prefs.historySize});
}
function finish(error, result = {}) {
  if (!busy) { if (error) toast(error); return; }
  // Flush synchronously even if the WebView has suspended animation frames.
  if (frameId !== null) cancelAnimationFrame(frameId);
  current.answer = answerText(current);
  current.error = error;
  current.stats = result.stats;
  current.cancelled = result.cancelled;
  if (!error && !current.cancelled && !current.proposal && !current.parts.some(p => p.tool || p.text?.trim())) {
    current.error = 'The model returned no text. Try a chat checkpoint or regenerate.';
  }
  delete current.status;
  setBusy(false); updateLast(); persist(); $('prompt').focus();
}
async function send(request) {
  try { await core.invoke('send',{request}); }
  catch (error) { $('status').textContent = 'Worker unavailable'; finish(String(error)); }
}
function handle(message) {
  switch (message.event) {
    case 'models':
      models = message.paths;
      if (!models.includes(prefs.model)) {
        prefs.model = models.find(p => /sft/i.test(p) && /\.pth$/.test(p)) || models[0] || '';
      }
      if ($('unload').disabled) $('status').textContent = models.length ? 'On device' : 'No models found';
      showModel(); break;
    case 'unloaded':
      $('status').textContent = 'On device'; $('unload').disabled = true; $('backend').textContent = ''; break;
    case 'loading':
      $('status').textContent = 'Loading model…'; current.status = 'Loading '+modelLabel(message.path)+'…'; updatePending(); break;
    case 'ready':
      $('status').textContent = message.device.toUpperCase() + ' · Model loaded';
      $('backend').textContent = 'Loaded '+message.path+' · '+message.context+' context tokens'+(message.static ? ' · Static cache' : '');
      $('unload').disabled = false;
      current.status = 'Generating…'; updatePending(); break;
    case 'text': {
      const last = current.parts.at(-1);
      if (!last || last.tool || last.round !== message.round) {
        current.parts.push({round:message.round, text:message.delta ?? message.text});
      } else if (message.delta !== undefined) last.text += message.delta;
      else if (message.text.startsWith(last.text)) last.text = message.text;
      else current.parts[current.parts.length-1] = {round:message.round, text:message.text};
      current.status = 'Generating…'; queueReply(); break;
    }
    case 'tool':
      current.parts.push({tool:message.tool}); current.status = 'Working…'; queueReply(); break;
    case 'proposal':
      current.proposal = message.action; break;
    case 'approved': {
      delete current.proposal;
      if (planData(message.tool)) {
        current.parts.push({tool:message.tool});
        finish(); break;
      }
      const result = message.tool.result;
      const text = String(result.result ?? result.time ?? result.text ?? result.filename ??
        JSON.stringify(result,null,2));
      current.parts.push({tool:message.tool},{text});
      finish(); break;
    }
    case 'done': finish(null,message); break;
    case 'exit':
      $('status').textContent = 'Worker unavailable';
      finish('The inference worker exited. Check your Python environment and refresh models.'); break;
    case 'error':
      if ($('unload').disabled) $('status').textContent = 'Model not loaded';
      finish(message.message); break;
  }
}
$('prompt').oninput = resize;
$('send').onclick = () => {
  if (!busy) { submit(); return; }
  current.status = 'Stopping…'; updatePending(); send({op:'stop'});
};
$('prompt').onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault(); submit();
  }
};
document.onkeydown = e => {
  if (e.isComposing || document.querySelector('dialog[open]')) return;
  if (e.key === 'Escape' && busy) $('send').click();
  if (!e.ctrlKey) return;
  if (e.key.toLowerCase() === 'n') { e.preventDefault(); $('new').click(); }
  if (e.key.toLowerCase() === 'k') { e.preventDefault(); $('search').click(); }
};
document.querySelectorAll('[data-prompt]').forEach(b => b.onclick = () => {
  if (b.hasAttribute('data-agent')) mode('agent',true);
  $('prompt').value = b.dataset.prompt; resize(); $('prompt').focus();
});
selectChat();
event.listen('chat', ({payload}) => handle(payload)).then(() => send({op:'models'})).catch(e => toast(String(e)));
