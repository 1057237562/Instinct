// Runs only in the hidden WebView2 test profile, with a memory-only clipboard.
(() => {
  const checkStartup = setInterval(async () => {
    if (!['On device', 'No models found'].includes(document.getElementById('status').textContent)) return;
    if (!document.querySelector('.welcome img').naturalWidth) return;
    clearInterval(checkStartup);
    const agent = document.getElementById('agent');
    agent.click();
    if (agent.getAttribute('aria-pressed') !== 'true') return;

    $('settings').click();
    const maxTokensRow = [...document.querySelectorAll('#controls label')]
      .find(row => row.firstChild.textContent === 'Max reply tokens');
    const maxTokensInput = maxTokensRow?.querySelector('input');
    if (maxTokensInput?.max !== '65536' || maxTokensInput.step !== '128') return;
    maxTokensInput.value = '65536';
    maxTokensInput.dispatchEvent(new Event('input'));
    if (maxTokensRow.querySelector('output').textContent !== '65536' || prefs.maxTokens !== 65536) return;
    $('reset').click();
    if (prefs.maxTokens !== defaults.maxTokens) return;
    $('preferences').close();

    const halo = document.querySelector('#pending svg');
    if (!halo?.animationsPaused() || !halo.querySelector('animateTransform')) return;
    const sample = {text: '<think>\nCheck `</think>` as text.\n~~~py\nprint(1)\n~~~\n'};
    const output = document.createElement('div');
    markdown(output, sample, true);
    if (!output.querySelector('.reasoning')?.open) return;
    output.querySelector('summary').click();
    output.replaceChildren();
    markdown(output, sample, true);
    if (output.querySelector('.reasoning').open) return;

    const source = 'def example():\r\n    return "<b>"\r\n\r\n';
    sample.text += '</think>\nAnswer\n```python\r\n' + source + '```';
    output.replaceChildren();
    markdown(output, sample, false);
    const buttons = output.querySelectorAll('.code-bar button');
    if (buttons.length !== 2 || output.querySelector('b')) return;
    let copied;
    Object.defineProperty(navigator, 'clipboard', {
      value: {writeText: async text => { copied = text; }}
    });
    buttons[0].click();
    if (copied !== 'print(1)\n') return;
    buttons[1].click();
    await Promise.resolve();
    if (copied !== source || buttons[1].textContent !== 'Copied') return;

    const fixture = (id, title) => ({
      id, title, turns:[{user:title, answer:'Hello', files:[], parts:[{text:'Hello'}]}]
    });
    const active = fixture('one', 'Current chat'), other = fixture('two', 'Saved <b>chat</b>');
    const stored = () => JSON.parse(localStorage.getItem('chats'));
    const action = label => document.querySelector('#chatList button[title="' + label + '"]');
    chats.splice(0, chats.length, active, other);
    selectChat(active);
    $('prompt').value = 'Unsent draft';
    attachments.set(active.id, [{name:'memo.txt', text:'Keep'}]);
    current = active.turns[0];
    setBusy(true);
    renderThread();
    if (halo.getBoundingClientRect().width !== 32 || action('Archive') || action('Delete')) return;
    setBusy(false);
    renderThread();

    // Manage a different row without losing the open conversation or its draft.
    const second = () => $('chatList').lastElementChild;
    second().querySelector('[title="Archive"]').click();
    if (!stored()[1].archived || $('chatList').childElementCount !== 1 || chat !== active) return;
    $('archived').click();
    action('Restore').click();
    if (stored()[1].archived || document.querySelector('#chatList .chat-item')) return;
    $('recent').click();
    second().querySelector('[title="Delete"]').click();
    if ($('deleteTitle').textContent !== other.title || $('deleteTitle').querySelector('b')) return;
    $('confirm').querySelector('[data-dismiss]').click();
    if (stored().length !== 2) return;
    second().querySelector('[title="Delete"]').click();
    $('remove').click();
    if (stored().length !== 1 || chat !== active || $('prompt').value !== 'Unsent draft') return;

    action('Archive').click();
    if (chat === active || !stored()[0].archived) return;
    $('search').click();
    $('results').querySelector('button').click();
    if (chat !== active || $('prompt').value !== 'Unsent draft' || files()[0]?.text !== 'Keep') return;
    if ($('archived').getAttribute('aria-pressed') !== 'true') return;
    $('more').click();
    if ($('archive').textContent !== 'Restore') return;
    $('archive').click();
    if (stored()[0].archived || !$('chatList').querySelector('.active')) return;
    action('Delete').click();
    $('remove').click();
    if (stored().length || drafts.has(active.id) || attachments.has(active.id)) return;

    // The hidden WebView may suspend animation frames. Drive each frame manually.
    current = {user:'Stream', files:[], parts:[], answer:''};
    chat.turns.push(current);
    setBusy(true);
    renderThread();
    const flushFrame = () => { cancelAnimationFrame(frameId); updateLast(); };
    const chunk = (delta,round=0) => handle({event:'text',round,delta});
    chunk('<thi');
    const pendingFrame = frameId;
    chunk('nk>\n' + 'One **line**.\n\n'.repeat(200));
    if (frameId !== pendingFrame || frameId === null) return;
    flushFrame();
    const reply = document.querySelector('#turns .reply');
    const thought = reply.querySelector('.reasoning'), body = thought.lastElementChild;
    const first = body.firstElementChild;
    body.scrollTop = 0;
    chunk('~~~py\r\nprint(');
    flushFrame();
    const code = body.querySelector('pre');
    if (!thought.open || body.scrollTop !== 0 || first !== body.firstElementChild) return;
    chunk('1)\r\n~~');
    flushFrame();
    chunk('~\r\n</think>\nDone.\n');
    handle({event:'tool', tool:{name:'calculate_math',result:{result:4}}});
    chunk('Temporary',1);
    flushFrame();
    const card = reply.querySelector('details:not(.reasoning)');
    card.open = true;
    if (thought.open || !reply.contains(first) || !reply.contains(code) || code.textContent !== 'print(1)\r\n') return;
    handle({event:'text', round:1, text:'Corrected.\n\n' + 'Paragraph.\n\n'.repeat(200)});
    flushFrame();
    if (reply.textContent.includes('Temporary') || !reply.contains(card) || !card.open) return;
    $('thread').scrollTop = 0;
    chunk('Last chunk',1);
    handle({event:'done',cancelled:true});
    if (frameId !== null || !current.answer.endsWith('Last chunk') || !reply.textContent.includes('Last chunk')) return;
    if ($('thread').scrollTop !== 0 || !reply.contains(first) || !card.open || !halo.animationsPaused()) return;

    // A standalone code sample stays code until the worker flags a plan proposal.
    const proposal = {name:'update_plan', arguments:{steps:'1. Connect to network\n2. Check <b>status</b>', completed:1}};
    const json = '```json\n' + JSON.stringify(proposal,null,2) + '\n```';
    current = {user:'Plan', files:[], agent:true, parts:[], answer:''};
    chat.agent = true;
    chat.turns = [current];
    setBusy(true);
    renderThread();
    chunk(json);
    flushFrame();
    if (!$('turns').querySelector('.code-block') || $('turns').querySelector('.plan-card')) return;
    handle({event:'proposal',action:proposal});
    handle({event:'done'});
    const plan = () => $('turns').querySelector('.plan-card');
    if (!plan()?.querySelector('.run-tool') || plan().querySelector('b') || plan().querySelector('.plan-source').open) return;
    if (plan().querySelector('progress').value !== 1 || $('turns').querySelector('.reply > .code-block')) return;
    const approved = new Promise(resolve => {
      event.listen('chat', ({payload}) => { if (payload.event === 'approved') resolve(); })
        .then(() => plan().querySelector('.run-tool').click());
    });
    await approved;
    if (current.proposal || !plan()?.querySelector('[aria-current="step"]') || plan().querySelector('.run-tool')) return;
    if (current.answer !== '- [x] Connect to network\n- [ ] Check <b>status</b>') return;
    // Reopen a legacy chat including the old automatic JSON echo.
    const tool = current.parts.at(-1).tool;
    current.parts.push({text:JSON.stringify(tool.result,null,2)});
    renderThread();
    if ($('turns').querySelector('.reply > .code-block, .reply > p') || !plan()) return;
    plan().querySelector('.plan-source summary').click();
    plan().querySelector('.code-bar button').click();
    if (JSON.parse(copied).result.completed !== 1) return;
    current.parts.push({tool:{...tool,result:{...tool.result,completed:2}}},{text:'All done.'});
    renderThread();
    if ($('turns').querySelectorAll('.plan-card').length !== 1 || !plan().classList.contains('complete')) return;
    if ($('turns').querySelector('.reply > p')?.textContent !== 'All done.') return;
    window.__TAURI__.event.emit('startup-verified');
  }, 100);
})();
