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
    window.__TAURI__.event.emit('startup-verified');
  }, 100);
})();
