// Runs only in the hidden WebView2 test profile, with a memory-only clipboard.
(() => {
  const checkStartup = setInterval(async () => {
    if (!['On device', 'No models found'].includes(document.getElementById('status').textContent)) return;
    if (!document.querySelector('.welcome img').naturalWidth) return;
    clearInterval(checkStartup);
    const agent = document.getElementById('agent');
    agent.click();
    if (agent.getAttribute('aria-pressed') !== 'true') return;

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
    if (copied === source && buttons[1].textContent === 'Copied')
      window.__TAURI__.event.emit('startup-verified');
  }, 100);
})();
