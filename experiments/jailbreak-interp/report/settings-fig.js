// The four-settings figure: two animated views (characters, the default, and scenes), one set of controls.
// It plays once when it first comes into view; Replay restarts it, Pause holds it, the bar scrubs it.
document.querySelectorAll('.cast-fig').forEach(fig => {
  const views = [...fig.querySelectorAll('.cast-view')];
  const cur = () => views.find(v => !v.hidden);
  const btnPP = fig.querySelector('[data-act="pause"]'), btnRe = fig.querySelector('[data-act="replay"]');
  const rng = fig.querySelector('.cast-tl input'), st = fig.querySelector('.cast-tl .st');
  const anims = () => cur().getAnimations({ subtree: true }).filter(a => isFinite(a.effect.getComputedTiming().endTime));
  const len = () => Math.max(1, ...anims().map(a => a.effect.getComputedTiming().endTime));
  const seek = t => cur().getAnimations({ subtree: true }).forEach(a => { a.currentTime = t; });
  const setPaused = p => { fig.classList.toggle('paused', p); btnPP.textContent = p ? '▶ Play' : '❚❚ Pause'; };
  let done = false, drag = false;
  const replay = () => { seek(0); setPaused(false); };
  // Characters panels are drawn at 500x300 and scaled to the panel's width.
  const fit = () => fig.querySelectorAll('.cast-v5 .panel').forEach(p => p.style.setProperty('--k', p.clientWidth / 500));
  new ResizeObserver(fit).observe(fig); fit();
  fig.querySelectorAll('.cast-switch button').forEach(b => b.addEventListener('click', () => {
    fig.querySelectorAll('.cast-switch button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    views.forEach(v => { v.hidden = v.dataset.view !== b.dataset.view; });
    fit(); replay();
  }));
  btnPP.addEventListener('click', () => { if (done && !fig.classList.contains('paused')) return replay(); setPaused(!fig.classList.contains('paused')); });
  btnRe.addEventListener('click', replay);
  rng.addEventListener('pointerdown', () => { drag = true; setPaused(true); });
  window.addEventListener('pointerup', () => { drag = false; });
  rng.addEventListener('input', () => { setPaused(true); seek(rng.value / 1000 * len()); });
  setPaused(true);
  new IntersectionObserver((es, o) => { if (es[0].isIntersecting) { replay(); o.disconnect(); } }, { threshold: 0.25 }).observe(fig);
  (function tick() {
    const L = len(), t = Math.min(Math.max(0, ...anims().map(a => a.currentTime || 0)), L);
    if (!drag) rng.value = Math.round(t / L * 1000);
    done = t >= L - 1;
    st.textContent = done ? '✓ done' : (t / 1000).toFixed(1) + ' / ' + (L / 1000).toFixed(1) + ' s';
    st.classList.toggle('done', done);
    if (done && !fig.classList.contains('paused')) btnPP.textContent = '↺ Play again';
    requestAnimationFrame(tick);
  })();
});
