// Layout check for diagrams rendered by the draw.io viewer. Sets document.title to "OK" or the problems found.
// Text must sit inside its own shape with >= 6 px clearance, must not touch other shapes, other text or arrows.
function runCheck() {
  const svg = document.querySelector('.mxgraph svg'); if (!svg) { document.title = 'no svg'; return; }
  const P = [];
  const R = e => e.getBoundingClientRect();
  const inFO = e => !!e.closest('foreignObject');
  // text boxes: tight bounds of each label's content
  const labels = [...svg.querySelectorAll('foreignObject')].map(fo => {
    let L = 1e9, T = 1e9, Rr = -1e9, B = -1e9;
    const add = q => { if (q.width < 0.5 || q.height < 0.5) return; L = Math.min(L, q.left); T = Math.min(T, q.top); Rr = Math.max(Rr, q.right); B = Math.max(B, q.bottom); };
    const w = document.createTreeWalker(fo, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) { if (!n.textContent.trim() || n.parentElement.closest('mjx-container')) continue;
      const r = document.createRange(); r.selectNodeContents(n); [...r.getClientRects()].forEach(add); }
    fo.querySelectorAll('mjx-container').forEach(m => add(m.getBoundingClientRect()));
    const b = { left: L, top: T, right: Rr, bottom: B, width: Rr - L, height: B - T };
    return { b, s: fo.textContent.trim().slice(0, 30) };
  }).filter(l => l.b.width > 2 && l.s.length);
  const shapes = [...svg.querySelectorAll('rect,ellipse,path,image')].filter(e => !inFO(e) && !e.closest('mjx-container'))
    .map(e => ({ e, b: R(e), fill: e.getAttribute('fill'), stroke: e.getAttribute('stroke') }))
    .filter(s => s.b.width > 1 && s.b.height > 1);
  const filled = shapes.filter(s => s.e.tagName === 'image' || (s.fill && s.fill !== 'none' && s.fill !== 'transparent'));
  const lines = [...svg.querySelectorAll('path')].filter(e => !inFO(e) && !e.closest('mjx-container') && (e.getAttribute('fill') === 'none' || !e.getAttribute('fill')) && e.getAttribute('stroke') && e.getAttribute('stroke') !== 'none').map(e => ({ e }));
  const area = b => b.width * b.height;
  const contains = (o, x, y) => x > o.left && x < o.right && y > o.top && y < o.bottom;
  const ov = (a, b, m) => a.left < b.right + m && b.left < a.right + m && a.top < b.bottom + m && b.top < a.bottom + m;
  for (const L of labels) {
    const cx = (L.b.left + L.b.right) / 2, cy = (L.b.top + L.b.bottom) / 2;
    const cont = filled.filter(s => contains(s.b, cx, cy)).sort((a, b) => area(a.b) - area(b.b));
    const own = cont[0];
    if (own && area(own.b) < 400000) {         // label inside a box (not a lane): clearance to its outline
      const m = own.e.tagName === 'ellipse' ? 2 : 6, o = own.b, b = L.b;
      if (b.left < o.left + m || b.right > o.right - m || b.top < o.top + m - 2 || b.bottom > o.bottom - m + 2) P.push('edge: ' + L.s);
    }
    for (const s of filled) {
      if (cont.includes(s)) continue;
      if (ov(L.b, s.b, 3)) P.push('touches shape: ' + L.s);
    }
    for (const l of lines) {
      const len = l.e.getTotalLength ? l.e.getTotalLength() : 0, ctm = l.e.getScreenCTM();
      for (let t = 0; t <= len; t += 2) {
        const q = l.e.getPointAtLength(t).matrixTransform(ctm);
        if (q.x > L.b.left - 3 && q.x < L.b.right + 3 && q.y > L.b.top - 3 && q.y < L.b.bottom + 3) { P.push('arrow through: ' + L.s); break; }
      }
    }
  }
  for (let i = 0; i < labels.length; i++) for (let j = i + 1; j < labels.length; j++)
    if (ov(labels[i].b, labels[j].b, 2)) P.push('text/text: ' + labels[i].s + ' | ' + labels[j].s);
  const box = R(svg);
  document.title = (P.length ? [...new Set(P)].join(' ;; ') : 'OK') + ' @' + Math.round(box.width) + 'x' + Math.round(box.height);
}
window.addEventListener('load', () => setTimeout(runCheck, 9000));
