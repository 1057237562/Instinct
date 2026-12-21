// Paths use a 24-unit grid and inherit the current theme.
const paths = {
  sidebar: 'M4 4h16q1 0 1 1v14q0 1-1 1H4q-1 0-1-1V5q0-1 1-1M9 4v16',
  plus: 'M12 5v14M5 12h14',
  search: 'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M16 16l5 5',
  tools: 'M5 3h5v6H4V3h1M15 3h6v6h-6zM4 14h6v6H4zM18 13v8m-4-4h8',
  settings: 'M10 3h4l.6 2.2 2.1 1.2 2.2-.6 2.1 3.6-1.6 1.6v2l1.6 1.6-2.1 3.6-2.2-.6-2.1 1.2L14 21h-4l-.6-2.2-2.1-1.2-2.2.6L3 14.6 4.6 13v-2L3 9.4l2.1-3.6 2.2.6 2.1-1.2zM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  device:'M3 4h18v12H3zM9 20h6M12 16v4',right:'M9 6l6 6-6 6',down:'M6 9l6 6 6-6',
  more:'M5 12h.5m6.25 0h.5m6.25 0h.5',
  moon:'M21 14a9 9 0 0 1-11-11 9.1 9.1 0 1 0 11 11',
  sun:'M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19',
  min:'M5 12h14',max:'M5 5h14v14H5z',x:'M5 5l14 14M19 5 5 19',
  bot:'M12 7V3H9M6 7h12q2 0 2 2v9q0 2-2 2H6q-2 0-2-2V9q0-2 2-2M9 12v3m6-3v3M2 12v3m20-3v3',
  think:'M12 5a3 3 0 0 0-6 1 4 4 0 0 0-2 6 4 4 0 0 0 2 7 3.2 3.2 0 0 0 6-1V5a3 3 0 0 1 6 1 4 4 0 0 1 2 6 4 4 0 0 1-2 7 3.2 3.2 0 0 1-6-1M4 12l2-1m14 1-2-1M9 15q0-2 3-3m0-3q3 0 3-2',
  sliders:'M3 6h4m4 0h10M3 12h11m4 0h3M3 18h4m4 0h10M7 6a2 2 0 1 1 4 0 2 2 0 1 1-4 0M14 12a2 2 0 1 1 4 0 2 2 0 1 1-4 0M7 18a2 2 0 1 1 4 0 2 2 0 1 1-4 0',
  up:'M12 20V4M5 11l7-7 7 7',stop:'M6 6h12v12H6z',
  code:'M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  pen:'M4 16 17 3l4 4L8 20l-5 1zM14 6l4 4M4 16l4 4',
  idea:'M9 17c0-3-4-4-4-8a7 7 0 0 1 14 0c0 4-4 5-4 8zM10 21h4M12 17v-5l-2-2m2 2 2-2',
  list:'M3 6l2 2 3-4M11 6h10M3 13l2 2 3-4M11 13h10M4 20h2m5 0h10',
  shield:'M12 3q4 3 8 3v5q0 7-8 10-8-3-8-10V6q4 0 8-3M8.5 12l2.5 2.5 4.5-5',
  refresh:'M21 5v6h-6M3 19v-6h6M5 8a8 8 0 0 1 14-1l2 4M3 13l2 4a8 8 0 0 0 14-1',
  trash:'M3 6h18M10 3h4M6 6l1 15h10l1-15M10 10v7m4-7v7',
  archive:'M3 4h18v4H3zM5 8v12h14V8M10 12h4',
  restore:'M3 4h18v4H3zM5 8v12h14V8M12 17v-6m-3 3 3-3 3 3',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4',
  chat:'M5 4h14q2 0 2 2v10q0 2-2 2H9l-6 3V6q0-2 2-2',
  copy:'M9 9h11v12H9zM5 15H3V3h11v2',
  file:'M5 3h9l5 5v13H5zM14 3v5h5M9 12h6m-6 4h4',
  check:'M4 13l5 5L20 6'
};

function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns,'svg');
  const path = document.createElementNS(ns,'path');
  path.setAttribute('d',paths[name]);
  const attrs = {viewBox:'0 0 24 24',fill:name==='stop'?'currentColor':'none',stroke:'currentColor',
    'stroke-width':name==='more'?3:1.7,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':true};
  for(const [key,value] of Object.entries(attrs)) svg.setAttribute(key,value);
  svg.append(path);
  return svg;
}
document.querySelectorAll('[data-icon]').forEach(el => el.prepend(icon(el.dataset.icon)));
