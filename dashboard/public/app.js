/* CleanInsider dashboard - vanilla JS, no dependencies, no build step.
 *
 * Security: every value from the snapshot is rendered through textContent /
 * createElement / createElementNS. Never innerHTML. No inline styles via
 * setAttribute('style'); CSSOM (el.style.x = ...) only.
 */
'use strict';

(function () {
  // ------------------------------------------------------------------ config
  var REFRESH_MS = 60 * 1000;
  var TICK_MS = 15 * 1000;
  var STALE_MS = 15 * 60 * 1000;
  var HEARTBEAT_LATE_MS = 3 * 60 * 1000;
  var API_URL = '/api/snapshot';
  var NA = 'n/a';
  var MINUS = '−';
  var SVG_NS = 'http://www.w3.org/2000/svg';
  var ET_TZ = 'America/New_York';

  // ------------------------------------------------------------------ state
  var lastGood = null; // last successfully parsed snapshot
  var lastGoodAt = null; // Date when it was fetched
  // Central clock: Cloudflare's time (X-Server-Time on /api/snapshot) minus
  // this computer's clock, measured at the midpoint of each fetch. Every "now"
  // on the page goes through nowMs(), never the bare computer clock.
  var clockOffsetMs = 0;
  var clockSynced = false;
  var inflight = false;
  var refreshTimer = null;
  var charts = []; // {host, draw}
  var ui = { preregFull: false };

  // ------------------------------------------------------------------ utils
  function isNum(v) {
    return typeof v === 'number' && isFinite(v);
  }
  function isObj(v) {
    return v !== null && typeof v === 'object' && !Array.isArray(v);
  }
  function arr(v) {
    if (Array.isArray(v)) return v;
    if (v === null || v === undefined || v === '') return [];
    return [v];
  }
  function obj(v) {
    return isObj(v) ? v : {};
  }
  function str(v) {
    if (v === null || v === undefined || v === '') return NA;
    return String(v);
  }
  function $(id) {
    return document.getElementById(id);
  }

  /** el('div', {class: 'x', text: 'y', title: 'z', data: {k: v}}, children...) */
  function el(tag, attrs) {
    var node = document.createElement(tag);
    applyAttrs(node, attrs);
    for (var i = 2; i < arguments.length; i++) append(node, arguments[i]);
    return node;
  }
  function svgEl(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    applyAttrs(node, attrs);
    for (var i = 2; i < arguments.length; i++) append(node, arguments[i]);
    return node;
  }
  function applyAttrs(node, attrs) {
    if (!attrs) return;
    Object.keys(attrs).forEach(function (k) {
      var v = attrs[k];
      if (v === null || v === undefined || v === false) return;
      if (k === 'style') return; // forbidden by CSP; use el.style instead
      if (k === 'text') node.textContent = String(v);
      else if (k === 'class') node.setAttribute('class', v);
      else if (k === 'data') {
        Object.keys(v).forEach(function (dk) {
          node.dataset[dk] = String(v[dk]);
        });
      } else node.setAttribute(k, v === true ? '' : String(v));
    });
  }
  function append(node, child) {
    if (child === null || child === undefined || child === false) return;
    if (Array.isArray(child)) {
      child.forEach(function (c) {
        append(node, c);
      });
    } else if (child instanceof Node) node.appendChild(child);
    else node.appendChild(document.createTextNode(String(child)));
  }
  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  // ------------------------------------------------------------- formatting
  var nfCache = {};
  function nf(dp) {
    if (!nfCache[dp]) {
      nfCache[dp] = new Intl.NumberFormat('en-US', {
        minimumFractionDigits: dp,
        maximumFractionDigits: dp,
      });
    }
    return nfCache[dp];
  }
  function signOf(v, dp) {
    var eps = 0.5 * Math.pow(10, -dp);
    if (v >= eps) return '+';
    if (v <= -eps) return MINUS;
    return '';
  }
  function fmtNum(v, dp, sign) {
    if (!isNum(v)) return NA;
    if (dp === undefined) dp = 2;
    var s = nf(dp).format(Math.abs(v));
    var sg = signOf(v, dp);
    if (!sign && sg === '+') sg = '';
    return sg + s;
  }
  function fmtInt(v) {
    return fmtNum(v, 0, false);
  }
  function fmtQty(v) {
    if (!isNum(v)) return NA;
    return fmtNum(v, Number.isInteger(v) ? 0 : 4, false);
  }
  function fmtMoney(v, sign, dp) {
    if (!isNum(v)) return NA;
    if (dp === undefined) dp = 2;
    var sg = signOf(v, dp);
    if (!sign && sg === '+') sg = '';
    return sg + '$' + nf(dp).format(Math.abs(v));
  }
  function fmtPct(frac, sign, dp) {
    if (!isNum(frac)) return NA;
    if (dp === undefined) dp = 2;
    return fmtNum(frac * 100, dp, sign) + '%';
  }
  function fmtBps(v, sign, dp) {
    if (!isNum(v)) return NA;
    if (dp === undefined) dp = 1;
    return fmtNum(v, dp, sign === undefined ? true : sign) + ' bps';
  }
  function fmtK(v) {
    if (!isNum(v)) return NA;
    return '$' + nf(v >= 100000 ? 0 : 1).format(v / 1000) + 'k';
  }
  function toneOf(v) {
    if (!isNum(v) || v === 0) return '';
    return v > 0 ? 'pos' : 'neg';
  }

  // ------------------------------------------------------------------- time
  function nowMs() {
    return Date.now() + clockOffsetMs;
  }
  function nowDate() {
    return new Date(nowMs());
  }
  function parseTs(s) {
    if (s === null || s === undefined || s === '') return null;
    var d = new Date(s);
    return isNaN(d.getTime()) ? null : d;
  }
  var etDateTime = new Intl.DateTimeFormat('en-US', {
    timeZone: ET_TZ,
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  });
  var etTime = new Intl.DateTimeFormat('en-US', {
    timeZone: ET_TZ,
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  });
  var etDayKey = new Intl.DateTimeFormat('en-CA', {
    timeZone: ET_TZ,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  });
  var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  /** "Dec 4, 12:42 ET" (or "12:42 ET" when mode === 'auto' and it is today in ET). */
  function fmtET(s, mode) {
    var d = s instanceof Date ? s : parseTs(s);
    if (!d) return NA;
    if (mode === 'auto' && etDayKey.format(d) === etDayKey.format(nowDate())) {
      return etTime.format(d) + ' ET';
    }
    return etDateTime.format(d) + ' ET';
  }
  /** 'YYYY-MM-DD' -> 'Dec 3' without timezone shifting. */
  function fmtDay(s) {
    if (typeof s !== 'string') return NA;
    var m = /^(\d{4})-(\d{2})-(\d{2})/.exec(s);
    if (!m) return s;
    var mon = MONTHS[parseInt(m[2], 10) - 1] || m[2];
    return mon + ' ' + parseInt(m[3], 10);
  }
  function relText(ms) {
    if (!isNum(ms)) return NA;
    var future = ms < 0;
    var s = Math.abs(ms) / 1000;
    var t;
    if (s < 5) return 'just now';
    if (s < 60) t = Math.round(s) + ' s';
    else if (s < 3600) t = Math.round(s / 60) + ' min';
    else if (s < 86400 * 2) {
      var h = Math.floor(s / 3600);
      var m = Math.round((s % 3600) / 60);
      if (m === 60) {
        h += 1;
        m = 0;
      }
      t = h + ' h' + (m && h < 10 ? ' ' + m + ' min' : '');
    } else t = Math.round(s / 86400) + ' d';
    return future ? 'in ' + t : t + ' ago';
  }
  function relFromNow(s) {
    var d = s instanceof Date ? s : parseTs(s);
    return d ? relText(nowMs() - d.getTime()) : NA;
  }
  /** A span whose relative text refreshes on every tick. */
  function relSpan(s, cls) {
    var d = parseTs(s);
    var span = el('span', { class: 'rel' + (cls ? ' ' + cls : '') });
    if (!d) {
      span.textContent = NA;
      return span;
    }
    span.dataset.ts = d.toISOString();
    span.textContent = relText(nowMs() - d.getTime());
    span.title = d.toISOString();
    return span;
  }
  /** "Dec 4, 12:42 ET · 3 min ago" */
  function timeWithRel(s, mode) {
    var d = parseTs(s);
    if (!d) return el('span', { class: 'muted', text: NA });
    return el(
      'span',
      { class: 'ts', title: d.toISOString() },
      fmtET(d, mode || 'auto'),
      el('span', { class: 'muted' }, ' · ', relSpan(s))
    );
  }
  /** Is the regular session open right now (central clock)? Uses the
   * daemon's exchange-calendar times (holidays, half days) from the snapshot:
   * true / false, or null when the snapshot cannot tell (then the caller
   * falls back to the snapshot's own regular_hours flag). */
  function marketOpenNow(mk) {
    var now = nowMs();
    var so = parseTs(mk.session_open);
    var sc = parseTs(mk.session_close);
    if (so && sc && etDayKey.format(so) === etDayKey.format(new Date(now))) {
      return now >= so.getTime() && now < sc.getTime();
    }
    var no = parseTs(mk.next_open);
    if (no && now < no.getTime()) return false; // before the next open
    return null;
  }

  // ---------------------------------------------------------- UI primitives
  var ICONS = { good: '✓', warning: '!', serious: '!', critical: '✕', neutral: '•', info: 'i' };
  function badge(tone, text, icon) {
    var t = tone || 'neutral';
    return el(
      'span',
      { class: 'badge ' + t },
      el('span', { class: 'badge-icon', 'aria-hidden': 'true', text: icon || ICONS[t] || '•' }),
      el('span', { text: text })
    );
  }
  function chip(text, cls) {
    return el('span', { class: 'chip' + (cls ? ' ' + cls : ''), text: text });
  }
  function empty(text) {
    return el('p', { class: 'empty', text: text });
  }
  function num(text, tone) {
    return el('span', { class: 'num' + (tone ? ' ' + tone : ''), text: text });
  }
  function kv(label, value, extra) {
    return el('div', { class: 'kv' }, el('dt', { text: label }), el('dd', null, value, extra || null));
  }
  function kvGroup(title, items) {
    return el('div', { class: 'kv-group' }, el('h3', { text: title }), el('dl', { class: 'kv-list' }, items));
  }
  function tile(label, value, subs, opts) {
    opts = opts || {};
    return el(
      'div',
      { class: 'tile' + (opts.hero ? ' hero' : '') },
      el('div', { class: 'tile-label', text: label }),
      el('div', { class: 'tile-value' + (opts.tone ? ' ' + opts.tone : ''), text: value }),
      arr(subs).map(function (s) {
        return s instanceof Node ? s : el('div', { class: 'tile-sub', text: s });
      })
    );
  }
  function delta(text, v) {
    var t = toneOf(v);
    var icon = t === 'pos' ? '▲ ' : t === 'neg' ? '▼ ' : '';
    return el('div', { class: 'tile-sub delta ' + t, text: icon + text });
  }
  function banner(tone, title, detail) {
    return el(
      'div',
      { class: 'banner ' + tone, role: tone === 'critical' ? 'alert' : 'status' },
      el('span', { class: 'banner-icon', 'aria-hidden': 'true', text: ICONS[tone] || 'i' }),
      el('div', null, el('strong', { text: title }), detail ? el('span', { class: 'banner-detail', text: ' ' + String(detail).trim() }) : null)
    );
  }

  /**
   * table(columns, rows, opts). columns: [{label, num?, cls?}], rows: arrays of
   * cell content (Node | string). opts.stack -> card layout on phones.
   */
  function table(columns, rows, opts) {
    opts = opts || {};
    var thead = el(
      'thead',
      null,
      el(
        'tr',
        null,
        columns.map(function (c) {
          return el('th', { scope: 'col', class: c.num ? 'num' : null, text: c.label });
        })
      )
    );
    var mkRow = function (r) {
      return el(
        'tr',
        { class: r.cls || null },
        (r.cells || r).map(function (cell, i) {
          var c = columns[i] || {};
          var td = el('td', { class: (c.num ? 'num' : '') + (c.cls ? ' ' + c.cls : '') || null, data: { label: c.label || '' } });
          append(td, cell === null || cell === undefined ? NA : cell);
          return td;
        })
      );
    };
    var tbody = el('tbody', null, rows.map(mkRow));
    var t = el('table', { class: 'tbl' + (opts.stack ? ' stack' : '') }, opts.caption ? el('caption', { text: opts.caption }) : null, thead, tbody);
    if (opts.foot) t.appendChild(el('tfoot', null, opts.foot.map(mkRow)));
    return el('div', { class: 'table-wrap' }, t);
  }

  function tableView(columns, rows) {
    return el('details', { class: 'table-view' }, el('summary', { text: 'Table view' }), table(columns, rows));
  }

  // ---------------------------------------------------------------- tooltip
  var tipEl = null;
  function showTip(title, rows, x, y) {
    if (!tipEl) tipEl = $('tooltip');
    clear(tipEl);
    if (title) tipEl.appendChild(el('div', { class: 'tip-title', text: title }));
    rows.forEach(function (r) {
      tipEl.appendChild(
        el(
          'div',
          { class: 'tip-row' },
          r.key ? el('span', { class: 'tip-key ' + r.key, 'aria-hidden': 'true' }) : null,
          el('strong', { class: 'tip-val', text: r.value }),
          el('span', { class: 'tip-label', text: r.label })
        )
      );
    });
    tipEl.hidden = false;
    var w = tipEl.offsetWidth;
    var h = tipEl.offsetHeight;
    var vw = document.documentElement.clientWidth;
    var vh = document.documentElement.clientHeight;
    var left = x + 14;
    var top = y + 14;
    if (left + w > vw - 8) left = Math.max(8, x - w - 14);
    if (top + h > vh - 8) top = Math.max(8, y - h - 14);
    tipEl.style.left = left + 'px';
    tipEl.style.top = top + 'px';
  }
  function hideTip() {
    if (!tipEl) tipEl = $('tooltip');
    tipEl.hidden = true;
  }
  /** Attach hover + focus tooltip to an HTML mark. */
  function hoverTip(node, title, rows) {
    node.tabIndex = 0;
    var show = function (ev) {
      var r = node.getBoundingClientRect();
      var x = ev && isNum(ev.clientX) ? ev.clientX : r.right;
      var y = ev && isNum(ev.clientY) ? ev.clientY : r.top;
      showTip(title, rows, x, y);
    };
    node.addEventListener('pointermove', show);
    node.addEventListener('focus', function () {
      show(null);
    });
    node.addEventListener('pointerleave', hideTip);
    node.addEventListener('blur', hideTip);
  }

  // ----------------------------------------------------------------- charts
  function niceTicks(min, max, count) {
    if (!isNum(min) || !isNum(max)) {
      min = 0;
      max = 1;
    }
    if (min === max) {
      var pad = Math.abs(min) * 0.05 || 1;
      min -= pad;
      max += pad;
    }
    var raw = (max - min) / Math.max(1, count);
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var n = raw / mag;
    var step = (n >= 7.5 ? 10 : n >= 3.5 ? 5 : n >= 1.5 ? 2 : 1) * mag;
    var lo = Math.floor(min / step) * step;
    var hi = Math.ceil(max / step) * step;
    var ticks = [];
    for (var v = lo; v <= hi + step * 1e-6 && ticks.length < 50; v += step) ticks.push(Number(v.toPrecision(12)));
    return { ticks: ticks, lo: lo, hi: hi, step: step };
  }

  /** Register a chart host; draw() runs after the host is in the DOM. */
  function chartHost(draw, cls) {
    var host = el('div', { class: 'chart' + (cls ? ' ' + cls : '') });
    charts.push({ host: host, draw: draw });
    return host;
  }
  function drawCharts() {
    charts.forEach(function (c) {
      if (!c.host.isConnected) return;
      var w = c.host.clientWidth;
      if (!w) return; // collapsed; redrawn on toggle
      try {
        clear(c.host);
        c.draw(c.host, w);
      } catch (e) {
        clear(c.host);
        c.host.appendChild(empty('Chart failed to render.'));
        if (window.console) console.error(e);
      }
    });
  }

  function legend(items) {
    return el(
      'ul',
      { class: 'legend', 'aria-label': 'Legend' },
      items.map(function (it) {
        return el('li', null, el('span', { class: 'legend-key ' + it.key, 'aria-hidden': 'true' }), el('span', { text: it.label }));
      })
    );
  }

  /**
   * Line chart. opts:
   *  series: [{label, cls ('s1'|'s2'|'s3'), pts: [{x, y}]}]
   *  xMin, xMax, xTickFmt(x), xTickValues? (array), yFmt(v) tick fmt, valFmt(v) tooltip fmt,
   *  includeZero, refs: [{y, label}], marks: [{x, y, label, labelled}],
   *  tipTitle(x), tipExtra(x) -> [{label, value}], endLabels, ariaLabel, height
   */
  function lineChart(host, width, opts) {
    var W = Math.max(260, Math.floor(width));
    var H = opts.height || (W < 480 ? 200 : 240);
    var series = opts.series.filter(function (s) {
      return s.pts.length;
    });
    var ys = [];
    series.forEach(function (s) {
      s.pts.forEach(function (p) {
        ys.push(p.y);
      });
    });
    arr(opts.refs).forEach(function (r) {
      ys.push(r.y);
    });
    arr(opts.marks).forEach(function (m) {
      if (m.x >= opts.xMin && m.x <= opts.xMax) ys.push(m.y);
    });
    if (opts.includeZero) ys.push(0);
    var yt = niceTicks(Math.min.apply(null, ys), Math.max.apply(null, ys), H < 220 ? 4 : 5);
    var yFmt = opts.yFmt || function (v) {
      return fmtNum(v, 0);
    };
    var valFmt = opts.valFmt || yFmt;
    var tickLabels = yt.ticks.map(function (v) {
      return yFmt(v, yt.step);
    });
    var maxTick = Math.max.apply(
      null,
      tickLabels.map(function (t) {
        return t.length;
      })
    );

    var mt = 12;
    var mb = 28;
    var ph = H - mt - mb;
    var Y = function (y) {
      return mt + ph - ((y - yt.lo) / (yt.hi - yt.lo || 1)) * ph;
    };
    var xSpan = opts.xMax - opts.xMin || 1;

    // direct end labels: drawn only when they do not collide (legend carries identity)
    var endLabels = [];
    if (opts.endLabels) {
      series.forEach(function (s) {
        var last = s.pts[s.pts.length - 1];
        var nm = s.short === undefined ? s.label : s.short;
        endLabels.push({ p: last, y: Y(last.y), text: (nm ? nm + ' ' : '') + valFmt(last.y) });
      });
      endLabels.sort(function (a, b) {
        return a.y - b.y;
      });
      var collide = endLabels.some(function (l, i) {
        return i > 0 && l.y - endLabels[i - 1].y < 13;
      });
      if (collide) endLabels = [];
    }
    var textW = function (t) {
      return 6.6 * t.length;
    };
    var mr = 14;
    endLabels.forEach(function (l) {
      // only reserve right margin for labels that sit at the right edge
      if (l.p.x >= opts.xMin + 0.85 * xSpan) mr = Math.max(mr, 12 + textW(l.text));
    });
    var m = { l: 10 + maxTick * 6.8, r: Math.min(mr, W * 0.34), t: mt, b: mb };
    var pw = W - m.l - m.r;
    var X = function (x) {
      return m.l + ((x - opts.xMin) / xSpan) * pw;
    };

    var svg = svgEl('svg', {
      width: W,
      height: H,
      viewBox: '0 0 ' + W + ' ' + H,
      class: 'svg-chart',
      role: 'group',
      tabindex: '0',
      'aria-label': opts.ariaLabel || 'Line chart',
    });

    // grid + y ticks
    var g = svgEl('g', { 'aria-hidden': 'true' });
    yt.ticks.forEach(function (v, i) {
      var y = Y(v);
      g.appendChild(svgEl('line', { x1: m.l, x2: m.l + pw, y1: y, y2: y, class: v === 0 ? 'axis-line' : 'grid-line' }));
      g.appendChild(svgEl('text', { x: m.l - 6, y: y, class: 'tick', 'text-anchor': 'end', 'dominant-baseline': 'middle', text: tickLabels[i] }));
    });
    // x ticks
    var xTicks = opts.xTickValues;
    if (!xTicks) {
      var xt = niceTicks(opts.xMin, opts.xMax, Math.max(2, Math.floor(pw / 70)));
      xTicks = xt.ticks.filter(function (v) {
        return v >= opts.xMin && v <= opts.xMax && (!opts.integerX || Number.isInteger(v));
      });
    }
    g.appendChild(svgEl('line', { x1: m.l, x2: m.l + pw, y1: m.t + ph, y2: m.t + ph, class: 'axis-line' }));
    xTicks.forEach(function (v) {
      var x = X(v);
      g.appendChild(svgEl('text', { x: x, y: m.t + ph + 18, class: 'tick', 'text-anchor': 'middle', text: (opts.xTickFmt || String)(v) }));
    });
    // reference lines (hairline, labelled)
    arr(opts.refs).forEach(function (r) {
      var y = Y(r.y);
      g.appendChild(svgEl('line', { x1: m.l, x2: m.l + pw, y1: y, y2: y, class: 'ref-line' }));
      if (r.label) g.appendChild(svgEl('text', { x: m.l + pw - 4, y: y - 4, class: 'ref-label', 'text-anchor': 'end', text: r.label }));
    });
    svg.appendChild(g);

    // boundary markers
    var mg = svgEl('g', { 'aria-hidden': 'true' });
    arr(opts.marks).forEach(function (mk) {
      if (mk.x < opts.xMin || mk.x > opts.xMax) return;
      var x = X(mk.x);
      var y = Y(mk.y);
      mg.appendChild(svgEl('line', { x1: x - 7, x2: x + 7, y1: y, y2: y, class: 'bnd-tick' }));
      mg.appendChild(svgEl('rect', { x: x - 4.5, y: y - 4.5, width: 9, height: 9, class: 'bnd-mark', transform: 'rotate(45 ' + x + ' ' + y + ')' }));
      var nearEnd = endLabels.some(function (l) {
        return Math.abs(l.y - (y - 8)) < 16;
      });
      if (mk.labelled && mk.label && W >= 420 && !nearEnd) {
        var anchorEnd = x > m.l + pw * 0.6;
        mg.appendChild(svgEl('text', { x: anchorEnd ? x - 10 : x + 10, y: y - 8, class: 'ref-label', 'text-anchor': anchorEnd ? 'end' : 'start', text: mk.label }));
      }
    });
    svg.appendChild(mg);

    // series lines + end dots
    var sg = svgEl('g', { 'aria-hidden': 'true' });
    series.forEach(function (s) {
      if (s.pts.length > 1) {
        var d = s.pts
          .map(function (p, i) {
            return (i ? 'L' : 'M') + X(p.x).toFixed(1) + ' ' + Y(p.y).toFixed(1);
          })
          .join(' ');
        sg.appendChild(svgEl('path', { d: d, class: 'series-line ' + s.cls }));
      }
      var last = s.pts[s.pts.length - 1];
      sg.appendChild(svgEl('circle', { cx: X(last.x), cy: Y(last.y), r: 4, class: 'series-dot ' + s.cls }));
    });
    svg.appendChild(sg);

    if (endLabels.length) {
      var lg = svgEl('g', { 'aria-hidden': 'true' });
      endLabels.forEach(function (l) {
        var x = X(l.p.x) + 8;
        var anchor = 'start';
        if (x + textW(l.text) > W) {
          x = X(l.p.x) - 8;
          anchor = 'end';
        }
        lg.appendChild(svgEl('text', { x: x, y: l.y, class: 'end-label', 'text-anchor': anchor, 'dominant-baseline': 'middle', text: l.text }));
      });
      svg.appendChild(lg);
    }

    // hover layer: crosshair snaps to nearest x
    var xs = [];
    series.forEach(function (s) {
      s.pts.forEach(function (p) {
        if (xs.indexOf(p.x) < 0) xs.push(p.x);
      });
    });
    xs.sort(function (a, b) {
      return a - b;
    });
    var hover = svgEl('g', { class: 'hover-layer', 'aria-hidden': 'true' });
    var cross = svgEl('line', { x1: 0, x2: 0, y1: m.t, y2: m.t + ph, class: 'crosshair' });
    hover.appendChild(cross);
    var hoverDots = series.map(function (s) {
      var c = svgEl('circle', { r: 4, class: 'series-dot ' + s.cls });
      hover.appendChild(c);
      return c;
    });
    hover.style.display = 'none';
    svg.appendChild(hover);
    var hit = svgEl('rect', { x: m.l, y: m.t, width: Math.max(1, pw), height: ph, class: 'hit-area' });
    svg.appendChild(hit);

    var idx = xs.length - 1;
    var valueAt = function (s, x) {
      for (var i = 0; i < s.pts.length; i++) if (s.pts[i].x === x) return s.pts[i];
      return null;
    };
    var showAt = function (i, cx, cy) {
      if (!xs.length) return;
      idx = Math.max(0, Math.min(xs.length - 1, i));
      var x = xs[idx];
      cross.setAttribute('x1', X(x));
      cross.setAttribute('x2', X(x));
      series.forEach(function (s, k) {
        var p = valueAt(s, x);
        if (p) {
          hoverDots[k].setAttribute('cx', X(p.x));
          hoverDots[k].setAttribute('cy', Y(p.y));
          hoverDots[k].style.display = '';
        } else hoverDots[k].style.display = 'none';
      });
      hover.style.display = '';
      var rows = series.map(function (s) {
        var p = valueAt(s, x);
        return { key: 'line ' + s.cls, label: s.label, value: p ? valFmt(p.y) : NA };
      });
      if (opts.tipExtra) rows = rows.concat(opts.tipExtra(x) || []);
      var title = opts.tipTitle ? opts.tipTitle(x) : String(x);
      if (cx === undefined) {
        var r = svg.getBoundingClientRect();
        var scale = r.width / W || 1;
        cx = r.left + X(x) * scale;
        cy = r.top + m.t * scale;
      }
      showTip(title, rows, cx, cy);
    };
    var nearest = function (clientX) {
      var r = svg.getBoundingClientRect();
      var scale = r.width / W || 1;
      var px = (clientX - r.left) / scale;
      var best = 0;
      var bd = Infinity;
      xs.forEach(function (x, i) {
        var dd = Math.abs(X(x) - px);
        if (dd < bd) {
          bd = dd;
          best = i;
        }
      });
      return best;
    };
    var hideAll = function () {
      hover.style.display = 'none';
      hideTip();
    };
    hit.addEventListener('pointermove', function (ev) {
      showAt(nearest(ev.clientX), ev.clientX, ev.clientY);
    });
    hit.addEventListener('pointerdown', function (ev) {
      showAt(nearest(ev.clientX), ev.clientX, ev.clientY);
    });
    hit.addEventListener('pointerleave', hideAll);
    svg.addEventListener('focus', function () {
      showAt(idx);
    });
    svg.addEventListener('blur', hideAll);
    svg.addEventListener('keydown', function (ev) {
      if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
        ev.preventDefault();
        showAt(idx + (ev.key === 'ArrowLeft' ? -1 : 1));
      } else if (ev.key === 'Escape') hideAll();
    });

    host.appendChild(svg);
  }

  /** Horizontal bar list: rows [{label, value, sub?, cls?, tipRows?}] */
  function barList(rows, opts) {
    opts = opts || {};
    var max = Math.max.apply(
      null,
      [0].concat(
        rows.map(function (r) {
          return isNum(r.value) ? r.value : 0;
        })
      )
    );
    return el(
      'div',
      { class: 'bar-list', role: 'list', 'aria-label': opts.ariaLabel || null },
      rows.map(function (r) {
        var frac = max > 0 && isNum(r.value) ? r.value / max : 0;
        var bar = el('span', { class: 'bar ' + (r.cls || 's1') });
        bar.style.width = 'calc((100% - 6.5em) * ' + frac.toFixed(4) + ')';
        if (frac > 0) bar.style.minWidth = '2px';
        else bar.classList.add('zero');
        var valText = isNum(r.value) ? fmtInt(r.value) : NA;
        var track = el('span', { class: 'bar-track' }, bar, el('span', { class: 'bar-value num' }, valText, r.sub ? el('span', { class: 'muted', text: ' ' + r.sub }) : null));
        var row = el('div', { class: 'bar-row', role: 'listitem' }, el('span', { class: 'bar-label', text: r.label }), track);
        hoverTip(row, r.label, r.tipRows || [{ label: opts.unit || 'count', value: valText }]);
        return row;
      })
    );
  }

  // ===================================================================== render
  function sectionBody(id, builder, snap) {
    var body = $(id);
    if (!body) return;
    clear(body);
    try {
      builder(body, snap);
    } catch (e) {
      clear(body);
      body.appendChild(empty('This section failed to render (unexpected data shape).'));
      if (window.console) console.error(id, e);
    }
  }

  function render(snap) {
    charts = [];
    hideTip();
    var status = obj(snap.status);

    // ribbon
    var ribbon = $('sample-ribbon');
    ribbon.hidden = snap.sample !== true;
    $('sample-note').textContent = snap.sample === true && snap.sample_note ? String(snap.sample_note) : '';
    document.body.classList.toggle('is-sample', snap.sample === true);

    // header badges
    var modeBadge = $('mode-badge');
    var isPaper = status.paper === true || String(status.mode || '').toLowerCase() === 'paper';
    var isLive = status.paper === false || String(status.mode || '').toLowerCase() === 'live';
    clear(modeBadge);
    modeBadge.className = 'badge ' + (isPaper ? 'info' : isLive ? 'critical' : 'neutral');
    append(modeBadge, [
      el('span', { class: 'badge-icon', 'aria-hidden': 'true', text: isLive && !isPaper ? '!' : '●' }),
      el('span', { text: isPaper ? 'PAPER' : isLive ? 'LIVE' : 'mode ' + str(status.mode) }),
    ]);
    var vb = $('variant-badge');
    vb.hidden = !snap.variant;
    vb.textContent = snap.variant ? 'variant ' + snap.variant : '';

    renderAlertBanners(snap);
    sectionBody('status-body', renderStatus, snap);
    sectionBody('account-body', renderAccount, snap);
    sectionBody('positions-body', renderPositions, snap);
    sectionBody('prereg-body', renderPrereg, snap);
    sectionBody('shadow-body', renderShadow, snap);
    sectionBody('funnel-body', renderFunnel, snap);
    sectionBody('events-body', renderEvents, snap);
    sectionBody('closed-body', renderClosed, snap);
    sectionBody('orders-body', renderOrders, snap);
    sectionBody('monitoring-body', renderMonitoring, snap);

    var fm = $('footer-meta');
    clear(fm);
    append(fm, [
      'Schema v' + str(snap.schema_version),
      ' · push reason ' + str(snap.push_reason),
      ' · generated ' + fmtET(snap.generated_at),
      ' · times in America/New_York (ET)',
      clockSynced ? ' · clock: Cloudflare server time' : ' · clock: this computer (server time unavailable)',
    ]);

    drawCharts();
    tick();
  }

  function renderAlertBanners(snap) {
    var box = $('alert-banners');
    clear(box);
    var status = obj(snap.status);
    var ks = obj(status.kill_switch);
    if (ks.active === true) {
      box.appendChild(banner('critical', 'Kill switch ACTIVE.', 'Reason: ' + str(ks.reason_code) + (ks.tripped_at ? ' · tripped ' + fmtET(ks.tripped_at) : '') + '. No new entries.'));
    }
    if (status.circuit_breaker_open === true) {
      box.appendChild(banner('serious', 'Circuit breaker OPEN.', 'Broker calls are being held back.'));
    }
    var unprot = arr(snap.positions).filter(function (p) {
      return isObj(p) && String(p.protection || '').toLowerCase() === 'unprotected';
    });
    if (unprot.length) {
      box.appendChild(
        banner(
          'warning',
          unprot.length + ' position' + (unprot.length > 1 ? 's' : '') + ' unprotected:',
          unprot
            .map(function (p) {
              return str(p.symbol);
            })
            .join(', ') + ' (no live OCO bracket).'
        )
      );
    }
    var impl = obj(obj(snap.prereg).implementation);
    if (impl.halt === true) {
      box.appendChild(banner('warning', 'Pre-registered implementation HALT.', arr(impl.reasons).join(', ') || ''));
    }
  }

  // --------------------------------------------------------------- 1. status
  function renderStatus(body, snap) {
    var s = obj(snap.status);
    var mk = obj(s.market);
    var ks = obj(s.kill_switch);
    var lease = obj(s.lease);
    var pw = obj(s.poll_window);
    var dash = obj(snap.dashboard);
    var gen = parseTs(snap.generated_at);
    var hb = parseTs(s.last_heartbeat);

    // bot alive?
    var alive;
    if (s.running === false) alive = badge('neutral', 'Session ended', '■');
    else if (!hb) alive = badge('neutral', 'Unknown (no heartbeat)', '?');
    else if (gen && nowMs() - gen.getTime() > STALE_MS) alive = badge('warning', 'Unknown - snapshot stale');
    else if (gen && gen.getTime() - hb.getTime() > HEARTBEAT_LATE_MS) alive = badge('critical', 'Heartbeat late');
    else alive = badge('good', s.running === true ? 'Alive, running' : 'Alive');

    var ksVal = ks.active === true ? badge('critical', 'ACTIVE') : ks.active === false ? badge('good', 'Off') : badge('neutral', NA, '?');
    var cbVal = s.circuit_breaker_open === true ? badge('critical', 'OPEN') : s.circuit_breaker_open === false ? badge('good', 'Closed') : badge('neutral', NA, '?');

    var mktVal;
    var openNow = marketOpenNow(mk);
    if (openNow === true) mktVal = badge('good', 'Open (regular hours)');
    else if (openNow === false && mk.extended_hours === true && gen && nowMs() - gen.getTime() < STALE_MS) mktVal = badge('info', 'Extended hours');
    else if (openNow === false) mktVal = badge('neutral', 'Closed', '○');
    else if (mk.regular_hours === true) mktVal = badge('good', 'Open (regular hours)');
    else if (mk.extended_hours === true) mktVal = badge('info', 'Extended hours');
    else if (mk.regular_hours === false) mktVal = badge('neutral', 'Closed', '○');
    else mktVal = badge('neutral', NA, '?');

    var skew = dash.clock_skew_s;
    var skewWarn = isNum(dash.clock_warn_s) ? dash.clock_warn_s : 2;
    var daemonClockVal = isNum(skew)
      ? el('span', null, (skew >= 0 ? '+' : MINUS) + Math.abs(skew).toFixed(1) + ' s vs Cloudflare ', Math.abs(skew) > skewWarn ? badge('warning', 'off') : badge('good', 'in sync'))
      : el('span', { class: 'muted', text: 'not measured yet' });
    var pageClockVal = clockSynced
      ? el('span', null, 'Cloudflare server time', Math.abs(clockOffsetMs) > 2000 ? el('span', { class: 'muted' }, ' (your computer is ' + relText(Math.abs(clockOffsetMs)).replace(/ ago$/, '') + (clockOffsetMs > 0 ? ' behind' : ' ahead') + ', corrected)') : null)
      : badge('warning', 'computer clock (no server time)');

    // The daemon renews the lease every control poll (~1 min, TTL 3 min) but
    // pushes a snapshot only every few minutes, so the copy in the snapshot
    // routinely "expires" between pushes. Judge it at snapshot time; liveness
    // itself comes from the heartbeat / staleness checks above.
    var leaseExp = parseTs(lease.expires_at);
    var leaseVal = NA;
    if (leaseExp) {
      var leaseNote;
      var expiredAtSnap = gen ? leaseExp.getTime() < gen.getTime() : leaseExp.getTime() < nowMs();
      if (expiredAtSnap) {
        leaseNote = el('span', { class: 'neg' }, '(expired at snapshot time, ', relSpan(lease.expires_at), ')');
      } else if (leaseExp.getTime() >= nowMs()) {
        leaseNote = el('span', { class: 'muted' }, '(', relSpan(lease.expires_at), ')');
      } else if (gen && nowMs() - gen.getTime() < STALE_MS && s.running !== false) {
        leaseNote = el('span', { class: 'muted', text: '(valid at snapshot time; the daemon renews it every minute between snapshots)' });
      } else {
        leaseNote = el('span', { class: 'muted' }, '(passed ', relSpan(lease.expires_at), '; snapshot is old)');
      }
      leaseVal = el('span', null, fmtET(leaseExp, 'auto'), ' ', leaseNote);
    }

    var pushFail = isNum(dash.consecutive_failures) && dash.consecutive_failures > 0;

    body.appendChild(
      el(
        'div',
        { class: 'kv-groups' },
        kvGroup('Bot', [
          kv('State', alive),
          kv('Heartbeat', timeWithRel(s.last_heartbeat), s.heartbeat_detail ? el('span', { class: 'muted', text: ' (' + s.heartbeat_detail + ')' }) : null),
          kv('Running', s.running === true ? 'yes' : s.running === false ? 'no (session ended cleanly)' : NA),
          kv('Started', timeWithRel(s.started_at)),
          kv('Holder', el('code', { text: str(s.holder) })),
          kv('Version', el('code', { text: str(s.version) })),
          kv('Mode', str(s.mode) + (s.paper === true && String(s.mode).toLowerCase() !== 'paper' ? ' (paper)' : s.paper === false ? ' (LIVE money)' : '')),
        ]),
        kvGroup('Safety', [
          kv('Kill switch', ksVal, ks.active === true ? el('span', { class: 'muted' }, ' ' + str(ks.reason_code) + (ks.tripped_at ? ' · ' + fmtET(ks.tripped_at) : '')) : null),
          kv('Circuit breaker', cbVal),
          kv('Lease holder', el('code', { text: str(lease.holder) })),
          kv('Lease expires', leaseVal),
        ]),
        kvGroup('Market', [
          kv('Market', mktVal),
          kv('Trading day', mk.trading_day === true ? 'yes' : mk.trading_day === false ? 'no' : NA),
          kv('Session', mk.session_open || mk.session_close ? fmtET(mk.session_open) + ' – ' + fmtET(mk.session_close) : NA),
          kv('Next open', mk.next_open ? el('span', null, fmtET(mk.next_open), ' ', el('span', { class: 'muted' }, '(', relSpan(mk.next_open), ')')) : NA),
          kv('Poll window', pw.start || pw.end ? str(pw.start) + '–' + str(pw.end) + ' ET ' : NA, pw.active === true ? badge('good', 'active') : pw.active === false ? badge('neutral', 'inactive', '○') : null),
        ]),
        kvGroup('Pushes', [
          kv('Snapshot generated', timeWithRel(snap.generated_at)),
          kv('Push reason', str(snap.push_reason)),
          kv('Push interval', isNum(s.dashboard_push_interval_s) ? Math.round(s.dashboard_push_interval_s / 60) + ' min' : NA),
          kv('Last state push', timeWithRel(s.last_state_push)),
          kv('Last daily report', s.last_daily_report ? fmtDay(String(s.last_daily_report)) : NA),
          kv('Dashboard push OK', timeWithRel(dash.last_push_ok), pushFail ? badge('warning', dash.consecutive_failures + ' failed') : null),
          kv('Daemon clock', daemonClockVal),
          kv('Page clock', pageClockVal),
        ])
      )
    );
  }

  // -------------------------------------------------------------- 2. account
  function renderAccount(body, snap) {
    var a = obj(snap.account);
    if (!isObj(snap.account) || a.available === false) {
      body.appendChild(empty('Account data unavailable in this snapshot.'));
      return;
    }
    var tiles = el(
      'div',
      { class: 'tiles' },
      tile('Equity', fmtMoney(a.equity), [a.as_of ? 'as of ' + fmtET(a.as_of, 'auto') : null].filter(Boolean), { hero: true }),
      tile('Day P&L', fmtMoney(a.day_pnl, true), [delta(fmtPct(a.day_pnl_pct, true), a.day_pnl), isNum(a.last_equity) ? 'vs prior close ' + fmtMoney(a.last_equity) : null].filter(Boolean)),
      tile('Total P&L', fmtMoney(a.total_pnl, true), [delta(fmtPct(a.total_pnl_pct, true), a.total_pnl), a.start_date ? 'since ' + fmtDay(a.start_date) + (isNum(a.start_equity) ? ' (' + fmtMoney(a.start_equity, false, 0) + ')' : '') : null].filter(Boolean)),
      tile('Cash', fmtMoney(a.cash)),
      tile('Buying power', fmtMoney(a.buying_power)),
      tile('Drawdown', fmtPct(a.drawdown_pct, false), [isNum(a.high_water) ? 'vs high water ' + fmtMoney(a.high_water) : null].filter(Boolean), { tone: isNum(a.drawdown_pct) && a.drawdown_pct < 0 ? 'neg' : '' })
    );
    body.appendChild(tiles);

    var charts2 = el('div', { class: 'chart-pair' });
    body.appendChild(charts2);

    // equity curve
    var hist = arr(a.equity_history).filter(function (h) {
      return isObj(h) && isNum(h.last);
    });
    var eqFig = el('figure', { class: 'fig' }, el('figcaption', null, el('span', { class: 'fig-title', text: 'Equity, end of day' }), el('span', { class: 'fig-sub', text: hist.length ? fmtDay(hist[0].day) + ' – ' + fmtDay(hist[hist.length - 1].day) + ' (trading days)' : '' })));
    charts2.appendChild(eqFig);
    if (!hist.length) {
      eqFig.appendChild(empty('No equity history yet.'));
    } else {
      var pts = hist.map(function (h, i) {
        return { x: i, y: h.last };
      });
      eqFig.appendChild(
        chartHost(function (host, w) {
          var nTicks = Math.max(2, Math.min(hist.length, Math.floor((w - 60) / 90)));
          var tickIdx = [];
          for (var k = 0; k < nTicks; k++) {
            var ii = Math.round((k * (hist.length - 1)) / Math.max(1, nTicks - 1));
            if (tickIdx.indexOf(ii) < 0) tickIdx.push(ii);
          }
          lineChart(host, w, {
            series: [{ label: 'Equity', short: '', cls: 's1', pts: pts }],
            xMin: 0,
            xMax: Math.max(1, hist.length - 1),
            xTickValues: tickIdx,
            xTickFmt: function (i) {
              return hist[i] ? fmtDay(hist[i].day) : '';
            },
            yFmt: function (v, step) {
              if (Math.abs(v) < 10000) return fmtMoney(v, false, 0);
              var dp = Math.max(0, Math.min(2, -Math.floor(Math.log10(step / 1000) + 1e-9)));
              return '$' + nf(dp).format(v / 1000) + 'K';
            },
            valFmt: function (v) {
              return fmtMoney(v);
            },
            refs: isNum(a.start_equity) ? [{ y: a.start_equity, label: 'start ' + fmtMoney(a.start_equity, false, 0) }] : [],
            endLabels: true,
            tipTitle: function (i) {
              return hist[i] ? fmtDay(hist[i].day) : '';
            },
            tipExtra: function (i) {
              var h = hist[i];
              if (!h) return [];
              return [
                { label: 'day change', value: isNum(h.start) ? fmtMoney(h.last - h.start, true) : NA },
                { label: 'high water', value: fmtMoney(h.high_water) },
              ];
            },
            ariaLabel: 'Equity curve, ' + hist.length + ' trading days, latest ' + fmtMoney(pts[pts.length - 1].y) + '. Use arrow keys to step through days.',
          });
        })
      );
      eqFig.appendChild(
        tableView(
          [{ label: 'Day' }, { label: 'Start', num: true }, { label: 'End', num: true }, { label: 'Day change', num: true }, { label: 'High water', num: true }],
          hist.map(function (h) {
            return [fmtDay(h.day), fmtMoney(h.start), fmtMoney(h.last), isNum(h.start) ? num(fmtMoney(h.last - h.start, true), toneOf(h.last - h.start)) : NA, fmtMoney(h.high_water)];
          })
        )
      );
    }

    // vs SPY by trade number
    var vs = obj(a.vs_spy);
    var vpts = arr(vs.points).filter(function (p) {
      return isObj(p) && isNum(p.n);
    });
    var spyFig = el('figure', { class: 'fig' }, el('figcaption', null, el('span', { class: 'fig-title', text: 'Cumulative return vs SPY, by closed trade' }), el('span', { class: 'fig-sub', text: vs.basis ? String(vs.basis) : '' })));
    charts2.appendChild(spyFig);
    if (!vpts.length) {
      spyFig.appendChild(empty('No closed trades scored yet.'));
    } else {
      vpts.sort(function (p, q) {
        return p.n - q.n;
      });
      var mkSeries = function (key) {
        var out = [{ x: 0, y: 0 }];
        vpts.forEach(function (p) {
          if (isNum(p[key])) out.push({ x: p.n, y: p[key] });
        });
        return out;
      };
      var sdefs = [
        { label: 'Bot (raw)', short: 'Raw', cls: 's1', pts: mkSeries('cum_raw_bps') },
        { label: 'SPY', short: 'SPY', cls: 's2', pts: mkSeries('cum_spy_bps') },
        { label: 'Excess (raw - SPY)', short: 'Excess', cls: 's3', pts: mkSeries('cum_excess_bps') },
      ];
      spyFig.appendChild(
        legend(
          sdefs.map(function (s) {
            return { key: 'line ' + s.cls, label: s.label };
          })
        )
      );
      var byN = {};
      vpts.forEach(function (p) {
        byN[p.n] = p;
      });
      var maxN = vpts[vpts.length - 1].n;
      spyFig.appendChild(
        chartHost(function (host, w) {
          lineChart(host, w, {
            series: sdefs,
            xMin: 0,
            xMax: Math.max(1, maxN),
            integerX: true,
            xTickFmt: function (v) {
              return '#' + v;
            },
            yFmt: function (v) {
              return fmtNum(v, 0, true);
            },
            valFmt: function (v) {
              return fmtBps(v, true, 0);
            },
            includeZero: true,
            endLabels: true,
            tipTitle: function (n) {
              var p = byN[n];
              return n === 0 ? 'Start' : 'Trade #' + n + (p ? ' · ' + str(p.symbol) + ' · exit ' + fmtET(p.exit_time) : '');
            },
            ariaLabel: 'Cumulative raw, SPY and excess return in basis points by trade number, ' + vpts.length + ' trades.',
          });
        })
      );
      spyFig.appendChild(el('p', { class: 'axis-note', text: 'y: cumulative bps · x: closed trade number' }));
      spyFig.appendChild(
        tableView(
          [{ label: '#', num: true }, { label: 'Symbol' }, { label: 'Exit' }, { label: 'Cum raw', num: true }, { label: 'Cum SPY', num: true }, { label: 'Cum excess', num: true }],
          vpts.map(function (p) {
            return [String(p.n), str(p.symbol), fmtET(p.exit_time), fmtBps(p.cum_raw_bps, true, 0), fmtBps(p.cum_spy_bps, true, 0), num(fmtBps(p.cum_excess_bps, true, 0), toneOf(p.cum_excess_bps))];
          })
        )
      );
    }
  }

  // ------------------------------------------------------------ 3. positions
  function protectionBadge(p) {
    var v = String(p || '').toLowerCase();
    if (v === 'protected') return badge('good', 'protected');
    if (v === 'unprotected') return badge('warning', 'UNPROTECTED');
    return badge('neutral', p ? String(p) : NA, '?');
  }
  function renderPositions(body, snap) {
    var ps = arr(snap.positions).filter(isObj);
    if (!ps.length) {
      body.appendChild(empty('No open positions.'));
      return;
    }
    var cols = [
      { label: 'Symbol' },
      { label: 'Qty', num: true },
      { label: 'Entry', num: true },
      { label: 'Entered' },
      { label: 'TP / SL', num: true },
      { label: 'Current', num: true },
      { label: 'Unrealized', num: true },
      { label: 'Protection' },
      { label: 'Held / left', num: true },
      { label: 'Time exit' },
    ];
    var rows = ps.map(function (p) {
      var unreal = el('span', { class: 'stack-num' }, num(fmtPct(p.unrealized_pct, true), toneOf(p.unrealized_pct)), el('span', { class: 'muted num', text: fmtMoney(p.unrealized_pnl, true) }));
      return {
        cls: String(p.protection || '').toLowerCase() === 'unprotected' ? 'row-warn' : null,
        cells: [
          el('strong', { text: str(p.symbol) }),
          fmtQty(p.qty),
          fmtMoney(p.entry_price),
          timeWithRel(p.entry_time),
          fmtMoney(p.tp_price) + ' / ' + fmtMoney(p.sl_price),
          el('span', { class: 'stack-num' }, fmtMoney(p.current_price), isNum(p.market_value) ? el('span', { class: 'muted', text: 'mv ' + fmtMoney(p.market_value, false, 0) }) : null),
          unreal,
          el('span', null, protectionBadge(p.protection), p.status && p.status !== 'open' ? el('span', { class: 'muted', text: ' ' + p.status }) : null),
          (isNum(p.days_held) ? String(p.days_held) : NA) + ' / ' + (isNum(p.days_left) ? String(p.days_left) : NA),
          p.time_exit_at ? el('span', null, fmtET(p.time_exit_at), el('span', { class: 'muted' }, ' (', relSpan(p.time_exit_at), ')')) : p.planned_exit_date ? fmtDay(p.planned_exit_date) : NA,
        ],
      };
    });
    body.appendChild(table(cols, rows, { stack: true }));
  }

  // --------------------------------------------------------------- 4. prereg
  var DECISION_TONES = { continue: 'info', stopped: 'critical', passed: 'good', pass: 'good', no_pass: 'serious', stop: 'critical' };
  function decisionBadge(d) {
    if (d === null || d === undefined || d === '') return badge('neutral', NA, '?');
    var k = String(d).toLowerCase();
    var tone = DECISION_TONES[k] || 'neutral';
    var icon = tone === 'info' ? '▶' : undefined;
    return badge(tone, k.replace(/_/g, ' '), icon);
  }
  function renderPrereg(body, snap) {
    var p = obj(snap.prereg);
    if (!isObj(snap.prereg) || p.available === false) {
      body.appendChild(empty('Pre-registered tracker unavailable in this snapshot.'));
      return;
    }
    var target = isNum(p.target_n) && p.target_n > 0 ? p.target_n : 200;
    var n = isNum(p.n_scored) ? p.n_scored : 0;
    var looks = arr(p.looks)
      .filter(function (l) {
        return isObj(l) && isNum(l.n);
      })
      .sort(function (a, b) {
        return a.n - b.n;
      });

    // header row: status + progress
    body.appendChild(
      el(
        'div',
        { class: 'prereg-head' },
        decisionBadge(p.status),
        p.stop_reason ? el('span', { class: 'muted', text: 'reason: ' + p.stop_reason }) : null,
        p.stopped_at !== null && p.stopped_at !== undefined ? el('span', { class: 'muted', text: 'stopped at N=' + p.stopped_at }) : null,
        p.passed === true ? badge('good', 'passed') : p.passed === false ? badge('serious', 'not passed') : null,
        p.cache_only === true ? chip('cache only', 'subtle') : null
      )
    );

    // progress meter with look markers
    var frac = Math.max(0, Math.min(1, n / target));
    var fill = el('div', { class: 'meter-fill' });
    fill.style.width = (frac * 100).toFixed(2) + '%';
    var meter = el('div', { class: 'meter', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': String(target), 'aria-valuenow': String(n), 'aria-label': 'Scored trades ' + n + ' of ' + target }, fill);
    var tickRow = el('div', { class: 'meter-ticks', 'aria-hidden': 'true' });
    looks.forEach(function (l) {
      var pos = Math.max(0, Math.min(100, (l.n / target) * 100));
      var t = el('span', { class: 'meter-tick' + (l.n <= n ? ' passed' : '') });
      t.style.left = pos + '%';
      meter.appendChild(t);
      var lab = el('span', { class: 'meter-tick-label', text: String(l.n) });
      lab.style.left = pos + '%';
      tickRow.appendChild(lab);
    });
    body.appendChild(
      el(
        'div',
        { class: 'progress' },
        el('div', { class: 'progress-label' }, el('span', null, el('strong', { class: 'num', text: fmtInt(n) }), ' of ', fmtInt(target), ' scored'), el('span', { class: 'muted', text: 'looks at N = ' + (looks.map(function (l) { return l.n; }).join(', ') || NA) })),
        meter,
        tickRow
      )
    );

    // stats tiles
    body.appendChild(
      el(
        'div',
        { class: 'tiles compact' },
        tile('Mean excess', fmtBps(p.mean_bps), [], { tone: toneOf(p.mean_bps) }),
        tile('SD', fmtBps(p.sd_bps, false)),
        tile('t', fmtNum(p.t, 2, true)),
        tile('Next look', isNum(p.next_look) ? 'N=' + p.next_look : NA, [isNum(p.next_boundary_bps) ? 'boundary ' + fmtBps(p.next_boundary_bps) : null].filter(Boolean)),
        tile('Closed / pending', fmtInt(p.n_closed) + ' / ' + fmtInt(p.pending_data), ['awaiting data: ' + fmtInt(p.pending_data)])
      )
    );

    // cumulative mean chart
    var cm = arr(p.cum_mean_bps)
      .filter(function (c) {
        return isObj(c) && isNum(c.n) && isNum(c.mean_bps);
      })
      .sort(function (a, b) {
        return a.n - b.n;
      });
    var fig = el('figure', { class: 'fig' }, el('figcaption', null, el('span', { class: 'fig-title', text: 'Cumulative mean excess vs N, with stop boundaries' }), el('span', { class: 'fig-sub', text: 'Boundary markers sit at each pre-registered look.' })));
    body.appendChild(fig);
    if (!cm.length && !looks.length) {
      fig.appendChild(empty('No scored trades yet.'));
    } else {
      var toggle = el('button', { type: 'button', class: 'btn small', 'aria-pressed': ui.preregFull ? 'true' : 'false', text: ui.preregFull ? 'Zoom to current' : 'Show full horizon (N=' + target + ')' });
      toggle.addEventListener('click', function () {
        ui.preregFull = !ui.preregFull;
        if (lastGood) render(lastGood);
      });
      fig.appendChild(
        el(
          'div',
          { class: 'fig-tools' },
          legend([
            { key: 'line s1', label: 'Cumulative mean' },
            { key: 'diamond', label: 'Stop boundary at look' },
          ]),
          toggle
        )
      );
      var lastN = cm.length ? cm[cm.length - 1].n : 0;
      var nextLook = isNum(p.next_look) ? p.next_look : looks.length ? looks[0].n : target;
      var xMax = ui.preregFull ? target : Math.max(lastN, nextLook);
      var marks = looks
        .filter(function (l) {
          return isNum(l.boundary_bps);
        })
        .map(function (l) {
          return { x: l.n, y: l.boundary_bps, label: 'N=' + l.n + ': ' + fmtBps(l.boundary_bps, true, 0), labelled: l.n === nextLook };
        });
      var byN = {};
      cm.forEach(function (c) {
        byN[c.n] = c;
      });
      var lookByN = {};
      looks.forEach(function (l) {
        lookByN[l.n] = l;
      });
      fig.appendChild(
        chartHost(function (host, w) {
          lineChart(host, w, {
            series: [{ label: 'Cumulative mean', short: 'mean', cls: 's1', pts: cm.map(function (c) { return { x: c.n, y: c.mean_bps }; }) }],
            xMin: 0,
            xMax: Math.max(1, xMax),
            integerX: true,
            xTickFmt: String,
            yFmt: function (v) {
              return fmtNum(v, 0, true);
            },
            valFmt: function (v) {
              return fmtBps(v, true, 1);
            },
            includeZero: true,
            refs: [],
            marks: marks,
            endLabels: true,
            tipTitle: function (x) {
              return 'N=' + x;
            },
            tipExtra: function (x) {
              var l = lookByN[x];
              return l ? [{ label: 'stop boundary', value: fmtBps(l.boundary_bps, true, 1) }] : [];
            },
            ariaLabel: 'Cumulative mean excess return in bps by trade count N, ' + cm.length + ' points, with stop boundaries at the looks.',
          });
        })
      );
      fig.appendChild(el('p', { class: 'axis-note', text: 'y: cumulative mean excess (bps) · x: scored trades N · darker rule = zero' }));
      fig.appendChild(
        tableView(
          [{ label: 'N', num: true }, { label: 'Cumulative mean', num: true }, { label: 'Boundary at look', num: true }],
          (function () {
            var ns = [];
            cm.forEach(function (c) {
              if (ns.indexOf(c.n) < 0) ns.push(c.n);
            });
            looks.forEach(function (l) {
              if (ns.indexOf(l.n) < 0) ns.push(l.n);
            });
            ns.sort(function (a, b) {
              return a - b;
            });
            return ns.map(function (k) {
              return [String(k), byN[k] ? fmtBps(byN[k].mean_bps, true) : '', lookByN[k] ? fmtBps(lookByN[k].boundary_bps, true) : ''];
            });
          })()
        )
      );
    }

    // implementation metrics
    var im = obj(p.implementation);
    var fillOk = isNum(im.fill_rate) && isNum(im.min_fill_rate) ? im.fill_rate >= im.min_fill_rate : null;
    var sfOk = isNum(im.median_shortfall_bps) && isNum(im.max_median_shortfall_bps) ? im.median_shortfall_bps <= im.max_median_shortfall_bps : null;
    // The checks only count from min_trades on (pre-registered). Before that a
    // value past its limit is a note, not a breach.
    var okBadge = function (ok) {
      if (ok === true) return badge('good', 'ok');
      if (ok !== false) return null;
      return im.active === false ? badge('neutral', 'past limit, not counted yet', '○') : badge('critical', 'breach');
    };
    body.appendChild(
      kvGroup('Implementation checks', [
        kv('Fill rate', fmtPct(im.fill_rate, false, 0) + ' (min ' + fmtPct(im.min_fill_rate, false, 0) + ') ', okBadge(fillOk)),
        kv('Signals filled', fmtInt(p.signals_filled) + ' of ' + fmtInt(p.signals_eligible) + ' eligible'),
        kv('Median shortfall', fmtBps(im.median_shortfall_bps) + ' (max ' + fmtBps(im.max_median_shortfall_bps, false) + ', n=' + fmtInt(p.n_shortfall) + ') ', okBadge(sfOk)),
        kv('Active', im.active === true ? badge('good', 'active') : im.active === false ? badge('neutral', 'inactive until ' + fmtInt(im.min_trades) + ' trades (now ' + fmtInt(im.n_trades) + ')', '○') : NA),
        kv('Halt', im.halt === true ? badge('critical', 'HALT') : im.halt === false ? badge('good', 'no') : NA, arr(im.reasons).length ? el('span', { class: 'chips' }, arr(im.reasons).map(function (r) { return chip(String(r), 'warn'); })) : null),
      ])
    );

    if (arr(p.summary).length) {
      body.appendChild(el('details', { class: 'summary-block' }, el('summary', { text: 'Tracker summary' + (p.doc ? ' (' + p.doc + ')' : '') }), el('pre', { text: arr(p.summary).map(String).join('\n') })));
    }
  }

  // --------------------------------------------------------------- 5. shadow
  function fmtExitMix(mix) {
    if (!isObj(mix)) return NA;
    var keys = Object.keys(mix);
    if (!keys.length) return NA;
    var order = ['tp', 'sl', 'time'];
    keys.sort(function (a, b) {
      var ia = order.indexOf(a);
      var ib = order.indexOf(b);
      return (ia < 0 ? 9 : ia) - (ib < 0 ? 9 : ib);
    });
    return keys
      .map(function (k) {
        return k + ' ' + str(mix[k]);
      })
      .join(' · ');
  }
  function renderShadow(body, snap) {
    var sh = obj(snap.shadow);
    if (!isObj(snap.shadow) || sh.available === false) {
      body.appendChild(empty('Shadow variants unavailable in this snapshot.'));
      return;
    }
    body.appendChild(
      el(
        'p',
        { class: 'note' },
        'Variants replay A’s fills with their own exits. A closed: ',
        el('strong', { class: 'num', text: fmtInt(sh.n_a_closed) }),
        ' · scored: ',
        el('strong', { class: 'num', text: fmtInt(sh.n_scored) }),
        ' · awaiting data: ',
        el('strong', { class: 'num', text: fmtInt(sh.pending) }),
        ' · A open: ',
        el('strong', { class: 'num', text: fmtInt(sh.a_open) })
      )
    );
    var vars = arr(sh.variants).filter(isObj);
    if (!vars.length) body.appendChild(empty('No shadow variants configured.'));
    else {
      // metrics as rows, variants as columns: stays narrow for 2-3 variants
      var cols = [{ label: 'Metric' }, { label: 'A actual', num: true }].concat(
        vars.map(function (v) {
          return { label: 'Variant ' + str(v.variant), num: true };
        })
      );
      var dash = el('span', { class: 'muted', text: '–' });
      var row = function (label, aCell, fn) {
        return [label, aCell === null ? dash.cloneNode(true) : aCell].concat(vars.map(fn));
      };
      var rows = [
        row('Exits', el('span', { class: 'muted', text: 'live fills' }), function (v) {
          return isNum(v.take_profit) || isNum(v.stop_loss) ? el('span', { class: 'stack-num' }, el('span', { text: 'TP ' + fmtPct(v.take_profit, true, 0) }), el('span', { text: 'SL ' + fmtPct(v.stop_loss, true, 0) })) : NA;
        }),
        row('n', fmtInt(sh.n_scored), function (v) {
          return fmtInt(v.n);
        }),
        row('Mean', num(fmtBps(sh.a_mean_bps, true, 0), toneOf(sh.a_mean_bps)), function (v) {
          return num(fmtBps(v.mean_bps, true, 0), toneOf(v.mean_bps));
        }),
        row('Median', null, function (v) {
          return fmtBps(v.median_bps, true, 0);
        }),
        row('Hit rate', null, function (v) {
          return fmtPct(v.hit_rate, false, 0);
        }),
        row('Exit mix', null, function (v) {
          var t = fmtExitMix(v.exit_mix);
          return t === NA ? t : el('span', { class: 'stack-num' }, t.split(' · ').map(function (x) { return el('span', { text: x }); }));
        }),
        row('Paired vs A', el('span', { class: 'muted', text: 'reference' }), function (v) {
          return el('span', { class: 'stack-num' }, num(fmtBps(v.paired_mean_bps, true, 0), toneOf(v.paired_mean_bps)), el('span', { class: 'muted num', text: 'sd ' + fmtNum(v.paired_sd_bps, 0) + ', n=' + fmtInt(v.paired_n) }));
        }),
        row('Paired t', null, function (v) {
          return fmtNum(v.paired_t, 2, true);
        }),
        row('Decision', null, function (v) {
          return decisionBadge(v.paired_decision);
        }),
        row('Next look (N)', null, function (v) {
          var seq = obj(v.sequential);
          var parts = [];
          if (isNum(v.paired_next_look)) parts.push('paired ' + v.paired_next_look);
          if (isNum(seq.next_look)) parts.push('own ' + seq.next_look);
          if (seq.stopped_at !== null && seq.stopped_at !== undefined) parts.push('stopped at ' + seq.stopped_at);
          if (seq.passed === true) parts.push('passed');
          if (seq.passed === false) parts.push('not passed');
          return parts.length ? el('span', { class: 'stack-num' }, parts.map(function (t) { return el('span', { text: t }); })) : NA;
        }),
      ];
      body.appendChild(table(cols, rows, { cls: 'tbl-metrics' }));
    }

    // calibration
    var c = obj(sh.calibration);
    if (isObj(sh.calibration)) {
      var biasOk = isNum(c.bias_bps) && isNum(c.max_bias_bps) ? Math.abs(c.bias_bps) <= c.max_bias_bps : null;
      var few = isNum(c.n) && isNum(c.min_trades) && c.n < c.min_trades;
      body.appendChild(
        el(
          'div',
          { class: 'calib' + (c.unreliable === true ? ' calib-bad' : '') },
          el('h3', null, 'Shadow calibration (A replay vs A actual) ', c.unreliable === true ? badge('warning', 'UNRELIABLE') : few ? badge('neutral', 'not judged yet', '○') : c.unreliable === false ? badge('good', 'reliable') : null),
          el(
            'dl',
            { class: 'kv-list' },
            kv('Trades compared', fmtInt(c.n) + (few ? ' (judged from ' + fmtInt(c.min_trades) + ')' : '')),
            kv('Exit reason match', fmtPct(c.reason_match, false, 0)),
            kv('Mean |d|', fmtBps(c.mean_abs_bps, false)),
            kv('Bias', fmtBps(c.bias_bps) + ' (limit ±' + fmtBps(c.max_bias_bps, false, 0) + ') ', biasOk === true ? badge('good', 'within') : biasOk === false ? badge('warning', 'outside') : null)
          )
        )
      );
    }
    if (arr(sh.summary).length) {
      body.appendChild(el('details', { class: 'summary-block' }, el('summary', { text: 'Shadow summary' }), el('pre', { text: arr(sh.summary).map(String).join('\n') })));
    }
  }

  // --------------------------------------------------------------- 6. funnel
  var FUNNEL_STAGES = [
    ['filings_seen', 'Filings seen'],
    ['form4_purchases', 'Form 4 purchases'],
    ['rule_passes', 'Rule passes'],
    ['entries_submitted', 'Entries submitted'],
    ['entries_filled', 'Entries filled'],
  ];
  function renderFunnel(body, snap) {
    var f = obj(snap.funnel);
    var t = obj(f.today);
    var wrap = el('div', { class: 'funnel-grid' });
    body.appendChild(wrap);

    var left = el('div', { class: 'funnel-col' }, el('h3', { text: 'Today' + (t.day ? ' · ' + fmtDay(t.day) : '') }));
    wrap.appendChild(left);
    if (!isObj(f.today)) {
      left.appendChild(empty('No funnel data for today.'));
    } else {
      var prev = null;
      left.appendChild(
        barList(
          FUNNEL_STAGES.map(function (s, i) {
            var v = t[s[0]];
            var conv = isNum(v) && isNum(prev) && prev > 0 ? fmtPct(v / prev, false, v / prev < 0.1 ? 1 : 0) : null;
            var row = {
              label: s[1],
              value: v,
              sub: conv ? '(' + conv + ')' : null,
              cls: 'ord' + (i + 1),
              tipRows: [{ label: s[1], value: isNum(v) ? fmtInt(v) : NA }].concat(conv ? [{ label: 'of previous stage', value: conv }] : []),
            };
            prev = v;
            return row;
          }),
          { ariaLabel: 'Today funnel stages' }
        )
      );
      left.appendChild(
        el(
          'p',
          { class: 'note' },
          'Cancelled entries: ',
          el('strong', { class: 'num', text: fmtInt(t.entries_cancelled) }),
          ' · ignored filings: ',
          el('strong', { class: 'num', text: fmtInt(t.filings_ignored) }),
          ' · parse errors: ',
          el('strong', { class: 'num' + (isNum(t.parse_errors) && t.parse_errors > 0 ? ' neg' : ''), text: fmtInt(t.parse_errors) }),
          ' · skipped: ',
          el('strong', { class: 'num', text: fmtInt(t.skipped) })
        )
      );
    }

    var right = el('div', { class: 'funnel-col' }, el('h3', { text: 'Skip reasons today' }));
    wrap.appendChild(right);
    var sr = obj(t.skip_reasons);
    var reasons = Object.keys(sr)
      .filter(function (k) {
        return isNum(sr[k]);
      })
      .sort(function (a, b) {
        return sr[b] - sr[a];
      });
    if (!reasons.length) right.appendChild(empty('No skips recorded today.'));
    else
      right.appendChild(
        barList(
          reasons.map(function (k) {
            return { label: k.replace(/_/g, ' '), value: sr[k], cls: 's1' };
          }),
          { ariaLabel: 'Skip reasons, largest first', unit: 'skipped' }
        )
      );

    // last 7 days table + week totals
    var days = arr(f.days).filter(isObj);
    var wk = obj(f.week);
    var h = el('h3', { text: 'Last 7 days' });
    body.appendChild(h);
    if (!days.length && !isObj(f.week)) {
      body.appendChild(empty('No daily history.'));
      return;
    }
    var cols = [{ label: 'Day' }, { label: 'Seen', num: true }, { label: 'Form 4 buys', num: true }, { label: 'Passes', num: true }, { label: 'Submitted', num: true }, { label: 'Filled', num: true }, { label: 'Cancelled', num: true }, { label: 'Parse err', num: true }, { label: 'Top skip' }];
    var topSkip = function (d) {
      var s = obj(d.skip_reasons);
      var ks = Object.keys(s).filter(function (k) {
        return isNum(s[k]);
      });
      if (!ks.length) return el('span', { class: 'muted', text: '–' });
      ks.sort(function (a, b) {
        return s[b] - s[a];
      });
      return ks[0].replace(/_/g, ' ') + ' ' + fmtInt(s[ks[0]]);
    };
    var mkRow = function (d, label) {
      return [label, fmtInt(d.filings_seen), fmtInt(d.form4_purchases), fmtInt(d.rule_passes), fmtInt(d.entries_submitted), fmtInt(d.entries_filled), fmtInt(d.entries_cancelled), fmtInt(d.parse_errors), topSkip(d)];
    };
    var rows = days
      .slice()
      .sort(function (a, b) {
        return String(b.day).localeCompare(String(a.day));
      })
      .map(function (d) {
        return { cls: d.day && d.day === t.day ? 'row-today' : null, cells: mkRow(d, fmtDay(d.day)) };
      });
    body.appendChild(table(cols, rows, { foot: isObj(f.week) ? [{ cls: 'row-total', cells: mkRow(wk, 'Week (' + str(wk.day) + ')') }] : null }));
  }

  // --------------------------------------------------------------- 7. events
  // ------------------------------------------------------- data quality
  function fmtLag(s) {
    if (!isNum(s)) return NA;
    return Math.abs(s) < 120 ? Math.round(s) + ' s' : (s / 60).toFixed(1) + ' min';
  }
  function lagText(st) {
    st = obj(st);
    if (!isNum(st.n) || st.n === 0) return NA;
    return 'median ' + fmtLag(st.median_s) + ' · p90 ' + fmtLag(st.p90_s) + ' · max ' + fmtLag(st.max_s) + ' (n=' + fmtInt(st.n) + ')';
  }
  function fmtBps(v) {
    return isNum(v) ? (v >= 0 ? '+' : MINUS) + Math.abs(v).toFixed(1) + ' bps' : NA;
  }
  function renderMonitoring(body, snap) {
    var m = obj(snap.monitoring);
    if (m.available !== true) {
      body.appendChild(empty('No data-quality numbers in this snapshot (daemon not updated yet).'));
      return;
    }
    var lat = obj(m.latency_today);
    var windowS = isNum(lat.entry_window_s) ? lat.entry_window_s : 600;
    var late = isNum(lat.late_window) ? lat.late_window : null;
    var detectP90 = obj(lat.detect_window).p90_s;
    var detectTone = isNum(detectP90) ? (detectP90 > windowS / 2 ? badge('warning', 'slow') : badge('good', 'ok')) : null;
    var fa = obj(m.fill_audit);
    var edge = fa.entry_edge_median_bps;
    var edgeTone = isNum(edge) ? (edge > 15 ? badge('warning', 'paper flatters') : badge('good', 'realistic')) : null;
    body.appendChild(
      el('div', { class: 'kv-groups' }, [
        kvGroup('Detection latency today (entry window, from EDGAR acceptance)', [
          kv('Filings in window', isNum(lat.n_window) ? fmtInt(lat.n_window) : NA),
          kv('Seen in feed', lagText(lat.detect_window), detectTone),
          kv('XML parsed', lagText(lat.fetch_window)),
          kv('Too late to trade', late === null ? NA : fmtInt(late) + ' (> ' + Math.round(windowS / 60) + ' min)', late ? badge('warning', 'late') : null),
          kv('Order submitted', lagText(lat.submit)),
          kv('EDGAR feed lag', lagText(lat.feed_lag)),
        ]),
        kvGroup('Paper fills vs SIP (last ' + str(m.report_days) + ' days)', [
          kv('Entries filled', isNum(fa.entries_filled) ? fmtInt(fa.entries_filled) : NA),
          kv('Paper edge vs SIP ask', isNum(edge) ? fmtBps(edge) + ' median · ' + fmtBps(fa.entry_edge_mean_bps) + ' mean' : NA, edgeTone),
          kv('Fill vs SIP ask at submit', fmtBps(fa.entry_shortfall_median_bps)),
          kv('Fills below SIP low', isNum(fa.fills_below_sip_low) ? fmtInt(fa.fills_below_sip_low) : NA, fa.fills_below_sip_low ? badge('warning', 'unrealistic') : null),
          kv('Unfilled entries', isNum(fa.entries_unfilled) ? fmtInt(fa.entries_unfilled) + (isNum(fa.unfilled_touched) ? ' (' + fmtInt(fa.unfilled_touched) + ' where SIP traded through the limit)' : '') : NA),
          kv('Exits: paper edge vs SIP bid', isNum(fa.exits) && fa.exits ? fmtBps(fa.exit_edge_median_bps) + ' median (n=' + fmtInt(fa.exits) + ')' : NA),
        ]),
      ])
    );
    var cov = arr(m.coverage).filter(isObj).slice().reverse();
    body.appendChild(el('h3', { text: 'Missed-filing audit (SEC daily index vs what the daemon saw)' }));
    if (!cov.length) {
      body.appendChild(empty('No day audited yet: the audit runs the next morning, outside market hours.'));
      return;
    }
    body.appendChild(
      table(
        [
          { label: 'Day' },
          { label: 'Form 4s', num: true },
          { label: 'Missed', num: true },
          { label: 'Missed in window', num: true },
          { label: 'Qualifying missed' },
          { label: 'Late in window', num: true },
          { label: 'Status' },
        ],
        cov.map(function (c) {
          var w = obj(c.window);
          var inWin = ['not_purchase', 'purchase', 'qualifying'].reduce(function (a, k) {
            return a + (isNum(w[k]) ? w[k] : 0);
          }, 0);
          var q = arr(c.missed_qualifying).filter(isObj);
          var qCell = q.length
            ? el('span', null, badge('warning', String(q.length)), ' ', q.map(function (x) { return str(x.ticker) + ' ' + fmtET(x.accepted_at, 'auto'); }).join(', '))
            : isNum(w.qualifying) ? '0' : NA;
          return [
            fmtDay(c.day),
            isNum(c.index_form4) ? fmtInt(c.index_form4) : NA,
            isNum(c.missing) ? fmtInt(c.missing) : NA,
            c.status === 'done' ? fmtInt(inWin) : NA,
            qCell,
            isNum(c.late_window) ? fmtInt(c.late_window) + (isNum(c.seen_window) ? ' / ' + fmtInt(c.seen_window) : '') : NA,
            c.status === 'done' ? badge('good', 'done') : c.status === 'pending' ? badge('info', 'running') : badge('warning', str(c.status)),
          ];
        }),
        { stack: true }
      )
    );
  }

  function renderEvents(body, snap) {
    var evs = arr(snap.events).filter(isObj);
    if (!evs.length) {
      body.appendChild(empty('No recent filings evaluated.'));
      return;
    }
    var ts = function (e) {
      var d = parseTs(e.accepted_at) || parseTs(e.decided_at);
      return d ? d.getTime() : -Infinity;
    };
    evs = evs.slice().sort(function (a, b) {
      return ts(b) - ts(a);
    });
    var list = el('ol', { class: 'event-list' });
    evs.slice(0, 100).forEach(function (e) {
      var accepted = e.accepted === true;
      var decision = accepted ? badge('good', 'accepted' + (e.status ? ' · ' + e.status : '')) : e.accepted === false ? badge('neutral', e.status ? String(e.status) : 'rejected', '–') : badge('neutral', str(e.status), '?');
      list.appendChild(
        el(
          'li',
          { class: 'event' + (accepted ? ' event-accepted' : '') },
          el(
            'div',
            { class: 'event-main' },
            el('span', { class: 'event-time num', title: e.accepted_at ? String(e.accepted_at) : null, text: fmtET(e.accepted_at || e.decided_at, 'auto') }),
            el('strong', { class: 'event-ticker', text: str(e.ticker) }),
            el('span', { class: 'chips' }, arr(e.roles).map(function (r) { return chip(String(r)); })),
            el('span', { class: 'event-value num', text: fmtK(e.value) })
          ),
          el(
            'div',
            { class: 'event-sub' },
            el('span', { class: 'event-owner', text: str(e.owner) }),
            decision,
            arr(e.reasons).length ? el('span', { class: 'chips' }, arr(e.reasons).map(function (r) { return chip(String(r).replace(/_/g, ' '), 'reason'); })) : null,
            isNum(e.cluster) && e.cluster > 1 ? chip('cluster ' + e.cluster, 'subtle') : null
          )
        )
      );
    });
    body.appendChild(list);
    body.appendChild(el('p', { class: 'axis-note', text: 'Time = EDGAR acceptance (ET). Value = purchase size.' }));
  }

  // --------------------------------------------------------------- 8. closed
  var EXIT_LABELS = { tp: ['good', 'take profit', '▲'], sl: ['critical', 'stop loss', '▼'], time: ['neutral', 'time exit', '◷'] };
  function renderClosed(body, snap) {
    var ts = arr(snap.closed_trades).filter(isObj);
    if (!ts.length) {
      body.appendChild(empty('No closed trades yet.'));
      return;
    }
    var cols = [{ label: 'Symbol' }, { label: 'Entry' }, { label: 'Exit' }, { label: 'Reason' }, { label: 'Return', num: true }, { label: 'Excess', num: true }, { label: 'P&L', num: true }];
    var rows = ts.map(function (t) {
      var ex = EXIT_LABELS[String(t.exit_reason || '').toLowerCase()];
      return [
        el('span', { class: 'stack-num left' }, el('strong', { text: str(t.symbol) }), isNum(t.qty) ? el('span', { class: 'muted', text: fmtQty(t.qty) + ' sh' }) : null),
        el('span', { class: 'stack-num left' }, fmtMoney(t.entry_price), el('span', { class: 'muted', text: fmtET(t.entry_time) })),
        el('span', { class: 'stack-num left' }, fmtMoney(t.exit_price), el('span', { class: 'muted', text: fmtET(t.exit_time) })),
        ex ? badge(ex[0], ex[1], ex[2]) : badge('neutral', str(t.exit_reason), '?'),
        num(fmtPct(t.return_pct, true), toneOf(t.return_pct)),
        num(fmtBps(t.excess_bps, true, 0), toneOf(t.excess_bps)),
        num(fmtMoney(t.realized_pnl, true), toneOf(t.realized_pnl)),
      ];
    });
    body.appendChild(table(cols, rows, { stack: true }));
  }

  // --------------------------------------------------------- 9. orders/alerts
  var SEVERITY = {
    min: 'neutral',
    low: 'neutral',
    info: 'info',
    default: 'info',
    warning: 'warning',
    warn: 'warning',
    high: 'serious',
    error: 'serious',
    urgent: 'critical',
    max: 'critical',
    critical: 'critical',
  };
  function renderOrders(body, snap) {
    var grid = el('div', { class: 'orders-grid' });
    body.appendChild(grid);
    var left = el('div', null, el('h3', { text: 'Open orders' }));
    var right = el('div', null, el('h3', { text: 'Recent alerts' }));
    grid.appendChild(left);
    grid.appendChild(right);

    var os = arr(snap.open_orders).filter(isObj);
    if (!os.length) left.appendChild(empty('No open orders.'));
    else {
      var cols = [{ label: 'Symbol' }, { label: 'Side / purpose' }, { label: 'Qty', num: true }, { label: 'Limit', num: true }, { label: 'Status' }, { label: 'Submitted' }, { label: 'Client id' }];
      left.appendChild(
        table(
          cols,
          os.map(function (o) {
            return [
              el('strong', { text: str(o.symbol) }),
              str(o.side) + (o.purpose ? ' · ' + o.purpose : ''),
              el('span', { class: 'stack-num' }, fmtQty(o.qty), isNum(o.filled_qty) && o.filled_qty > 0 ? el('span', { class: 'muted', text: 'filled ' + fmtQty(o.filled_qty) }) : null),
              fmtMoney(o.limit_price),
              str(o.status),
              timeWithRel(o.submitted_at || o.created_at),
              el('code', { class: 'small', text: str(o.client_order_id) }),
            ];
          }),
          { stack: true }
        )
      );
    }

    var al = arr(snap.alerts).filter(isObj);
    if (!al.length) right.appendChild(empty('No recent alerts.'));
    else {
      var ats = function (a) {
        var d = parseTs(a.ts);
        return d ? d.getTime() : -Infinity;
      };
      al = al.slice().sort(function (a, b) {
        return ats(b) - ats(a);
      });
      right.appendChild(
        el(
          'ol',
          { class: 'alert-list' },
          al.slice(0, 50).map(function (a) {
            var sev = String(a.severity || '').toLowerCase();
            var tone = SEVERITY[sev] || 'neutral';
            return el(
              'li',
              { class: 'alert-item sev-' + tone },
              el('span', { class: 'alert-time num', title: a.ts ? String(a.ts) : null, text: fmtET(a.ts, 'auto') }),
              badge(tone, sev || NA),
              el('span', { class: 'alert-title', text: str(a.title) }),
              arr(a.tags).length ? el('span', { class: 'chips' }, arr(a.tags).map(function (t) { return chip(String(t), 'subtle'); })) : null
            );
          })
        )
      );
    }
  }

  // ============================================================ age + banners
  function tick() {
    var now = nowMs();
    document.querySelectorAll('.rel[data-ts]').forEach(function (n) {
      var d = new Date(n.dataset.ts);
      if (!isNaN(d.getTime())) n.textContent = relText(now - d.getTime());
    });

    var ageEl = $('data-age');
    var genEl = $('generated-at');
    var staleBox = $('stale-banner');
    clear(staleBox);
    if (!lastGood) return;
    var gen = parseTs(lastGood.generated_at);
    if (!gen) {
      ageEl.textContent = NA;
      ageEl.className = 'age-value';
      genEl.textContent = 'generated_at missing';
      return;
    }
    var age = now - gen.getTime();
    ageEl.textContent = age < -60000 ? 'in future' : relText(Math.max(0, age)).replace(/ ago$/, '');
    genEl.textContent = (age < -60000 ? 'clock skew? ' : '') + 'generated ' + fmtET(gen, 'auto') + (lastGoodAt ? ' · fetched ' + relText(now - lastGoodAt.getTime()) : '');
    var stale = age > STALE_MS;
    ageEl.className = 'age-value ' + (stale ? 'age-stale' : 'age-fresh');

    if (stale) {
      var status = obj(lastGood.status);
      var mk = obj(status.market);
      var openNow = marketOpenNow(mk);
      var marketHours = openNow === null ? mk.regular_hours === true : openNow;
      var ended = status.running === false ? ' The last session ended cleanly (session ended).' : '';
      if (marketHours) {
        staleBox.appendChild(banner('warning', 'Snapshot is ' + relText(age).replace(/ ago$/, '') + ' old during market hours.', 'The daemon or its dashboard push may be down - check GitHub Actions / the VPS.' + ended));
      } else {
        staleBox.appendChild(banner('info', 'Snapshot is ' + relText(age).replace(/ ago$/, '') + ' old (outside regular hours).', 'The daemon runs ~06:00-20:15 ET on trading days.' + ended));
      }
    }
  }

  // ================================================================== fetching
  function sourceUrl() {
    var h = location.hostname;
    if (h === 'localhost' || h === '127.0.0.1') {
      var src = new URLSearchParams(location.search).get('src');
      if (src && src.indexOf('://') < 0 && src.indexOf('//') !== 0 && src.indexOf('\\') < 0 && !/^[a-z][a-z0-9+.-]*:/i.test(src)) return src;
    }
    return API_URL;
  }

  function setFetchBanner(node) {
    var box = $('fetch-banner');
    clear(box);
    if (node) box.appendChild(node);
  }
  function setRefreshState(text) {
    $('refresh-state').textContent = text;
  }
  function setAllEmpty(text) {
    ['status-body', 'account-body', 'positions-body', 'prereg-body', 'shadow-body', 'funnel-body', 'events-body', 'closed-body', 'orders-body', 'monitoring-body'].forEach(function (id) {
      var b = $(id);
      if (!b) return;
      clear(b);
      b.appendChild(empty(text));
    });
  }

  function schedule() {
    clearTimeout(refreshTimer);
    refreshTimer = null;
    if (document.hidden) return;
    refreshTimer = setTimeout(function () {
      load();
    }, REFRESH_MS);
  }

  /** Take the central clock from X-Server-Time (Cloudflare, ms). The offset
   * is measured against the midpoint of the request; a slow round trip
   * (> 10 s) is ignored so a stalled fetch cannot skew the page clock. */
  function syncClock(res, t0, t1) {
    var st = Number(res && res.headers && res.headers.get('x-server-time'));
    if (!isFinite(st) || st <= 0 || t1 - t0 > 10000) return;
    clockOffsetMs = st - (t0 + t1) / 2;
    clockSynced = true;
  }

  function load() {
    if (inflight) return;
    inflight = true;
    document.body.classList.add('loading');
    $('refresh-btn').disabled = true;
    setRefreshState('Refreshing...');
    var url = sourceUrl();
    var t0 = Date.now();
    fetch(url, { cache: 'no-store', credentials: 'same-origin', redirect: 'manual', headers: { Accept: 'application/json' } })
      .then(function (res) {
        syncClock(res, t0, Date.now());
        if (res.type === 'opaqueredirect' || res.status === 401) return { kind: 'auth' };
        if (res.status === 403) return { kind: 'forbidden' };
        if (res.status === 404) return { kind: 'missing' };
        if (!res.ok) return { kind: 'http', status: res.status };
        var ct = res.headers.get('content-type') || '';
        if (ct.indexOf('json') < 0 && ct.indexOf('text/html') >= 0) return { kind: 'auth' };
        return res.text().then(function (txt) {
          var data;
          try {
            data = JSON.parse(txt);
          } catch (e) {
            return { kind: 'parse' };
          }
          if (!isObj(data)) return { kind: 'parse' };
          return { kind: 'ok', data: data };
        });
      })
      .catch(function () {
        return { kind: 'network' };
      })
      .then(function (r) {
        var keepNote = lastGood ? ' Showing the last good snapshot.' : '';
        if (r.kind === 'ok') {
          lastGood = r.data;
          lastGoodAt = nowDate();
          if (r.data.schema_version !== 1) setFetchBanner(banner('warning', 'Unexpected schema_version ' + str(r.data.schema_version) + '.', 'This page understands version 1; rendering best effort.'));
          else setFetchBanner(null);
          try {
            render(r.data);
          } catch (e) {
            setFetchBanner(banner('critical', 'Render failed.', String((e && e.message) || e)));
            if (window.console) console.error(e);
          }
          setRefreshState('Updated ' + etTime.format(nowDate()) + ' ET');
        } else if (r.kind === 'auth') {
          setFetchBanner(banner('critical', 'Not signed in - reload to log in via Cloudflare Access.', keepNote));
          if (!lastGood) setAllEmpty('Not signed in.');
          setRefreshState('Not signed in');
        } else if (r.kind === 'forbidden') {
          setFetchBanner(banner('critical', 'Access denied (403).', 'Your Cloudflare Access identity is not allowed.' + keepNote));
          if (!lastGood) setAllEmpty('Access denied.');
          setRefreshState('Access denied');
        } else if (r.kind === 'missing') {
          setFetchBanner(banner('info', 'No snapshot has been pushed yet.', 'The daemon publishes one every few minutes while it runs.' + keepNote));
          if (!lastGood) setAllEmpty('No snapshot yet.');
          setRefreshState('No snapshot');
        } else {
          var msg = r.kind === 'http' ? 'Server error (HTTP ' + r.status + ').' : r.kind === 'parse' ? 'Snapshot is not valid JSON.' : 'Network error - could not reach the dashboard API.';
          setFetchBanner(banner('critical', msg, keepNote || 'Will retry automatically.'));
          if (!lastGood) setAllEmpty('Could not load data.');
          setRefreshState('Refresh failed ' + etTime.format(nowDate()) + ' ET');
        }
        tick();
      })
      .then(function () {
        inflight = false;
        document.body.classList.remove('loading');
        $('refresh-btn').disabled = false;
        schedule();
      });
  }

  // ===================================================================== boot
  function boot() {
    $('refresh-btn').addEventListener('click', function () {
      load();
    });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) {
        clearTimeout(refreshTimer);
        refreshTimer = null;
        hideTip();
      } else load();
    });
    var rt = null;
    var lastW = window.innerWidth;
    window.addEventListener('resize', function () {
      if (window.innerWidth === lastW) return;
      lastW = window.innerWidth;
      clearTimeout(rt);
      rt = setTimeout(function () {
        hideTip();
        drawCharts();
      }, 150);
    });
    document.querySelectorAll('details.card').forEach(function (d) {
      d.addEventListener('toggle', function () {
        if (d.open) drawCharts();
      });
    });
    window.addEventListener('scroll', hideTip, { passive: true });
    setInterval(tick, TICK_MS);
    load();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
