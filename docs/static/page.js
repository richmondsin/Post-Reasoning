/* Post-Reasoning project page: the hero animation, the charts and the small interactions. No dependencies. */
(function () {
  'use strict';
  var D = window.PR_DATA;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var h = function (tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var f2 = function (x) { return x.toFixed(2); };
  var sgn = function (x) { return (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(2); };

  /* ------------------------------------------------------------------ tooltip */
  var tip = $('#tip');
  function showTip(html, ev) {
    tip.innerHTML = html; tip.classList.add('on'); moveTip(ev);
  }
  function moveTip(ev) {
    var x = ev.clientX + 14, y = ev.clientY + 14, w = tip.offsetWidth, hh = tip.offsetHeight;
    if (x + w > window.innerWidth - 8) x = ev.clientX - w - 14;
    if (y + hh > window.innerHeight - 8) y = ev.clientY - hh - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  function hideTip() { tip.classList.remove('on'); }
  function bindTip(el, fn) {
    el.addEventListener('mouseenter', function (e) { showTip(fn(), e); });
    el.addEventListener('mousemove', moveTip);
    el.addEventListener('mouseleave', hideTip);
  }

  /* ------------------------------------------------------------------ hero animation */
  (function film() {
    var R = 'rsn', A = 'ans', M = 'mk', J = 'jst';
    var cot = ['<think>', '45', 'minutes', 'is', '45/60', '=', '0.75', 'hours.', 'Speed', '=', 'distance', '/', 'time', '=',
      '60', '/', '0.75', '=', '80.', 'Check:', '80', '×', '0.75', '=', '60.', '</think>'].map(function (t) { return [t, R]; })
      .concat([['Answer:', A], ['80', A]]);
    var dir = [['Answer:', A], ['80', A]];
    var post = [['Answer:', A], ['80', A], ['Explanation:', M]].concat(['45', 'minutes', 'is', '0.75', 'hours,', 'so', 'the',
      'speed', 'is', '60', '/', '0.75', '=', '80', 'km/h.'].map(function (t) { return [t, J]; }));
    var LANES = [
      { lab: 'Think first', sub: 'reasoning before the answer', toks: cot },
      { lab: 'Direct', sub: 'the answer only', toks: dir },
      { lab: 'Post-Reasoning', sub: 'the answer, then the justification', toks: post, ours: true }
    ];
    var CH = [
      { name: 'Think first', cap: 'Thinking first: 26 reasoning tokens come before the answer, and the user waits for all of them.', focus: 0 },
      { name: 'Direct', cap: 'Direct answering: the answer comes at once, but nothing helps the model work it out.', focus: 1 },
      { name: 'Post-Reasoning', cap: 'Post-Reasoning: the answer comes first, and the model must justify it afterwards.', focus: 2 },
      { name: 'Stop at the marker', cap: 'Stop decoding at “Explanation:” and the better answer costs what a direct answer costs.', focus: -1 }
    ];
    var TICK = 125, HOLD = [1900, 2300, 1900, 3200];
    var lanesEl = $('#lanes'), capEl = $('#film-cap'), chEl = $('#film-ch'), playBtn = $('#film-play');
    if (!lanesEl) return;

    var L = LANES.map(function (ln) {
      var row = h('div', 'lane' + (ln.ours ? ' ours' : ''));
      row.appendChild(h('div', 'lane-lab', '<b>' + ln.lab + '</b><span>' + ln.sub + '</span>'));
      var mid = h('div', 'lane-mid'), stream = h('div', 'stream'), cells = h('div', 'cells');
      var toks = ln.toks.map(function (t) {
        var s = h('span', 't'); s.textContent = t[0]; stream.appendChild(s);
        var c = h('i'); cells.appendChild(c);
        return { s: s, c: c, type: t[1] };
      });
      mid.appendChild(stream); mid.appendChild(cells); row.appendChild(mid);
      var stat = h('div', 'lane-stat', '<b>0</b><span>tokens before<br>the answer</span>');
      row.appendChild(stat); lanesEl.appendChild(row);
      var before = 0; while (ln.toks[before][1] !== A) before++;
      return { row: row, toks: toks, stat: stat, statB: stat.querySelector('b'), before: before };
    });

    var chBtns = CH.map(function (c, i) {
      var b = h('button', '', '<i></i><span>0' + (i + 1) + '</span>' + c.name);
      b.addEventListener('click', function () { go(i, true); });
      chEl.appendChild(b); return b;
    });

    function dur(i) {
      var n = i === 3 ? Math.max.apply(null, L.map(function (l) { return l.toks.length; })) : L[CH[i].focus].toks.length;
      return n * TICK + HOLD[i];
    }

    // state of one lane: how many tokens are shown, and whether the justification is cut
    function paint(li, n, cut, dim) {
      var l = L[li];
      l.row.classList.toggle('dim', !!dim);
      var markAt = -1;
      l.toks.forEach(function (t, k) {
        if (t.type === M) markAt = k;
        var on = k < n, off = cut && markAt >= 0 && k > markAt && n > markAt;
        t.s.className = 't ' + t.type + (on || off ? ' on' : '') + (off ? ' off' : '');
        t.c.className = off ? 'off' : (on ? t.type : '');
      });
      var shown = Math.min(n, l.before);
      var done = n > l.before;
      l.statB.textContent = shown;
      l.stat.classList.toggle('wait', !done && n > 0 ? false : !done);
      l.statB.style.color = l.before > 0 && shown > 0 ? 'var(--tuned)' : (done ? 'var(--ok)' : '');
    }

    var ch = 0, t = 0, last = 0, paused = reduce, visible = true;
    function render() {
      var c = CH[ch], n = Math.floor(t / TICK) + 1;
      if (ch === 3) {
        L.forEach(function (l, i) {
          var lim = i === 2 ? 3 : l.toks.length; // the post lane stops at the marker
          paint(i, Math.min(n, lim), i === 2, false);
        });
      } else {
        L.forEach(function (l, i) {
          if (i < c.focus) paint(i, l.toks.length, false, true);
          else if (i === c.focus) paint(i, Math.min(n, l.toks.length), false, false);
          else paint(i, 0, false, true);
        });
      }
      chBtns.forEach(function (b, i) {
        b.classList.toggle('on', i === ch);
        b.querySelector('i').style.transform = 'scaleX(' + (i < ch ? 1 : i === ch ? Math.min(1, t / dur(i)) : 0) + ')';
      });
    }
    function setCap() {
      capEl.textContent = CH[ch].cap; capEl.classList.remove('in'); void capEl.offsetWidth; capEl.classList.add('in');
    }
    function go(i, user) {
      ch = i; t = 0; setCap(); render();
      if (user && paused && !reduce) { /* stay paused but show the start */ }
    }
    function setPlay() {
      playBtn.innerHTML = paused
        ? '<svg viewBox="0 0 24 24"><path d="M8 5l11 7-11 7z"/></svg>'
        : '<svg viewBox="0 0 24 24"><path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z"/></svg>';
      playBtn.setAttribute('aria-label', paused ? 'Play' : 'Pause');
    }
    playBtn.addEventListener('click', function () {
      paused = !paused; setPlay();
      if (!paused && t >= dur(ch)) go((ch + 1) % CH.length);
    });
    function loop(now) {
      var dt = last ? Math.min(now - last, 100) : 0; last = now;
      if (!paused && visible) {
        t += dt;
        if (t >= dur(ch)) go((ch + 1) % CH.length); else render();
      }
      requestAnimationFrame(loop);
    }
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (es) { visible = es[0].isIntersecting; }, { threshold: 0.15 }).observe($('#film'));
    }
    setPlay();
    if (reduce) { ch = 3; t = dur(3); setCap(); render(); }
    else { go(0); requestAnimationFrame(loop); }
  })();

  /* ------------------------------------------------------------------ nav highlight and reveal */
  (function () {
    var links = $$('.topnav nav a');
    var map = {}; links.forEach(function (a) { map[a.getAttribute('href').slice(1)] = a; });
    if (!('IntersectionObserver' in window)) { $$('[data-rv]').forEach(function (e) { e.classList.add('seen'); }); return; }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting) { links.forEach(function (a) { a.classList.remove('on'); }); if (map[e.target.id]) map[e.target.id].classList.add('on'); }
      });
    }, { rootMargin: '-45% 0px -50% 0px' });
    $$('section[id]').forEach(function (s) { io.observe(s); });
    var rv = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add('seen'); rv.unobserve(e.target); } });
    }, { rootMargin: '0px 0px -8% 0px' });
    $$('[data-rv]').forEach(function (e) { rv.observe(e); });
  })();

  /* ------------------------------------------------------------------ masked loss strip */
  (function () {
    var el = $('#mask'); if (!el) return;
    var groups = [
      ['p', 'prompt x · masked', ['Solve', 'the', 'problem.', '…', 'State', 'the', 'final', 'answer', 'first,', 'then', 'justify.']],
      ['a', 'answer y · masked', ['Answer:', '80']],
      ['j', 'justification c · loss', ['Explanation:', '45', 'minutes', 'is', '0.75', 'hours,', 'so', '60', '/', '0.75', '=', '80', 'km/h.']]
    ];
    groups.forEach(function (g) {
      var grp = h('div', 'grp ' + g[0]), row = h('div', 'grp-t');
      g[2].forEach(function (t) { var s = h('span', 'tk ' + g[0]); s.textContent = t; row.appendChild(s); });
      grp.appendChild(row); grp.appendChild(h('div', 'grp-l', g[1])); el.appendChild(grp);
    });
  })();

  /* ------------------------------------------------------------------ training data composition */
  (function () {
    var el = $('#comp'); if (!el) return;
    var rows = [
      ['Orca Math', 'algebraic logic', 1234, '#c9d2fd'], ['Synthetic Math', 'general math', 1121, '#9aabfb'],
      ['CN K-12', 'intermediate', 668, '#6a84f8'], ['Olympiads', 'multi-step logic', 447, '#2346f5'],
      ['Synthetic AMC', 'competition', 30, '#14289a']
    ];
    var bar = h('div', 'comp-bar'), list = h('div', 'comp-rows');
    rows.forEach(function (r) {
      var seg = h('i'); seg.style.flex = r[2] + ' 0 0'; seg.style.background = r[3];
      seg.style.minWidth = '3px';
      bindTip(seg, function () { return '<b>' + r[0] + '</b><br>' + r[1] + '<div class="r"><span>problems</span>' + r[2].toLocaleString() + '</div>'; });
      bar.appendChild(seg);
      var row = h('div', 'comp-row', '<i class="sw" style="background:' + r[3] + '"></i><span>' + r[0] + ' <em>' + r[1] + '</em></span><span class="n">' +
        r[2].toLocaleString() + '</span><b>' + (r[2] / 35).toFixed(1) + '%</b>');
      list.appendChild(row);
    });
    el.appendChild(bar); el.appendChild(list);
  })();

  /* ------------------------------------------------------------------ dot strips: one row per benchmark, one dot per model */
  function niceStep(span) {
    var raw = span / 6, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
    return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
  }
  function strip(el, models, valFn, tipFn, opt) {
    var B = D.benches, all = [];
    B.forEach(function (b) { models.forEach(function (m) { all.push(valFn(m, b)); }); });
    var lo = Math.min(0, Math.min.apply(null, all)), hi = Math.max(0, Math.max.apply(null, all));
    var step = niceStep(hi - lo);
    lo = Math.floor((lo - step * 0.15) / step) * step; hi = Math.ceil((hi + step * 0.15) / step) * step;
    var X = function (v) { return 100 * (v - lo) / (hi - lo); };
    var ticks = []; for (var t = lo; t <= hi + 1e-9; t += step) ticks.push(Math.round(t * 100) / 100);
    el.innerHTML = '';

    var head = h('div', 's-row s-head'); head.appendChild(h('div'));
    var ax = h('div', 's-axis');
    ticks.forEach(function (t, ti) {
      var i = h('i', (t === 0 ? 'z' : '') + ((ti - ticks.indexOf(0)) % 2 ? ' odd' : ''), (t > 0 ? '+' : t < 0 ? '−' : '') + Math.abs(t)); i.style.left = X(t) + '%'; ax.appendChild(i);
    });
    head.appendChild(ax); head.appendChild(h('div', 's-sum s-sumh', '<span>improve</span><span>mean</span>'));
    el.appendChild(head);

    var rows = [], pos = 0, n = 0;
    B.forEach(function (b) {
      var row = h('div', 's-row'), tr = h('div', 's-track');
      row.appendChild(h('div', 's-lab', b));
      ticks.forEach(function (t) { var g = h('div', 's-grid' + (t === 0 ? ' z' : '')); g.style.left = X(t) + '%'; tr.appendChild(g); });
      var up = 0, sum = 0, dots = [];
      models.forEach(function (m) {
        var v = valFn(m, b); sum += v; n++; if (v > 0) { up++; pos++; }
        var d = h('div', 'sd ' + (v > 0 ? opt.cls : v < 0 ? 'lose' : 'zero'));
        d.dataset.m = m; d.style.left = X(v) + '%';
        bindTip(d, function () { return tipFn(m, b, v); });
        d.addEventListener('mouseenter', function () { focus(m); });
        d.addEventListener('mouseleave', function () { focus(null); });
        tr.appendChild(d); dots.push({ el: d, v: v });
      });
      row.appendChild(tr);
      var mean = sum / models.length;
      row.appendChild(h('div', 's-sum', '<span><b>' + up + '</b>/' + models.length + '</span><span>' + sgn(mean) + '</span>'));
      el.appendChild(row); rows.push({ row: row, tr: tr, dots: dots });
    });
    el.appendChild(h('div', 's-total', '<b>' + pos + ' of ' + n + '</b> model–benchmark pairs improve (' + (100 * pos / n).toFixed(2) + '%).' + (opt.note || '')));

    function focus(m) {
      el.classList.toggle('focus', !!m);
      $$('.sd', el).forEach(function (d) { d.classList.toggle('hl', d.dataset.m === m); });
    }
    // stack dots that would overlap into lanes above and below the centre line
    function layout() {
      rows.forEach(function (r) {
        var w = r.tr.clientWidth || 600, sz = (r.dots[0] && r.dots[0].el.offsetWidth) || 11, D_ = sz + 1, placed = [], maxLane = 0;
        r.dots.slice().sort(function (a, b) { return a.v - b.v; }).forEach(function (d) {
          var x = X(d.v) / 100 * w, lane = 0, k = 0;
          for (; ; k++) {
            lane = k === 0 ? 0 : (k % 2 ? (k + 1) / 2 : -k / 2);
            var clash = placed.some(function (p) { return p.lane === lane && Math.abs(p.x - x) < D_; });
            if (!clash) break;
          }
          placed.push({ x: x, lane: lane }); maxLane = Math.max(maxLane, Math.abs(lane));
          d.el.style.top = 'calc(50% + ' + (lane * sz) + 'px)';
        });
        r.row.style.height = Math.max(40, (2 * maxLane + 1) * sz + 18) + 'px';
      });
    }
    layout();
    el._layout = layout;
  }
  var stripLayouts = function () { $$('.strip').forEach(function (s) { if (s._layout) s._layout(); }); };
  var rsT; window.addEventListener('resize', function () { clearTimeout(rsT); rsT = setTimeout(stripLayouts, 120); });

  // Post-Reason prompting minus Direct, all 13 models
  (function () {
    var el = $('#strip-main'); if (!el) return;
    var M = D.main;
    strip(el, D.open.concat(D.prop),
      function (m, b) { return M[m].post[b] - M[m].direct[b]; },
      function (m, b, v) {
        return '<b>' + m + '</b> · ' + b + '<div class="r"><span>Direct</span>' + f2(M[m].direct[b]) + '</div><div class="r"><span>Post-Reason</span>' +
          f2(M[m].post[b]) + '</div><div class="r"><span>change</span>' + sgn(v) + '</div>';
      }, { cls: 'ours' });
  })();

  // Tuned minus prompting, 10 open models
  (function () {
    var el = $('#strip-tuned'); if (!el) return;
    var M = D.main;
    strip(el, D.open,
      function (m, b) { return M[m].tuned[b] - M[m].post[b]; },
      function (m, b, v) {
        return '<b>' + m + '</b> · ' + b + '<div class="r"><span>Direct</span>' + f2(M[m].direct[b]) + '</div><div class="r"><span>Post-Reason prompting</span>' +
          f2(M[m].post[b]) + '</div><div class="r"><span>Post-Reason tuned</span>' + f2(M[m].tuned[b]) + '</div><div class="r"><span>change</span>' + sgn(v) + '</div>';
      }, { cls: 'tuned' });
  })();

  // With thinking on
  (function () {
    var el = $('#strip-think'), seg = $('#think-seg'); if (!el) return;
    function draw(k) {
      var X = k === 'prop' ? D.thinkProp : D.thinkOpen;
      strip(el, Object.keys(X),
        function (m, b) { return X[m].post[b] - X[m].direct[b]; },
        function (m, b, v) {
          return '<b>' + m + '</b> · ' + b + '<div class="r"><span>Think Direct</span>' + f2(X[m].direct[b]) + '</div><div class="r"><span>Think Post</span>' +
            f2(X[m].post[b]) + '</div><div class="r"><span>change</span>' + sgn(v) + '</div>';
        }, { cls: 'ours' });
    }
    seg.addEventListener('click', function (e) {
      var b = e.target.closest('button'); if (!b) return;
      $$('button', seg).forEach(function (x) { x.classList.toggle('on', x === b); });
      draw(b.dataset.k);
    });
    draw('prop');
  })();

  /* ------------------------------------------------------------------ dumbbells per benchmark */
  (function () {
    var el = $('#dumb'), seg = $('#bench-seg'); if (!el) return;
    var M = D.main, B = D.benches, cur = B[0];
    B.forEach(function (b, i) {
      var btn = h('button', i === 0 ? 'on' : '', b); btn.dataset.k = b; seg.appendChild(btn);
    });
    seg.addEventListener('click', function (e) {
      var b = e.target.closest('button'); if (!b) return;
      $$('button', seg).forEach(function (x) { x.classList.toggle('on', x === b); });
      cur = b.dataset.k; update();
    });

    var rows = {};
    function nice(lo, hi) {
      var span = hi - lo, step = span > 40 ? 10 : span > 16 ? 5 : span > 8 ? 2 : 1;
      return { lo: Math.max(0, Math.floor(lo / step) * step), hi: Math.ceil(hi / step) * step, step: step };
    }
    var axis = h('div', 'd-axis'); axis.appendChild(h('div')); var axisTr = h('div'); axis.appendChild(axisTr); axis.appendChild(h('div'));
    el.appendChild(axis);
    [['Open models', D.open], ['Proprietary models', D.prop]].forEach(function (g) {
      el.appendChild(h('div', 'd-grp', g[0]));
      g[1].forEach(function (m) {
        var row = h('div', 'd-row'), tr = h('div', 'd-track');
        row.appendChild(h('div', 'rl', m));
        var ln = h('div', 'ln'), pb = h('div', 'pt base'), po = h('div', 'pt ours'), pt = M[m].tuned ? h('div', 'pt tuned') : null;
        tr.appendChild(ln); tr.appendChild(pb); if (pt) tr.appendChild(pt); tr.appendChild(po);
        row.appendChild(tr); var val = h('div', 'd-val'); row.appendChild(val);
        el.appendChild(row);
        bindTip(row, function () {
          var d = M[m], s = '<b>' + m + '</b> · ' + cur + '<div class="r"><span>Direct</span>' + f2(d.direct[cur]) + '</div><div class="r"><span>Post-Reason</span>' + f2(d.post[cur]) + '</div>';
          if (d.tuned) s += '<div class="r"><span>Post-Reason tuned</span>' + f2(d.tuned[cur]) + '</div>';
          return s;
        });
        rows[m] = { tr: tr, ln: ln, pb: pb, po: po, pt: pt, val: val };
      });
    });
    function update() {
      var lo = 1e9, hi = -1e9;
      Object.keys(rows).forEach(function (m) {
        var d = M[m];['direct', 'post', 'tuned'].forEach(function (k) { if (d[k]) { lo = Math.min(lo, d[k][cur]); hi = Math.max(hi, d[k][cur]); } });
      });
      var ax = nice(lo - 1, hi + 1), X = function (v) { return (100 * (v - ax.lo) / (ax.hi - ax.lo)) + '%'; };
      axisTr.innerHTML = '';
      var grids = [];
      for (var v = ax.lo; v <= ax.hi + 1e-9; v += ax.step) { var i = h('i', '', v + (v === ax.hi ? '%' : '')); i.style.left = X(v); axisTr.appendChild(i); grids.push(v); }
      Object.keys(rows).forEach(function (m) {
        var r = rows[m], d = M[m], a = d.direct[cur], p = d.post[cur];
        $$('.grid', r.tr).forEach(function (g) { g.remove(); });
        grids.forEach(function (gv) { var g = h('div', 'grid'); g.style.left = X(gv); r.tr.insertBefore(g, r.tr.firstChild); });
        r.ln.style.left = X(Math.min(a, p)); r.ln.style.width = (100 * Math.abs(p - a) / (ax.hi - ax.lo)) + '%';
        r.ln.classList.toggle('up', p > a);
        r.pb.style.left = X(a); r.po.style.left = X(p);
        if (r.pt) r.pt.style.left = X(d.tuned[cur]);
        var dd = p - a;
        r.val.innerHTML = f2(a) + ' → <b>' + f2(p) + '</b> <span class="' + (dd > 0 ? 'pos' : dd < 0 ? 'neg' : '') + '">' + sgn(dd) + '</span>' +
          (d.tuned ? ' · <span style="color:var(--tuned)">' + f2(d.tuned[cur]) + '</span>' : '');
      });
    }
    update();
  })();

  /* ------------------------------------------------------------------ full table */
  (function () {
    var el = $('#full-table'); if (!el) return;
    var M = D.main, B = D.benches;
    var s = '<table class="tbl num full"><thead><tr><th>Model</th><th></th>' + B.map(function (b) { return '<th>' + b + '</th>'; }).join('') + '</tr></thead><tbody>';
    [['Open models', D.open], ['Proprietary models', D.prop]].forEach(function (g) {
      s += '<tr class="grp"><th colspan="' + (B.length + 2) + '">' + g[0] + '</th></tr>';
      g[1].forEach(function (m) {
        var d = M[m], arms = [['Direct', 'direct'], ['Post-Reason', 'post']].concat(d.tuned ? [['Tuned', 'tuned']] : []);
        arms.forEach(function (a, i) {
          s += '<tr>' + (i === 0 ? '<th rowspan="' + arms.length + '">' + m + '</th>' : '') + '<td class="l">' + a[0] + '</td>';
          B.forEach(function (b) {
            var v = d[a[1]][b], ref = a[1] === 'direct' ? null : (a[1] === 'post' ? d.direct[b] : d.post[b]);
            var cls = ref == null ? '' : v > ref ? 'up' : v < ref ? 'dn' : '';
            s += '<td class="' + cls + '">' + f2(v) + '</td>';
          });
          s += '</tr>';
        });
      });
    });
    el.innerHTML = s + '</tbody></table><p style="font-size:12.5px;color:var(--ink-3);margin:10px 0 0">Blue: better than the row above it (Post-Reason vs Direct, tuned vs Post-Reason). Red: worse.</p>';
  })();

  /* ------------------------------------------------------------------ instruction ablation */
  (function () {
    var el = $('#abl'); if (!el) return;
    var rows = [['GPQA', 32.59, 34.53, 35.88], ['MMLU-Pro', 43.54, 44.40, 45.26], ['GSM8K', 20.24, 21.05, 21.76]];
    var MAX = 50;
    rows.forEach(function (r) {
      var g = h('div', 'abl-g', '<span>' + r[0] + '</span>'), bars = h('div', 'abl-bars');
      [['sum', 'Post-Summary', r[1]], ['conf', 'Post-Confidence', r[2]], ['rsn', 'Post-Reason', r[3]]].forEach(function (a) {
        var b = h('div', 'abl-bar ' + a[0], '<div class="tr"><i></i></div><b>' + f2(a[2]) + '</b>');
        b.querySelector('i').style.width = (100 * a[2] / MAX) + '%';
        bindTip(b, function () { return '<b>' + a[1] + '</b> · ' + r[0] + '<div class="r"><span>accuracy</span>' + f2(a[2]) + '%</div>'; });
        bars.appendChild(b);
      });
      g.appendChild(bars); el.appendChild(g);
    });
  })();

  /* ------------------------------------------------------------------ training corpus transfer */
  (function () {
    var el = $('#xfer'); if (!el) return;
    // Table 26 of the paper: tuned on MMLU vs tuned on NuminaMath, ten models
    var T = {
      'BBH': [[41.28, 43.68], [64.74, 65.97], [58.88, 59.27], [65.09, 65.47], [55.63, 55.64], [59.55, 60.42], [59.55, 59.94], [53.16, 53.99], [57.64, 58.47], [68.24, 68.78]],
      'GPQA': [[32.81, 34.16], [50.11, 50.11], [35.28, 34.16], [35.73, 36.40], [37.98, 35.51], [38.88, 40.22], [42.47, 45.17], [43.60, 43.37], [60.00, 60.90], [61.57, 63.60]],
      'MMLU-Pro': [[35.67, 36.80], [52.83, 53.13], [43.37, 44.57], [50.77, 51.27], [47.07, 47.97], [53.33, 53.60], [54.13, 54.53], [45.23, 45.67], [51.20, 51.50], [65.50, 65.53]]
    };
    var MAX = 70;
    Object.keys(T).forEach(function (k) {
      var a = 0, b = 0; T[k].forEach(function (p) { a += p[0]; b += p[1]; }); a /= 10; b /= 10;
      var g = h('div', 'xf-g', '<span>' + k + '</span>');
      [['MMLU', a, ''], ['Numina', b, ' on']].forEach(function (r) {
        var bar = h('div', 'xf-bar' + r[2], '<span>' + r[0] + '</span><div class="tr"><i></i></div><b>' + f2(r[1]) + '</b>');
        bar.querySelector('i').style.width = (100 * r[1] / MAX) + '%';
        g.appendChild(bar);
      });
      el.appendChild(g);
    });
  })();

  /* ------------------------------------------------------------------ tokens to the answer */
  (function () {
    var el = $('#ttok'); if (!el) return;
    function row(name, v, ours) {
      var r = h('div', 'ttok-row' + (ours ? ' ours' : ''), '<span>' + name + '</span><div class="tr"></div><b>' + v.toFixed(1) + '</b>');
      var tr = r.querySelector('.tr'), whole = Math.floor(v), frac = v - whole;
      for (var i = 0; i < whole; i++) tr.appendChild(h('i'));
      if (frac > 0) { var p = h('i', 'part' + (ours ? '' : ' b')); tr.appendChild(p); }
      return r;
    }
    el.appendChild(row('Direct', 10.5, false));
    el.appendChild(row('Post-Reason', 10.9, true));
    el.appendChild(h('div', 'ttok-foot', '<span><b>99.6%</b>answers parsed, at least</span><span><b>0.02&ndash;0.07 s</b>added time to answer</span>'));
  })();

  /* ------------------------------------------------------------------ models table */
  (function () {
    var tb = $('#models-table tbody'); if (!tb) return;
    var rows = [
      ['Qwen3.5', 'Qwen/Qwen3.5-4B', 'richmondsin/Qwen3.5-4B-Post-Reasoning'],
      ['Qwen3.5', 'Qwen/Qwen3.5-9B', 'richmondsin/Qwen3.5-9B-Post-Reasoning'],
      ['Qwen3.5', 'Qwen/Qwen3.5-27B', 'richmondsin/Qwen3.5-27B-Post-Reasoning'],
      ['Llama', 'meta-llama/Llama-3.1-8B-Instruct', 'richmondsin/Llama-3.1-8B-Instruct-Post-Reasoning'],
      ['Llama', 'meta-llama/Llama-3.3-70B-Instruct', 'richmondsin/Llama-3.3-70B-Instruct-Post-Reasoning'],
      ['Gemma-3', 'google/gemma-3-12b-it', 'richmondsin/gemma-3-12b-it-Post-Reasoning'],
      ['Gemma-3', 'google/gemma-3-27b-it', 'richmondsin/gemma-3-27b-it-Post-Reasoning'],
      ['Ministral-3', 'mistralai/Ministral-3-8B-Instruct-2512', 'richmondsin/Ministral-3-8B-Instruct-2512-Post-Reasoning'],
      ['Ministral-3', 'mistralai/Ministral-3-14B-Instruct-2512', 'richmondsin/Ministral-3-14B-Instruct-2512-Post-Reasoning'],
      ['Mistral', 'mistralai/Mistral-Small-24B-Instruct-2501', 'richmondsin/Mistral-Small-24B-Instruct-2501-Post-Reasoning']
    ];
    var a = function (id) { return '<a href="https://huggingface.co/' + id + '" target="_blank" rel="noopener">' + id + '</a>'; };
    tb.innerHTML = rows.map(function (r) { return '<tr><th>' + r[0] + '</th><td>' + a(r[1]) + '</td><td>' + a(r[2]) + '</td></tr>'; }).join('');
  })();

  /* ------------------------------------------------------------------ copy buttons */
  $$('.copy').forEach(function (b) {
    b.addEventListener('click', function () {
      var txt = document.getElementById(b.dataset.copy).textContent;
      var done = function () { b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(done, done); else done();
    });
  });
})();
