"""The Reader page bridge (UI_SPEC §3.11 "Document"): Python side + page extras.

The page shell and its touch bridge come from the shared core:
``reader_doc.wrap_reader_html(..., mobile=True)`` injects the viewport / safe-area
CSS and ``window.GLRDR`` (tap zones, swipe paging, ``ready`` / ``page`` / ``edge`` /
``tap`` / ``scale`` / ``link`` / ``selection`` / ``scroll`` events with a sequence
number, ``console.log("GLRDR:" + json)`` plus a same-origin ``fetch`` fallback to the
in-app ``ReaderServer``; commands ``goTo``, ``next``, ``prev``, ``goToFraction``,
``measure``, ``setTransport``, ``post``). The Reader never ships a second paging
bridge. ``READER_EXTRAS_JS`` only adds what the Reader needs on top of it, through
the shell's own ``GLRDR.post`` (so sequence numbers and transport stay shared):

* command aliases the Reader calls (``go``, ``goFraction``, ``goLast``, ``httpOff`` =
  ``setTransport('console')`` once a console event proved that channel works);
* ``find(text, occurrence)`` (search hit highlight + jump), ``anchor(id)``,
  ``applyStyle(css)`` (Aa changes without a reload; the page keeps its proportional
  position), ``clearSelection()``;
* a ``selection`` event with empty text when the selection is cleared (the shell only
  reports non-empty selections) and a ``selrect`` event with the selection's rect, so
  the chip row can sit next to it;
* the page-turn motion: the config's ``turn`` (:func:`turn_config`) goes to the shell's
  ``GLRDR.setTurn`` before the page starts (next / prev pages slide, a chapter page
  enters from the side it was turned from and leaves at its edge);
* "tap edges to turn pages" off: side taps become centre taps (capture phase, before
  the shell's handler);
* Scroll all: ``scroll`` events with the chapter on screen (``ch``/``chf``, from the
  ``data-glrdr-ch`` headings) and the restore of a chapter position on load;
* images (capture phase, before the shell's handlers): ``img`` on a double tap, or on
  two fingers that start on the picture and spread (the shell never sees that pinch, so
  it does not change the font size); a single tap on a picture is held for the double
  tap's 300 ms and then does once what a tap at that point does on text (tap zones or the
  chrome). The shell alone made both clicks of a double tap a ``tap``: the chrome
  toggled twice and was back up behind the viewer;
* highlights (``annotations``): the config's ``hl`` list is drawn as ``<mark class="glrdr-hl">`` once the page
  starts (``hlApply``, anchored with ``ANCHOR_JS``: the same rules as ``annotations.find_anchor``), ``hlGo``
  pages to one; ``hlSelect(id, colour)`` marks the selection and posts ``hl`` with its anchor (the Reader stores
  it), ``hlSet`` / ``hlRemove`` change one in place; a tap on a mark posts ``hltap`` (capture phase, before the
  chrome's tap; with tap zones on only in the middle third, a side tap still turns the page), ``hlReveal`` of a
  mark that is not there posts ``hlmiss``. The marks are DOM in the text, so paging, reflow and ``applyStyle``
  keep them. All highlights are drawn from one text map, the last first (the map stays valid); the anchor text is
  the page's own text of the selected range (not ``Selection.toString()``, which applies ``text-transform``), and
  in Scroll all the chapter is the one the selection is in. ``find`` searches the text nodes joined, so a mark
  that splits a node never hides a match.

``normalize_event`` accepts the shell's schema (``type``, ``edge: end|start``,
``zone``, ``scale``, ``reason``) and the extras'; ``EventDeduper`` drops the second
copy of an event delivered by both channels and events of a replaced page.

Pure Python; no Flet import.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from glossarion_mobile.ui.reader.annotations import MAX_ANCHOR_CHARS, MAX_HIGHLIGHT_CHARS, WS_CLASS

__all__ = [
    "ANCHOR_JS",
    "CONSOLE_PREFIX",
    "EVENT_TYPES",
    "EventDeduper",
    "READER_EXTRAS_JS",
    "ReaderEvent",
    "bridge_config",
    "has_shell_bridge",
    "inject_extras",
    "js_call",
    "normalize_event",
    "parse_console_message",
    "position_fragment",
    "scale_steps",
    "turn_config",
]

CONSOLE_PREFIX = "GLRDR:"  # reader_doc.MOBILE_EVENT_PREFIX
EVENT_TYPES = frozenset({"ready", "page", "edge", "tap", "sel", "selrect", "pinch", "scroll", "link", "img", "found",
                         "err", "hl", "hltap", "hlmiss"})
_MAX_TEXT = 4000
PINCH_STEP = 0.12  # one font-size point per 12% of pinch scale
MAX_PINCH_STEPS = 6

#: The anchor search of ``annotations.find_anchor`` for the page (pure functions on strings, testable alone).
ANCHOR_JS = r"""
window.GLANCHOR = window.GLANCHOR || (function () {
  var WS = /@WS@/, WSG = /@WS@+/g;  // annotations.WS_CLASS: the same whitespace as Python
  function squeeze(s) { return String(s || '').replace(WSG, ''); }
  function tail(a, b) {
    var n = 0;
    while (n < a.length && n < b.length && a.charAt(a.length - 1 - n) === b.charAt(b.length - 1 - n)) { n++; }
    return n;
  }
  function head(a, b) {
    var n = 0;
    while (n < a.length && n < b.length && a.charAt(n) === b.charAt(n)) { n++; }
    return n;
  }
  function find(canon, a) {
    var text = squeeze(a.t).slice(0, @MAX@);
    if (!text || !canon) { return null; }
    var pre = squeeze(a.p), suf = squeeze(a.s);
    var off = (a.o === undefined || a.o === null || isNaN(+a.o)) ? -1 : +a.o, len = +a.n || 0;
    if (off >= 0 && len > 0 && len !== canon.length) { off = Math.floor(off * canon.length / len + 0.5); }
    var best = null, at = canon.indexOf(text);
    while (at >= 0) {
      var score = tail(pre, canon.slice(Math.max(0, at - pre.length), at)) +
        head(suf, canon.slice(at + text.length, at + text.length + suf.length));
      var dist = off >= 0 ? Math.abs(at - off) : 0;
      if (best === null || score > best.score || (score === best.score && -dist > -best.dist)) {
        best = {score: score, dist: dist, at: at};
      }
      at = canon.indexOf(text, at + 1);
    }
    if (best === null) { return null; }
    // the range covers the whole highlight: ``z`` is its squeezed length (the head above is what is searched for)
    return [best.at, Math.min(canon.length, best.at + Math.max(text.length, +a.z || 0))];
  }
  return {squeeze: squeeze, find: find, ws: WS};
})();
""".replace("@WS@", WS_CLASS).replace("@MAX@", str(MAX_ANCHOR_CHARS))

READER_EXTRAS_JS = ANCHOR_JS + r"""
(function () {
  var G = window.GLRDR;
  if (!G || G.__extras) { return; }
  G.__extras = 1;
  var C = window.__GLRDR_CFG || {};
  function post(o) { o.doc = C.doc || ''; G.post(o); }
  function cols() { return document.getElementById('columns'); }
  function pyRound(x) {
    var r = Math.round(x);
    if (Math.abs(x % 1) === 0.5 && r % 2 !== 0) { r -= 1; }
    return r;
  }
  function span(c) {
    var gap = (typeof _PAGE_GAP !== 'undefined') ? _PAGE_GAP : 0;
    var w = (typeof _pageWidthFor === 'function') ? _pageWidthFor(c)
      : Math.max(1, Math.floor(c.clientWidth || window.innerWidth || 1));
    return Math.max(1, w + gap);
  }
  function docHeight() {
    return Math.max(document.documentElement.scrollHeight || 0, document.body ? document.body.scrollHeight : 0);
  }
  G.go = function (p) { G.goTo(p); };
  G.goFraction = function (f) { G.goToFraction(f); };
  G.goLast = function () {
    if (cols()) { G.goTo(1e9); } else { window.scrollTo(0, docHeight()); }
  };
  G.httpOff = function () { G.setTransport('console'); };
  if (C.turn && G.setTurn) { G.setTurn(C.turn); }  // page-turn motion, before the shell's start()

  function reveal(el) {
    var c = cols();
    if (c) {
      var r = el.getBoundingClientRect(), cr = c.getBoundingClientRect();
      G.goTo(Math.floor((r.left - cr.left + c.scrollLeft) / span(c)));
    } else {
      try { el.scrollIntoView({block: 'center'}); } catch (e) { el.scrollIntoView(); }
    }
  }
  function clearMarks() {
    var ms = document.querySelectorAll('mark.glrdr-hit');
    for (var i = 0; i < ms.length; i++) {
      var m = ms[i], p = m.parentNode;
      while (m.firstChild) { p.insertBefore(m.firstChild, m); }
      p.removeChild(m);
      try { p.normalize(); } catch (e) {}
    }
  }
  // The search hit: the chapter's text nodes joined into one string (highlight marks split text nodes, so a
  // match may span several), occurrences counted in that string, the hit wrapped node by node like a highlight.
  G.find = function (text, occ) {
    clearMarks();
    if (!text) { return; }
    var nodes = textNodes(), parts = [], starts = [], at = 0;
    for (var k = 0; k < nodes.length; k++) {
      var v = nodes[k].nodeValue || '', lv = v.toLowerCase();
      if (lv.length !== v.length) { lv = v; }  // a case mapping that changes the length: keep the offsets true
      starts.push(at); parts.push(lv); at += lv.length;
    }
    var all = parts.join(''), low = String(text).toLowerCase(), n = 0, want = occ || 0, i = all.indexOf(low);
    while (i >= 0) {
      if (n === want) {
        var pieces = [], end = i + low.length;
        for (var j = 0; j < nodes.length; j++) {
          var s0 = starts[j], s1 = s0 + parts[j].length;
          if (s1 <= i || s0 >= end) { continue; }
          pieces.push({node: nodes[j], a: Math.max(i, s0) - s0, b: Math.min(end, s1) - s0});
        }
        var marks = wrapPieces(pieces, function () {
          var m = document.createElement('mark');
          m.className = 'glrdr-hit';
          return m;
        });
        if (marks.length) { reveal(marks[0]); post({type: 'found', ok: true}); }
        else { post({type: 'found', ok: false}); }
        return;
      }
      n++;
      i = all.indexOf(low, i + Math.max(1, low.length));
    }
    post({type: 'found', ok: false, matches: n});
  };
  G.anchor = function (id) {
    var el = document.getElementById(id) || (document.getElementsByName(id) || [])[0];
    if (el) { reveal(el); }
  };
  // Read aloud: mark the paragraph being read (the smallest block whose text starts like ``text``) and bring it
  // into view (the page holding it in a paged layout).
  G.ttsMark = function (text) {
    G.ttsClear();
    var key = String(text || '').replace(/\s+/g, ' ').trim().slice(0, 60);
    if (!key) { return; }
    if (!document.getElementById('glrdr-tts-style')) {
      document.head.insertAdjacentHTML('beforeend', '<style id="glrdr-tts-style">.glrdr-tts-now{background:rgba(255,200,60,.35)!important;border-radius:3px;}</style>');
    }
    var els = document.querySelectorAll('p,li,blockquote,h1,h2,h3,h4,h5,h6,div,span');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      if (el.querySelector && el.querySelector('p,li,blockquote,h1,h2,h3,h4,h5,h6,div')) { continue; }
      if (String(el.textContent || '').replace(/\s+/g, ' ').trim().indexOf(key) === 0) {
        el.classList.add('glrdr-tts-now');
        reveal(el);
        return;
      }
    }
  };
  G.ttsClear = function () {
    var old = document.querySelectorAll('.glrdr-tts-now');
    for (var i = 0; i < old.length; i++) { old[i].classList.remove('glrdr-tts-now'); }
  };
  G.applyStyle = function (css) {
    var s = document.getElementById('glrdr-live');
    if (!s) {
      s = document.createElement('style');
      s.id = 'glrdr-live';
      (document.head || document.documentElement).appendChild(s);
    }
    s.textContent = css || '';
    if (G.redacted) { G.redacted(); }  // the marks follow the page's colour
    setTimeout(function () {
      if (!cols()) { return; }
      var old = G.count(), p = G.page();
      var n = G.measure();
      var t = (old > 0 && p >= old - 1) ? n - 1
        : pyRound((old > 1 ? Math.max(0, Math.min(1, p / (old - 1))) : 0) * (n - 1));
      G.goTo(t);
    }, 30);
  };
  var hidden = [];
  G.redacted = function (words) { hidden = words || hidden; glMarkRedacted(hidden); };
  G.clearSelection = function () {
    try { window.getSelection().removeAllRanges(); } catch (e) {}
  };

  // ---- highlights ---------------------------------------------------------------------------------
  var A = window.GLANCHOR, CTX = 32;
  function hlRoot() { return cols() || document.body; }
  function textNodes() {
    var out = [], n, w = document.createTreeWalker(hlRoot(), 4, {acceptNode: function (t) {
      var p = t.parentNode, tag = p && p.nodeName ? String(p.nodeName).toUpperCase() : '';
      return (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT') ? 2 : 1;
    }}, false);
    while ((n = w.nextNode())) { out.push(n); }
    return out;
  }
  var NONWS = new RegExp('[^' + A.ws.source.slice(1), 'g');  // one character that is not anchor whitespace
  function canonMap(nodes) {
    // the squeezed text of the page and, per character, its text node and offset (built once per pass)
    var s = [], ni = [], oi = [], m;
    for (var i = 0; i < nodes.length; i++) {
      var d = nodes[i].nodeValue || '';
      NONWS.lastIndex = 0;
      while ((m = NONWS.exec(d)) !== null) { s.push(m[0]); ni.push(i); oi.push(m.index); }
    }
    return {text: s.join(''), ni: ni, oi: oi};
  }
  function rawText(nodes, map, start, end) {
    // the page's own text of a squeezed range (spaces kept, no CSS text-transform: what the anchor is made of)
    var first = map.ni[start], last = map.ni[end - 1], out = '';
    for (var k = first; k <= last; k++) {
      var d = nodes[k].nodeValue || '';
      out += d.slice(k === first ? map.oi[start] : 0, k === last ? map.oi[end - 1] + 1 : d.length);
    }
    return out;
  }
  function canonAt(nodes, container, offset) {
    var n = 0, probe = document.createRange();
    try { probe.setStart(container, offset); } catch (e) { return 0; }
    for (var i = 0; i < nodes.length; i++) {
      var t = nodes[i], d = t.nodeValue || '';
      if (t === container) { return n + A.squeeze(d.slice(0, offset)).length; }
      var before = false;
      try { before = probe.comparePoint(t, 0) < 0; } catch (e) { before = false; }
      if (!before) { return n; }
      n += A.squeeze(d).length;
    }
    return n;
  }
  function markFor(h) {
    var m = document.createElement('mark');
    m.className = 'glrdr-hl';
    m.setAttribute('data-hl', h.id);
    m.setAttribute('data-c', h.c || 'yellow');
    if (h.note) { m.setAttribute('data-note', '1'); }
    return m;
  }
  function wrapPieces(pieces, make) {
    // wrap each {node, a, b} (a text node's characters a..b) in its own make() element, the last piece first so
    // the earlier pieces' nodes and offsets stay valid; returns the elements in text order
    var made = [];
    for (var k = pieces.length - 1; k >= 0; k--) {
      var node = pieces[k].node, a = pieces[k].a, b = pieces[k].b, d = node.nodeValue || '';
      NONWS.lastIndex = 0;
      if (b <= a || !node.parentNode || !NONWS.test(d.slice(a, b))) { continue; }
      var mid = a > 0 ? node.splitText(a) : node;
      if (b - a < (mid.nodeValue || '').length) { mid.splitText(b - a); }
      var m = make();
      mid.parentNode.insertBefore(m, mid);
      m.appendChild(mid);
      made.unshift(m);
    }
    return made;
  }
  function wrap(nodes, map, start, end, h) {
    if (end <= start || end > map.ni.length) { return 0; }
    var first = map.ni[start], last = map.ni[end - 1], pieces = [];
    for (var k = first; k <= last; k++) {
      var d = nodes[k].nodeValue || '';
      pieces.push({node: nodes[k], a: (k === first) ? map.oi[start] : 0,
                   b: (k === last) ? map.oi[end - 1] + 1 : d.length});
    }
    return wrapPieces(pieces, function () { return markFor(h); }).length;
  }
  function marksOf(id) {
    var out = [], ms = document.querySelectorAll('mark.glrdr-hl');
    for (var i = 0; i < ms.length; i++) { if (!id || ms[i].getAttribute('data-hl') === id) { out.push(ms[i]); } }
    return out;
  }
  function unwrap(ms) {
    for (var i = 0; i < ms.length; i++) {
      var m = ms[i], p = m.parentNode;
      if (!p) { continue; }
      while (m.firstChild) { p.insertBefore(m.firstChild, m); }
      p.removeChild(m);
      try { p.normalize(); } catch (e) {}
    }
  }
  function hlAt(el) {
    while (el && el !== document.body && el.nodeType === 1) {
      if (String(el.tagName).toLowerCase() === 'mark' && el.getAttribute('data-hl')) { return el; }
      el = el.parentNode;
    }
    return null;
  }
  G.hlApply = function (list) {
    // one text map for every highlight (Scroll all is the whole book), wrapped from the last one back so the
    // map's earlier nodes and offsets stay valid; an overlap is cut where the later highlight starts
    unwrap(marksOf(''));
    var nodes = textNodes(), map = canonMap(nodes), hits = [], drawn = 0;
    for (var i = 0; i < (list || []).length; i++) {
      var r = A.find(map.text, list[i]);
      if (r) { hits.push({s: r[0], e: r[1], h: list[i]}); }
    }
    hits.sort(function (x, y) { return y.s - x.s; });
    var limit = map.text.length;
    for (var j = 0; j < hits.length; j++) {
      var e = Math.min(hits[j].e, limit);
      if (e > hits[j].s && wrap(nodes, map, hits[j].s, e, hits[j].h)) { drawn++; }
      limit = Math.min(limit, hits[j].s);
    }
    return drawn;
  };
  G.hlRemove = function (id) { unwrap(marksOf(id)); };
  G.hlSet = function (id, colour, note) {
    var ms = marksOf(id);
    for (var i = 0; i < ms.length; i++) {
      if (colour) { ms[i].setAttribute('data-c', colour); }
      if (note) { ms[i].setAttribute('data-note', '1'); } else { ms[i].removeAttribute('data-note'); }
    }
  };
  G.hlReveal = function (id) {
    var ms = marksOf(id);
    if (ms.length) { reveal(ms[0]); } else { post({type: 'hlmiss', id: id}); }  // the Reader says so
  };
  // The last non-empty selection: a tap on the chip row may clear the live one first. It is forgotten
  // SEL_KEEP_MS after the selection was dismissed (long enough for a chip tap), so it never marks an old range.
  var lastSel = null, lastSelTimer = 0, SEL_KEEP_MS = 1500;
  G.hlSelect = function (id, colour) {
    var s = window.getSelection ? window.getSelection() : null, r = null;
    if (s && s.rangeCount && selText()) { r = s.getRangeAt(0); }
    else if (lastSel) { r = lastSel.range; }
    lastSel = null;
    clearTimeout(lastSelTimer);
    if (!r) { post({type: 'hl', id: id, ok: false}); return; }
    var nodes = textNodes(), map = canonMap(nodes);
    var start = canonAt(nodes, r.startContainer, r.startOffset), end = canonAt(nodes, r.endContainer, r.endOffset);
    if (end <= start) { post({type: 'hl', id: id, ok: false}); return; }
    // the anchor is the page's own text (not Selection.toString(): that applies text-transform, drops hidden text)
    var text = rawText(nodes, map, start, end);
    if (text.length > @MAXHL@) { post({type: 'hl', id: id, ok: false, reason: 'long'}); return; }
    var info = C.all ? chInfo(selTop(r)) : null;  // Scroll all: the chapter the selection is in, before the DOM changes
    if (!wrap(nodes, map, start, end, {id: id, c: colour})) { post({type: 'hl', id: id, ok: false}); return; }
    var o = {type: 'hl', ok: true, id: id, c: colour, text: text,
             pre: map.text.slice(Math.max(0, start - CTX), start), suf: map.text.slice(end, end + CTX),
             off: C.all ? -1 : start, len: C.all ? 0 : map.text.length,
             fraction: map.text.length ? start / map.text.length : 0};
    if (info) { o.ch = info.ch; o.chf = info.f; }
    post(o);
    G.clearSelection();
  };
  function selTop(r) {
    // the document y of a range's top (the top of the screen when it has no box)
    try {
      var b = r.getBoundingClientRect();
      if (b && (b.width || b.height)) { return b.top + (window.scrollY || 0) + 1; }
    } catch (e) {}
    return (window.scrollY || 0) + 4;
  }

  function selText() {
    try { return String(window.getSelection ? window.getSelection() : '').trim(); } catch (e) { return ''; }
  }
  function linkOf(el) {
    while (el && el !== document.body && el.nodeType === 1) {
      if ((el.tagName === 'A' || el.tagName === 'a') && el.getAttribute('href')) { return el; }
      el = el.parentNode;
    }
    return null;
  }
  // Images: a double tap (or a pinch that starts on the picture) opens the full-screen viewer. A double
  // tap reaches the page as click, click, dblclick, and the shell's click handler made each click a tap
  // (the chrome toggled twice, so it was back up behind the viewer). A click on an image is held here for
  // DOUBLE_MS: a second click on it within that time is the double tap ('img' only), else the held click
  // does what a tap at that point does on text (tap zones, or the chrome), once.
  var DOUBLE_MS = 300, PINCH_OPEN = 1.08, imgTap = null, imgPinch = null;
  function classOf(el) {
    var c = el.className;
    return ' ' + String((c && c.baseVal !== undefined) ? c.baseVal : (c || '')) + ' ';
  }
  function imageAt(el) {
    // the picture under a touch: an <img> / SVG <image>, or the margin of a full-page illustration box
    while (el && el !== document.body && el.nodeType === 1) {
      var tag = String(el.tagName || '').toLowerCase();
      if (tag === 'img' || tag === 'image') { return el; }
      if (classOf(el).indexOf(' full-page-img ') >= 0) {
        return el.querySelector ? el.querySelector('img, image') : null;
      }
      el = el.parentNode;
    }
    return null;
  }
  function srcOf(el) {
    return el.getAttribute('src') || el.getAttribute('href') || el.getAttribute('xlink:href') || '';
  }
  function tapAt(clientX) {
    // what the shell does with a tap at clientX (and side taps as centre taps with tap zones off)
    var w = window.innerWidth || document.documentElement.clientWidth || 1, x = clientX / w;
    if (C.zones !== false && x < 1 / 3) { G.prev(); }
    else if (C.zones !== false && x > 2 / 3) { G.next(); }
    else { post({type: 'tap', zone: 'center'}); }
  }
  window.addEventListener('click', function (e) {  // capture phase: before the shell's handler
    if (linkOf(e.target) || selText()) { return; }
    var hm = hlAt(e.target);
    if (hm) {
      // a highlight: its menu, not the chrome; with tap zones on, a tap in a side third still turns the page
      var hw = window.innerWidth || document.documentElement.clientWidth || 1, hx = e.clientX / hw;
      if (C.zones === false || (hx >= 1 / 3 && hx <= 2 / 3)) {
        e.stopPropagation();
        post({type: 'hltap', id: hm.getAttribute('data-hl')});
        return;
      }
    }
    var img = imageAt(e.target);
    if (img) {
      e.stopPropagation();
      var held = imgTap;
      imgTap = null;
      if (held && held.img === img) {
        clearTimeout(held.timer);
        post({type: 'img', src: srcOf(img)});
        return;
      }
      if (held) { clearTimeout(held.timer); tapAt(held.x); }  // another picture: the first tap counts now
      var tap = {img: img, x: e.clientX};
      tap.timer = setTimeout(function () {
        if (imgTap !== tap) { return; }
        imgTap = null;
        tapAt(tap.x);
      }, DOUBLE_MS);
      imgTap = tap;
      return;
    }
    if (C.zones === false) {  // every layout: a side tap scrolls a screen in Scroll / Scroll all too
      var w = window.innerWidth || document.documentElement.clientWidth || 1, x = e.clientX / w;
      if (x < 1 / 3 || x > 2 / 3) {
        e.stopPropagation();
        post({type: 'tap', zone: 'center'});
      }
    }
  }, true);
  function spread(t) {
    var dx = t[0].clientX - t[1].clientX, dy = t[0].clientY - t[1].clientY;
    return Math.sqrt(dx * dx + dy * dy);
  }
  // A two-finger touch that starts on a picture is the viewer, not the font size: the shell never sees it
  // (its pinch posts 'scale'); fingers spreading open the viewer once. A pinch on text keeps the font size.
  window.addEventListener('touchstart', function (e) {
    var ts = e.touches || [];
    if (!imgPinch && ts.length === 2) {
      var img = imageAt(ts[0].target) || imageAt(ts[1].target);
      if (img) { imgPinch = {img: img, start: spread(ts), sent: false}; }
    }
    if (imgPinch) { e.stopPropagation(); }
  }, {capture: true, passive: true});
  window.addEventListener('touchmove', function (e) {
    if (!imgPinch) { return; }
    e.stopPropagation();
    var ts = e.touches || [];
    if (!imgPinch.sent && ts.length === 2 && imgPinch.start > 0 && spread(ts) / imgPinch.start > PINCH_OPEN) {
      imgPinch.sent = true;
      post({type: 'img', src: srcOf(imgPinch.img)});
    }
  }, {capture: true, passive: true});
  function pinchOver(e) {
    if (!imgPinch) { return; }
    e.stopPropagation();
    if (!e.touches || !e.touches.length) { imgPinch = null; }
  }
  window.addEventListener('touchend', pinchOver, {capture: true, passive: true});
  window.addEventListener('touchcancel', pinchOver, {capture: true, passive: true});
  var selTimer = 0, hadSel = false;
  document.addEventListener('selectionchange', function () {
    clearTimeout(selTimer);
    selTimer = setTimeout(function () {
      var s = window.getSelection ? window.getSelection() : null, text = selText();
      if (!text) {
        if (hadSel) { hadSel = false; post({type: 'selection', text: ''}); }
        clearTimeout(lastSelTimer);
        lastSelTimer = setTimeout(function () { lastSel = null; }, SEL_KEEP_MS);
        return;
      }
      clearTimeout(lastSelTimer);
      hadSel = true;
      try {
        if (s && s.rangeCount) { lastSel = {range: s.getRangeAt(0).cloneRange(), text: text}; }
      } catch (e) {}
      try {
        if (s && s.rangeCount) {
          var b = s.getRangeAt(0).getBoundingClientRect(), w = window.innerWidth || 1, h = window.innerHeight || 1;
          post({type: 'selrect', x: b.left / w, y: b.top / h, w: b.width / w, h: b.height / h,
                lines: window.glLines ? window.glLines(s.getRangeAt(0)).slice(0, 200) : []});
        }
      } catch (e) {}
    }, 360);
  });
  // A right click with a mouse selects the line it is on, and the selection's chips appear (a phone selects with
  // a long press)
  document.addEventListener('contextmenu', function (e) {
    if (e.pointerType && e.pointerType !== 'mouse') { return; }
    if (e.button !== 2 || selText()) { return; }
    var el = document.elementFromPoint(e.clientX, e.clientY);
    if (!el || el === document.body || el === document.documentElement || !document.caretRangeFromPoint) { return; }
    var r = document.caretRangeFromPoint(e.clientX, e.clientY);
    if (!r || !el.contains(r.startContainer) || !window.getSelection) { return; }
    var s = window.getSelection();
    s.removeAllRanges(); s.addRange(r);
    try { s.modify('move', 'backward', 'paragraphboundary'); s.modify('extend', 'forward', 'paragraphboundary'); }
    catch (x) { s.removeAllRanges(); }
    if (selText()) { e.preventDefault(); }
  });
  function chapterTops() {
    var hs = document.querySelectorAll('[data-glrdr-ch]'), out = [];
    for (var i = 0; i < hs.length; i++) {
      out.push({ch: +hs[i].getAttribute('data-glrdr-ch'),
                top: hs[i].getBoundingClientRect().top + (window.scrollY || 0)});
    }
    return out;
  }
  function chInfo(at) {
    // the chapter at document y ``at`` (default: the top of the screen) and how far into it that is
    var tops = chapterTops(), y = (at === undefined) ? (window.scrollY || 0) + 4 : at, ch = C.ch || 0, top = 0,
      next = docHeight();
    for (var i = 0; i < tops.length; i++) {
      if (tops[i].top <= y) {
        ch = tops[i].ch; top = tops[i].top;
        next = (i + 1 < tops.length) ? tops[i + 1].top : docHeight();
      } else { break; }
    }
    return {ch: ch, f: next > top ? Math.max(0, Math.min(1, (y - top) / (next - top))) : 0};
  }
  if (C.all) {
    var scrollTimer = 0;
    window.addEventListener('scroll', function () {
      clearTimeout(scrollTimer);
      scrollTimer = setTimeout(function () {
        var max = Math.max(1, docHeight() - window.innerHeight), info = chInfo();
        post({type: 'scroll', fraction: Math.min(1, Math.max(0, (window.scrollY || 0) / max)),
              ch: info.ch, chf: info.f});
      }, 260);
    }, {passive: true});
    var restored = false;
    var restore = function () {
      if (restored) { return; }
      restored = true;
      var tops = chapterTops(), h = C.hint || {}, top = null, next = docHeight();
      for (var i = 0; i < tops.length; i++) {
        if (tops[i].ch === (C.ch || 0)) {
          top = tops[i].top;
          next = (i + 1 < tops.length) ? tops[i + 1].top : docHeight();
          break;
        }
      }
      if (top !== null) {
        var y = top + (h.last ? Math.max(0, next - top - window.innerHeight) : (+h.fraction || 0) * (next - top));
        window.scrollTo(0, Math.max(0, Math.round(y)));
      }
    };
    if (document.readyState === 'complete') { setTimeout(restore, 0); }
    else { window.addEventListener('load', function () { setTimeout(restore, 0); }); }
  }
  if (C.hl && C.hl.length) {
    try { G.hlApply(C.hl); } catch (e) { post({type: 'err', msg: 'highlights: ' + e}); }
  }
  var pending = function () {
    if (C.anchor) { G.anchor(C.anchor); }
    if (C.find && C.find.text) { G.find(C.find.text, C.find.occurrence || 0); }
    if (C.hlGo) { G.hlReveal(C.hlGo); }
  };
  if (C.anchor || (C.find && C.find.text) || C.hlGo) {
    if (document.readyState === 'complete') { setTimeout(pending, 60); }
    else { window.addEventListener('load', function () { setTimeout(pending, 60); }); }
  }
})();
""".replace("@MAXHL@", str(MAX_HIGHLIGHT_CHARS))


def bridge_config(
    *,
    doc: str,
    layout: str,
    tap_zones: bool = True,
    chapter: Optional[int] = None,
    scroll_all: bool = False,
    hint: Optional[Mapping[str, Any]] = None,
    find: Optional[Mapping[str, Any]] = None,
    anchor: Optional[str] = None,
    turn: Optional[Mapping[str, Any]] = None,
    highlights: Optional[list] = None,
    reveal_highlight: Optional[str] = None,
) -> dict:
    """``window.__GLRDR_CFG`` for one page (read by ``READER_EXTRAS_JS``).

    ``turn`` is the page-turn motion handed to the shell's ``GLRDR.setTurn`` (:func:`turn_config`);
    ``highlights`` the page's marks (``annotations.page_highlights``), ``reveal_highlight`` the one to page to."""
    cfg: dict[str, Any] = {"doc": str(doc), "layout": str(layout), "zones": bool(tap_zones)}
    if turn:
        cfg["turn"] = dict(turn)
    if chapter is not None:
        cfg["ch"] = int(chapter)
    if scroll_all:
        cfg["all"] = True
        cfg["hint"] = {k: v for k, v in dict(hint or {}).items() if k in ("fraction", "last")}
    if find and find.get("text"):
        cfg["find"] = {"text": str(find["text"])[:500], "occurrence": int(find.get("occurrence") or 0)}
    if anchor:
        cfg["anchor"] = str(anchor)[:200]
    if highlights:
        cfg["hl"] = [dict(h) for h in highlights]
    if reveal_highlight:
        cfg["hlGo"] = str(reveal_highlight)[:64]
    return cfg


def turn_config(ms: int, *, enter: int = 0, has_next: bool = False, has_prev: bool = False) -> dict:
    """The shell's page-turn motion (``GLRDR.setTurn``): ``ms`` per turn (0: pages change at once),
    ``enter`` the side this page was turned from (1: the next chapter, it slides in from the right;
    -1: the previous one, from the left; 0: no entrance), and whether a neighbour chapter exists
    (the page slides out at its edge only then)."""
    return {"ms": max(0, int(ms or 0)), "enter": 1 if enter > 0 else (-1 if enter < 0 else 0),
            "next": bool(has_next), "prev": bool(has_prev)}


def position_fragment(hint: Optional[Mapping[str, Any]]) -> tuple:
    """``(initial_page, url fragment)`` for the shell's start position.

    The shell starts at ``initial_page`` or at ``#f=<fraction>`` (page
    ``round((count - 1) * f)``); "the last page" is a page beyond the end (clamped).
    """
    hint = dict(hint or {})
    if hint.get("last"):
        return 10 ** 6, ""
    fraction = hint.get("fraction")
    if fraction is not None:
        try:
            value = max(0.0, min(1.0, float(fraction)))
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return None, f"f={value:.6f}".rstrip("0").rstrip(".")
        return 0, ""
    page = hint.get("page")
    try:
        return max(0, int(page)), ""
    except (TypeError, ValueError):
        return 0, ""


def _script_json(data: Any) -> str:
    """JSON safe inside a ``<script>`` element (no ``</script>``, no U+2028/2029 breakage)."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026") \
        .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


_BODY_CLOSE = re.compile(r"</body\s*>", re.I)


def has_shell_bridge(html: str) -> bool:
    """True when the page carries the shared mobile shell (``wrap_reader_html(mobile=True)``)."""
    return "window.GLRDR" in html and CONSOLE_PREFIX in html


def inject_extras(html: str, cfg: Mapping[str, Any], *, live_css: str = "") -> str:
    """Add the live style element, this page's config and the extras before ``</body>``."""
    # shared with the desktop reader: the whole lines of a selection, the marks of the redacted words
    from auto_redaction import LINES_JS, MARKS_JS

    tail = (f'<style id="glrdr-live">{live_css}</style>'
            f"<script>window.__GLRDR_CFG={_script_json(dict(cfg))};</script>"
            f"<script>{LINES_JS}{MARKS_JS}{READER_EXTRAS_JS}</script>")
    matches = list(_BODY_CLOSE.finditer(html))
    if matches:
        at = matches[-1].start()
        return html[:at] + tail + html[at:]
    return html + tail


def js_call(function: str, *args: Any) -> str:
    """``window.GLRDR && GLRDR.<function>(<json args>)`` for ``WebView.run_javascript``."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", function):
        raise ValueError(f"invalid bridge function {function!r}")
    rendered = ",".join(_script_json(a) for a in args)
    return f"window.GLRDR&&GLRDR.{function}&&GLRDR.{function}({rendered});"


# ---- events -------------------------------------------------------------------------------------


def parse_console_message(message: Any, prefix: str = CONSOLE_PREFIX) -> Optional[dict]:
    """The event dict of a ``GLRDR:`` console line (``None`` for other console output).

    ``prefix`` lets another page protocol share this console channel parser: the
    WebViewBridge's hidden pages answer with ``GLWVB:`` lines (services/webview_bridge.py)."""
    text = str(message or "")
    at = text.find(prefix)
    if at < 0 or at > 16:  # some WebViews prefix the source location
        return None
    try:
        payload = json.loads(text[at + len(prefix):])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _int(value: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        if value is None or isinstance(value, bool):
            return default
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _float(value: Any) -> Optional[float]:
    try:
        if value is None or isinstance(value, bool):
            return None
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _unit(value: Any) -> Optional[float]:
    number = _float(value)
    return None if number is None else max(0.0, min(1.0, number))


def scale_steps(scale: Any) -> int:
    """Font-size steps for a finished pinch (one point per 12%, at most ±6)."""
    value = _float(scale)
    if value is None or value <= 0:
        return 0
    steps = int(round(math.log(value) / math.log(1 + PINCH_STEP)))
    return max(-MAX_PINCH_STEPS, min(MAX_PINCH_STEPS, steps))


@dataclass(frozen=True)
class ReaderEvent:
    type: str
    doc: str = ""
    seq: Optional[int] = None
    page: Optional[int] = None
    count: Optional[int] = None
    fraction: Optional[float] = None
    direction: int = 0
    text: str = ""
    href: str = ""
    external: bool = False
    step: int = 0
    ended: bool = False
    rect: Optional[tuple] = None  # (x, y, w, h) as viewport fractions
    chapter: Optional[int] = None
    chapter_fraction: Optional[float] = None
    zone: str = ""
    ok: Optional[bool] = None
    why: str = ""
    channel: str = ""
    key: str = ""  # de-duplication key (identical for the console and HTTP copies)
    raw: Mapping[str, Any] = field(default_factory=dict)


_TYPE_ALIASES = {
    "selection": "sel", "select": "sel", "scale": "pinch", "zoom": "pinch", "image": "img", "error": "err",
    "boundary": "edge", "loaded": "ready",
}
_EXTERNAL = re.compile(r"^(?:https?:|mailto:|tel:)", re.I)


def normalize_event(payload: Optional[Mapping[str, Any]]) -> Optional[ReaderEvent]:
    """A validated ``ReaderEvent`` from a page payload (shell schema ``type`` or extras ``t``)."""
    if not isinstance(payload, Mapping):
        return None
    kind = str(payload.get("type") or payload.get("t") or "").strip().lower()
    kind = _TYPE_ALIASES.get(kind, kind)
    if kind not in EVENT_TYPES:
        return None
    count = _int(payload.get("count"), None)
    page = _int(payload.get("page"), None)
    if count is not None:
        count = max(1, min(count, 100000))
    if page is not None:
        page = max(0, min(page, (count - 1) if count else 100000))
    edge = str(payload.get("edge") or "").lower()
    direction = _int(payload.get("dir"), 0) or 0
    if edge == "end":
        direction = 1
    elif edge == "start":
        direction = -1
    direction = 1 if direction > 0 else (-1 if direction < 0 else 0)
    rect = None
    if kind == "selrect":
        values = [_unit(payload.get(k)) for k in ("x", "y", "w", "h")]
        if all(v is not None for v in values):
            rect = tuple(values)
    step = 0
    ended = False
    if kind == "pinch":
        if payload.get("scale") is not None:
            step, ended = scale_steps(payload.get("scale")), True
        else:
            step = _int(payload.get("step"), 0) or 0
            step = 1 if step > 0 else (-1 if step < 0 else 0)
            ended = bool(payload.get("end"))
    text = payload.get("text")
    if text is None and kind == "err":
        text = payload.get("msg") or payload.get("message")
    href = str(payload.get("href") or payload.get("src") or "")[:2048]
    external = payload.get("external")
    if external is None and kind == "link":
        external = bool(_EXTERNAL.match(href))
    ok = payload.get("ok")
    chapter = _int(payload.get("ch"), None)
    if chapter is None:
        chapter = _int(payload.get("chapter"), None)
    clean = {k: v for k, v in payload.items() if not str(k).startswith("_")}
    try:
        key = json.dumps(clean, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        key = repr(sorted(clean.items(), key=lambda kv: str(kv[0])))
    return ReaderEvent(
        type=kind,
        doc=str(payload.get("doc") or ""),
        seq=_int(payload.get("seq"), None),
        page=page,
        count=count,
        fraction=_unit(payload.get("fraction")),
        direction=direction,
        text=str(text or "")[:_MAX_TEXT],
        href=href,
        external=bool(external),
        step=step,
        ended=ended,
        rect=rect,
        chapter=chapter,
        chapter_fraction=_unit(payload.get("chf")),
        zone=str(payload.get("zone") or "")[:16],
        ok=None if ok is None else bool(ok),
        why=str(payload.get("reason") or payload.get("why") or "")[:32],
        channel=str(payload.get("_channel") or "")[:16],
        key=key,
        raw=dict(payload),
    )


class EventDeduper:
    """Accepts each event once, and only for the page on screen.

    Both channels (console and HTTP) may deliver the same event: the copies are
    identical payloads (same sequence number). Events of a replaced page are stale:
    the extras' events carry the page id (``doc``), the shell's carry the chapter
    the page was built for.
    """

    def __init__(self, window: int = 512) -> None:
        self.doc = ""
        self.chapter: Optional[int] = None
        self.window = window
        self._seen: set = set()
        self._order: list = []
        self.dropped = 0

    def set_document(self, doc: str, chapter: Optional[int] = None) -> None:
        self.doc = str(doc)
        self.chapter = chapter
        self._seen.clear()
        self._order.clear()

    def accept(self, event: ReaderEvent) -> bool:
        if self.doc and event.doc and event.doc != self.doc:
            self.dropped += 1
            return False
        if (self.chapter is not None and event.chapter is not None and event.chapter != self.chapter
                and not event.doc):
            self.dropped += 1
            return False
        if event.seq is None:
            return True
        key = (event.seq, event.key)
        if key in self._seen:
            self.dropped += 1
            return False
        self._seen.add(key)
        self._order.append(key)
        if len(self._order) > self.window:
            old = self._order.pop(0)
            self._seen.discard(old)
        return True
