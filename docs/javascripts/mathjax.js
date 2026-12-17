window.MathJax = {
  loader: { load: ['[tex]/boldsymbol'] },
  tex: {
    // \boldsymbol gives bold italic math symbols; MathJax 3 does not
    // include that extension by default (GitHub MathJax already has it).
    packages: { '[+]': ['boldsymbol'] },
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    // Also typeset the plain-text delimiters that python-markdown's toc
    // extension leaves in navigation/TOC labels (e.g. 11.6.1 ... \(N\approx12Ld^2\)).
    processHtmlClass: "arithmatex|md-ellipsis"
  }
};

// Preserve the original TeX of every formula before MathJax turns the
// .arithmatex element into CHTML (whose glyphs are CSS-drawn and carry no
// selectable text, so copying selected page text used to drop all formulas).
(function () {
  var BLOCKS = {
    p: 1, div: 1, li: 1, ul: 1, ol: 1, blockquote: 1, pre: 1, table: 1,
    tr: 1, h1: 1, h2: 1, h3: 1, h4: 1, h5: 1, h6: 1, section: 1,
    article: 1, details: 1, summary: 1, dt: 1, dd: 1, figcaption: 1,
    figure: 1, hr: 1
  };

  function markMath() {
    var els = document.querySelectorAll('.arithmatex');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      if (el.hasAttribute('data-tex')) continue;
      if (el.querySelector('mjx-container')) continue;
      var tex = el.textContent;
      if (tex && tex.trim()) el.setAttribute('data-tex', tex);
    }
  }

  function copyTextForTex(tex) {
    var t = (tex || '').replace(/^\s+|\s+$/g, '');
    if (t.length >= 4 && t.slice(0, 2) === '\\(' && t.slice(-2) === '\\)') {
      return '$' + t.slice(2, -2) + '$';
    }
    if (t.length >= 4 && t.slice(0, 2) === '\\[' && t.slice(-2) === '\\]') {
      return '$$' + t.slice(2, -2) + '$$';
    }
    return t;
  }

  function texOfContainer(c) {
    var holder = c.closest ? c.closest('.arithmatex') : null;
    if (holder && holder.hasAttribute('data-tex')) {
      return copyTextForTex(holder.getAttribute('data-tex'));
    }
    var mml = c.querySelector('mjx-assistive-mml math');
    if (mml) return (mml.textContent || '').replace(/^\s+|\s+$/g, '');
    return (c.textContent || '').replace(/^\s+|\s+$/g, '');
  }

  function replaceMath(root) {
    var list = root.querySelectorAll('mjx-container');
    for (var i = list.length - 1; i >= 0; i--) {
      var c = list[i];
      if (!root.contains(c)) continue;
      if (c.parentElement && c.parentElement.closest('mjx-assistive-mml')) continue;
      var span = document.createElement('span');
      span.className = 'd2l-math-tex';
      span.textContent = texOfContainer(c);
      c.parentNode.replaceChild(span, c);
    }
  }

  function serializeText(node) {
    if (node.nodeType === 3) return node.data;
    if (node.nodeType !== 1 && node.nodeType !== 11) return '';
    var tag = node.nodeType === 1 ? node.tagName.toLowerCase() : '';
    if (tag === 'script' || tag === 'style' || tag === 'mjx-assistive-mml') return '';
    if (tag === 'br') return '\n';
    var out = '';
    for (var child = node.firstChild; child; child = child.nextSibling) {
      out += serializeText(child);
    }
    if (BLOCKS[tag]) out = '\n' + out + '\n';
    else if (tag === 'td' || tag === 'th') out += '\t';
    return out;
  }

  document.addEventListener('copy', function (event) {
    var sel = window.getSelection ? window.getSelection() : null;
    if (!sel || !sel.rangeCount || sel.isCollapsed) return;
    var range = sel.getRangeAt(0);
    var div = document.createElement('div');
    div.appendChild(range.cloneContents());
    if (!div.querySelector('mjx-container')) return;
    replaceMath(div);
    var text = serializeText(div)
      .replace(/[ \t]+\n/g, '\n')
      .replace(/\n{3,}/g, '\n\n')
      .replace(/^\n+|\n+$/g, '');
    if (event.clipboardData) {
      event.clipboardData.setData('text/plain', text);
      event.clipboardData.setData('text/html', div.innerHTML);
      event.preventDefault();
    }
  });

  markMath();
  window.d2lMarkMath = markMath;
})();

document$.subscribe(() => {
  if (window.d2lMarkMath) window.d2lMarkMath();
  if (!window.MathJax || !MathJax.startup) return;
  // The boldsymbol extension loads asynchronously, so startup.output may
  // not exist yet on the very first load (MathJax typesets on its own then).
  if (!MathJax.startup.output) return;
  MathJax.startup.output.clearCache();
  MathJax.texReset();
  MathJax.typesetClear();
  MathJax.typesetPromise();
});
