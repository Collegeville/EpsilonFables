// EpsilonFables: will this matrix behave, how many digits can I trust, which formula is safe in
// floating point, and will this iteration settle? Built on FablesCore: this file supplies the
// settings, the drawing of each question (matrices, code, iteration tables, error sparklines)
// and the checker. Every answer was computed by tools/scenarios.py, never written by hand.

(function () {
  const SVG = 'http://www.w3.org/2000/svg';

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === 'class') node.className = v;
      else if (k === 'onclick') node.addEventListener('click', v);
      else if (k === 'disabled') node.disabled = true;
      else node.setAttribute(k, v);
    }
    for (const c of children.flat()) if (c != null && c !== false) node.append(c);
    return node;
  }

  function svg(tag, attrs, ...children) {
    const node = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    for (const c of children.flat()) if (c) node.append(c);
    return node;
  }

  // ---------- the object each question is about

  // A matrix as a small grid with brackets, readable at 375 px.
  function matrixGrid(m) {
    const cols = m.rows[0].length;
    const describe = m.rows.map((r) => r.join(', ')).join('; ');
    return el('figure', { class: 'ep-matrix' },
      el('span', { class: 'ep-name' }, `${m.name} =`),
      el('table', { class: 'ep-grid', 'aria-label': `Matrix ${m.name}, ${m.rows.length} by ${cols}: rows ${describe}` },
        el('tbody', {}, m.rows.map((row) => el('tr', {}, row.map((v) => el('td', {}, v)))))));
  }

  const codeBlock = (lines) => el('pre', { class: 'ep-code', tabindex: '0', 'aria-label': 'The code' }, lines.join('\n'));

  function iterationTable(table) {
    return el('table', { class: 'ep-iterates', 'aria-label': 'The first iterates' },
      el('thead', {}, el('tr', {}, table.head.map((h) => el('th', { scope: 'col' }, h)))),
      el('tbody', {}, table.rows.map((row) => el('tr', {}, row.map((v, i) => el(i ? 'td' : 'th', i ? {} : { scope: 'row' }, v))))));
  }

  function contextFor(puzzle) {
    const c = puzzle.context;
    const out = [el('p', { class: 'ep-title' }, c.title)];
    if (c.kind === 'matrix') out.push(el('div', { class: 'ep-matrices' }, c.matrices.map(matrixGrid)));
    if (c.lines) out.push(codeBlock(c.lines));
    if (c.table) out.push(iterationTable(c.table));
    if (c.note) out.push(el('p', { class: 'ep-note' }, c.note));
    return out;
  }

  // ---------- error sparklines: log10 of the measured error at each step

  // All the pictures of one question share one vertical range, so their shapes compare fairly.
  function sparkline(values, label, [LO, HI]) {
    const W = 120;
    const H = 52;
    const pad = 5;
    const x = (i) => pad + (i / Math.max(1, values.length - 1)) * (W - 2 * pad);
    const y = (v) => pad + ((HI - Math.max(LO, Math.min(HI, v))) / (HI - LO || 1)) * (H - 2 * pad);
    return svg('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, class: 'ep-spark', role: 'img', 'aria-label': label },
      svg('line', { x1: pad, y1: H - pad, x2: W - pad, y2: H - pad, class: 'ep-axis' }),
      svg('line', { x1: pad, y1: pad, x2: pad, y2: H - pad, class: 'ep-axis' }),
      svg('polyline', { points: values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' '), class: 'ep-line' }));
  }

  // ---------- the choices

  function choiceButton(i, puzzle, play, content, label) {
    const tried = play.answers.includes(i);
    const reveal = play.done && i === puzzle.answer;
    return el('li', {}, el('button', {
      type: 'button',
      class: `ep-option${reveal ? ' is-answer' : tried ? ' tried' : ''}`,
      disabled: play.done || tried,
      'aria-label': `${label}${reveal ? ', the answer' : tried ? ', already tried' : ''}`,
      onclick: () => play.submit(i),
    }, content));
  }

  function choicesFor(puzzle, play) {
    const k = puzzle.kind;
    if (k === 'order') return orderChoices(puzzle, play);
    const all = k === 'spark' ? puzzle.choices.flatMap((c) => c.spark) : [];
    const range = all.length ? [Math.min(...all) - 0.5, Math.max(...all) + 0.5] : null;
    const items = puzzle.choices.map((c, i) => {
      if (k === 'version') {
        return choiceButton(i, puzzle, play, [el('span', { class: 'ep-choice-label' }, c.label), el('pre', { class: 'ep-choice-code' }, c.lines.join('\n'))], `${c.label}: ${c.lines.join(' ')}`);
      }
      if (k === 'spark') {
        return choiceButton(i, puzzle, play, [sparkline(c.spark, `Error picture: ${c.label}`, range), el('span', { class: 'ep-choice-label' }, c.label)], c.label);
      }
      return choiceButton(i, puzzle, play, el('span', { class: 'ep-choice-label' }, c.label), c.label);
    });
    const layout = k === 'spark' ? ' ep-grid2' : k === 'yesno' || k === 'version' ? ' ep-pair' : '';
    const list = el('ul', { class: `ep-options${layout}`, 'aria-label': 'Choices' }, items);
    if (k !== 'spark') return list;
    return el('div', {}, list, el('p', { class: 'ep-note' }, 'Each picture plots log₁₀ of the measured error, step by step, from a real run of an iteration.'));
  }

  // Tap in order (Unlimited): tap the snippets from most to least accurate; checked once all are placed.
  function orderChoices(puzzle, play) {
    const picked = [];
    const wrap = el('div', { class: 'ep-order' });
    const draw = () => {
      wrap.replaceChildren(
        el('ol', { class: 'ep-order-list' }, puzzle.choices.map((c, i) => {
          const place = picked.indexOf(i);
          const belongs = play.done ? puzzle.answer.indexOf(i) : -1;
          return el('li', {}, el('button', {
            type: 'button',
            class: `ep-snippet${place >= 0 ? ' placed' : ''}${play.done ? ' done' : ''}`,
            disabled: play.done || place >= 0,
            'aria-label': `${c.title}: ${c.lines.join(' ')}${place >= 0 ? `, placed ${place + 1}` : ''}${play.done ? `, belongs ${belongs + 1}` : ''}`,
            onclick: () => {
              picked.push(i);
              if (picked.length === puzzle.choices.length) play.submit([...picked]);
              else draw();
            },
          },
          el('span', { class: 'ep-place' }, play.done ? String(belongs + 1) : place >= 0 ? String(place + 1) : '·'),
          el('span', { class: 'ep-snippet-body' }, el('span', { class: 'ep-choice-label' }, c.title), el('pre', {}, c.lines.join('\n')))));
        })),
        !play.done && picked.length > 0 && el('button', { type: 'button', class: 'fables-button secondary', onclick: () => { picked.length = 0; draw(); } }, 'Start over'));
    };
    draw();
    return wrap;
  }

  const NOTICE = 'The puzzles and their answers are open content, and you are welcome to browse them; reading ahead will spoil your own fun. Because the answers are public, use puzzle results for grading with caution.';

  Fables.start({
    game: {
      id: 'epsilonfables',
      name: 'EpsilonFables',
      tagline: 'How many digits can you trust?',
      icon: 'icons/icon.svg',
      color: '#4d7c0f',
      colorDark: '#bef264',
      year: 2026,
      maxAttempts: 2,
      url: 'https://collegeville.github.io/EpsilonFables/',
      feedbackUrl: 'https://github.com/Collegeville/EpsilonFables/issues/new?title=Puzzle%20{id}%20({serial})', // problem reports, from every puzzle
      version: window.EPSILONFABLES_BANK.version, // stamped by the publish; none when opened from disk
      conceptLabels: {
        shapes: 'Shapes and rank',
        precision: 'Floating-point basics',
        cancellation: 'Cancellation and order',
        conditioning: 'Conditioning',
        stability: 'Stability',
        convergence: 'Convergence',
        capstone: 'Capstones',
      },
      help: `
        <h2>How to play</h2>
        <p>Each day brings one object, a small matrix, a line or two of NumPy, or a few steps of an iteration, and two or three questions about it, answered in turn:</p>
        <ul>
          <li><strong>Shape:</strong> what shape is the result, what is the rank, is it invertible?</li>
          <li><strong>Precision:</strong> is this exact, what does the computer actually return, how many digits survive?</li>
          <li><strong>Conditioning:</strong> if the input changes a little, how much can the answer change?</li>
          <li><strong>Stability:</strong> two ways to compute the same thing: which is safe, and where does the other fail?</li>
          <li><strong>Convergence:</strong> does it settle, oscillate, diverge or stall, and how fast?</li>
        </ul>
        <p>Every answer is a tap: yes or no, a value from a few choices, the safer of two versions, a picture of the error, or (in Unlimited) three formulas in order. Two tries per question.</p>
        <p>The week climbs: Monday shapes and rank (one linear algebra course is enough), Tuesday floating-point basics, Wednesday cancellation and the order of a sum, Thursday conditioning, Friday stability, Saturday convergence, and a Sunday capstone that mixes them.</p>
        <p><strong>How things are counted.</strong> Correct digits are −log₁₀ of the relative error, rounded down. Condition numbers are in the 2-norm. Every question names its floating-point format (float64, float32, float16, bfloat16), and every operation is rounded to it, round to nearest, ties to even.</p>
        <p>Nothing is asserted: every answer and every number in an explanation was computed, with exact or 60-digit arithmetic for the true values.</p>
        <p>${NOTICE}</p>`,
      about: `
        <h2>Why these puzzles</h2>
        <p>EpsilonFables is a daily puzzle about the instincts of numerical analysis: will this matrix behave, how many digits can I trust, which formula is safe in floating point, and will this iteration settle? Machine epsilon, the gap between 1 and the next number a computer can store, is at the heart of almost every one.</p>
        <h2>Why now</h2>
        <p>AI tools now write numerical code and give numerical answers quickly and confidently. A number with sixteen digits printed is not a number with sixteen digits right. Checking it takes judgment: about rounding, cancellation, conditioning and convergence, and about the format the arithmetic was done in.</p>
        <p>A small residual does not mean a small error.</p>
        <h2>What you'll learn</h2>
        <ol>
          <li><strong>Shapes and rank:</strong> what a product looks like, and when a matrix can be inverted.</li>
          <li><strong>Floating point:</strong> what float64, float32, float16 and bfloat16 can and cannot hold.</li>
          <li><strong>Cancellation:</strong> how subtracting nearly equal numbers, and adding in the wrong order, loses digits.</li>
          <li><strong>Conditioning:</strong> how much a problem magnifies small changes, and what that costs in digits.</li>
          <li><strong>Stability:</strong> how to choose a formula that keeps its digits.</li>
          <li><strong>Convergence:</strong> when an iteration settles, and how fast.</li>
        </ol>
        <h2>Open answers</h2>
        <p>${NOTICE}</p>`,
    },

    bank: window.EPSILONFABLES_BANK,
    conceptOf: (p, day) => p.concept ?? day?.concepts?.[0] ?? null,

    render(puzzle, area, play) {
      area.append(...contextFor(puzzle), el('p', { class: 'ep-prompt' }, puzzle.prompt), choicesFor(puzzle, play));
    },

    check(puzzle, answer) {
      if (puzzle.kind === 'order') {
        const right = answer.filter((v, i) => v === puzzle.answer[i]).length;
        if (right === answer.length) return { correct: true, mark: 'hit' };
        return { correct: false, mark: right > 0 ? 'near' : 'miss' };
      }
      return answer === puzzle.answer ? { correct: true, mark: 'hit' } : { correct: false, mark: 'miss' };
    },
  });
})();
