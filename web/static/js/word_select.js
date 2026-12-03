/* THE clue-word tap rule — one copy, shared by every page whose clue words you can
   tap (2026-12-03). Moved here unchanged from puzzle2.js. Load it BEFORE the page's
   own script. _selectedWords is the one selection: [{el, idx, clean, plain, clueId}]. */
var _selectedWords = [];
// User request 2026-12-02: tap a word -> look it up; tap it again -> it clears;
// tap a NEIGHBOURING word -> it joins the search. User 2026-12-03: "Only words next
// to each other should ever combine" — the selection is always one unbroken run.
//   - tap an unselected word next to the run -> it joins the run
//   - tap an unselected word away from the run -> a new search starts with that word
//   - tap the first or last word of the run -> that word clears
//   - tap a word inside the run -> it and the words after it clear (the run stays unbroken)
// Returns the phrase to look up (selected words in clue order), or '' when none left.
function _toggleWordSelection(span, idx, clean, plain, clueId) {
    _selectedWords.sort(function(a, b) { return a.idx - b.idx; });
    var at = -1;
    for (var i = 0; i < _selectedWords.length; i++) {
        if (_selectedWords[i].idx === idx) { at = i; break; }
    }
    if (at >= 0) {
        // First word: clear just it. Any other: clear it and everything after it.
        var from = (at === 0) ? 0 : at;
        var to = (at === 0) ? 1 : _selectedWords.length;
        _selectedWords.slice(from, to).forEach(function(w) {
            w.el.classList.remove('bg-indigo-200', 'rounded');
        });
        _selectedWords.splice(from, to - from);
    } else {
        var n = _selectedWords.length;
        var touches = n === 0 || idx === _selectedWords[0].idx - 1
                      || idx === _selectedWords[n - 1].idx + 1;
        if (!touches) _clearSelection();
        _selectedWords.push({el: span, idx: idx, clean: clean, plain: plain, clueId: clueId});
        span.classList.add('bg-indigo-200', 'rounded');
    }
    _selectedWords.sort(function(a, b) { return a.idx - b.idx; });
    return _selectedWords.map(function(w) { return w.plain || w.clean; }).join(' ');
}
function _clearSelection() {
    _selectedWords.forEach(function(w) {
        w.el.classList.remove('bg-indigo-200', 'rounded');
    });
    _selectedWords = [];
}
