// ==================================================
// THEME (light / dark)
// Loaded in <head>, so the right theme is set before the page is drawn.
// ==================================================
(function () {
    var saved = null;
    try { saved = localStorage.getItem('shardmind_theme'); } catch (e) {}
    var prefersLight = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
    document.documentElement.dataset.theme = saved || (prefersLight ? 'light' : 'dark');
})();

function toggleTheme() {
    var next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('shardmind_theme', next); } catch (e) {}
    updateThemeToggle();
}

// Buttons show the theme you would switch TO
function updateThemeToggle() {
    var light = document.documentElement.dataset.theme === 'light';
    var de = typeof currentLang === 'undefined' || currentLang === 'de';
    var text = light ? (de ? 'Dunkel' : 'Dark') : (de ? 'Hell' : 'Light');
    document.querySelectorAll('[data-theme-toggle]').forEach(function (btn) {
        var use = btn.querySelector('use');
        if (use) use.setAttribute('href', light ? '#i-moon' : '#i-sun');
        var label = btn.querySelector('.theme-label');
        if (label) label.textContent = text;
        btn.setAttribute('aria-label', (de ? 'Farbschema: ' : 'Color scheme: ') + text);
        btn.title = text;
    });
}
document.addEventListener('DOMContentLoaded', updateThemeToggle);
