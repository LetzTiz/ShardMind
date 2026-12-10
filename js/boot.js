// IMMEDIATE: If init() somehow fails, show login after 3s
(function() {
    var t = setTimeout(function() {
        var ls = document.getElementById('loading-screen');
        if (ls) ls.style.display = 'none';
        var lp = document.getElementById('login-page');
        if (lp) lp.style.display = '';
        console.log('[ShardMind] Emergency: loading screen forced hidden by inline script');
    }, 3000);
    window.__smLoadingTimer = t;
})();
