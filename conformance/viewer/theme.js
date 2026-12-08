// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
(function () {
  var THEME_COOKIE = 'conformance_theme';

  function readCookie(name) {
    var parts = String(document.cookie || '').split(';');
    for (var i = 0; i < parts.length; i++) {
      var kv = parts[i].split('=');
      if (kv[0].trim() === name) { return decodeURIComponent((kv[1] || '').trim()); }
    }
    return null;
  }
  // localStorage backs the cookie because a `file://` page cannot set one — the rendered
  // HTML is opened both ways (served over http, and straight off disk), and a preference
  // that silently forgets itself in one of them is worse than no preference.
  function readStored() {
    try { return window.localStorage.getItem(THEME_COOKIE); } catch (e) { return null; }
  }
  function currentTheme() {
    var t = readCookie(THEME_COOKIE) || readStored();
    return t === 'dark' || t === 'light' ? t : 'light';
  }
  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    // 1 year, path=/ so it holds for every rendered page in the tree.
    document.cookie = THEME_COOKIE + '=' + theme + ';path=/;max-age=31536000;samesite=lax';
    try { window.localStorage.setItem(THEME_COOKIE, theme); } catch (e) { /* private mode */ }
  }
  // Apply before the table is built so there is no flash of the wrong theme.
  applyTheme(currentTheme());
  document.addEventListener('click', function (e) {
    var b = e.target && e.target.closest ? e.target.closest('[data-theme-toggle]') : null;
    if (!b) { return; }
    applyTheme(currentTheme() === 'dark' ? 'light' : 'dark');
  }, false);
})();
