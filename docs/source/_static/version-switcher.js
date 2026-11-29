// Documentation version switcher.
//
// The site is laid out as
//   <root>/                 latest documentation (this build)
//   <root>/v0.2.0/ ...      one directory per release, built from that tag
//   <root>/versions.json    the list below, written by docs/build_historical_versions.py
//
// Every page, including the archived releases, loads this one file from
// <root>/_static/, so the root is the directory above this script.
(function () {
  "use strict";

  var script = document.currentScript;
  if (!script || !window.fetch) return;
  var root = new URL("..", script.src).href;

  function ready(fn) {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", fn);
    else fn();
  }

  function currentVersion(versions) {
    var rel = window.location.href.slice(root.length);
    var archived = versions.filter(function (v) { return v.path && rel.indexOf(v.path) === 0; });
    var current = archived[0] || versions.filter(function (v) { return !v.path; })[0];
    return { version: current, page: rel.slice(current ? current.path.length : 0).split("#")[0] };
  }

  function go(version, page) {
    var target = new URL(version.path + page, root).href;
    var home = new URL(version.path, root).href;
    // Stay on the same page if it exists in the other version, otherwise open its home page.
    fetch(target, { method: "HEAD" })
      .then(function (r) { window.location.href = r.ok ? target : home; })
      .catch(function () { window.location.href = home; });
  }

  function render(data) {
    var versions = data.versions || [];
    if (versions.length < 2 || !window.location.href.startsWith(root)) return;
    var here = currentVersion(versions);
    if (!here.version) return;

    var wrap = document.createElement("div");
    wrap.className = "adcs-version-switcher";
    var label = document.createElement("label");
    label.textContent = "Version";
    label.htmlFor = "adcs-version-select";
    var select = document.createElement("select");
    select.id = "adcs-version-select";
    versions.forEach(function (v, i) {
      var option = document.createElement("option");
      option.value = String(i);
      option.textContent = v.label;
      option.selected = v === here.version;
      select.appendChild(option);
    });
    select.addEventListener("change", function () { go(versions[Number(select.value)], here.page); });
    wrap.appendChild(label);
    wrap.appendChild(select);

    var brand = document.querySelector(".sidebar-brand");
    if (brand) brand.insertAdjacentElement("afterend", wrap);
    else document.body.prepend(wrap);

    var latest = versions.filter(function (v) { return !v.path; })[0];
    if (latest && here.version !== latest) {
      var banner = document.createElement("div");
      banner.className = "adcs-version-banner";
      var link = document.createElement("a");
      link.href = new URL(here.page, root).href;
      link.textContent = "latest documentation";
      link.addEventListener("click", function (e) { e.preventDefault(); go(latest, here.page); });
      banner.append("You are reading the documentation for release " + here.version.label + ". See the ", link, ".");
      var content = document.querySelector("article[role=main]") || document.querySelector("article") ||
        document.querySelector("main") || document.body;
      content.prepend(banner);
    }
  }

  fetch(new URL("versions.json", root).href, { cache: "no-cache" })
    .then(function (r) { return r.ok ? r.json() : null; })
    .then(function (data) { if (data) ready(function () { render(data); }); })
    .catch(function () {});
})();
