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
  if (!script) return;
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
    // A root page written by docs/build_historical_versions.py only redirects back to an
    // archived release, so it counts as missing from the latest documentation.
    fetch(target)
      .then(function (r) { return r.ok ? r.text() : ""; })
      .then(function (text) {
        var real = text && text.indexOf("<!-- archived-page redirect -->") === -1;
        window.location.href = real ? target : home;
      })
      .catch(function () { window.location.href = home; });
  }

  function render(data) {
    var versions = data.versions && data.versions.length ? data.versions : [{ label: "latest", path: "" }];
    if (!window.location.href.startsWith(root)) return;
    var here = currentVersion(versions);
    if (!here.version) return;

    function selector(id, page) {
      var wrap = document.createElement("div");
      wrap.className = "adcs-version-switcher";
      var label = document.createElement("label");
      label.textContent = "Documentation version";
      label.htmlFor = id;
      var select = document.createElement("select");
      select.id = id;
      versions.forEach(function (v, i) {
        var option = document.createElement("option");
        option.value = String(i);
        option.textContent = v.label;
        option.selected = v === here.version;
        select.appendChild(option);
      });
      select.addEventListener("change", function () { go(versions[Number(select.value)], page); });
      wrap.appendChild(label);
      wrap.appendChild(select);
      return wrap;
    }

    var oldSidebar = document.getElementById("adcs-version-select");
    if (oldSidebar) oldSidebar.parentElement.remove();
    var sidebarSelector = selector("adcs-version-select", here.page);
    var search = document.querySelector(".sidebar-search-container");
    if (search) search.insertAdjacentElement("afterend", sidebarSelector);
    else document.body.prepend(sidebarSelector);

    var homeSlot = document.getElementById("adcs-home-version-selector");
    if (homeSlot) homeSlot.replaceChildren(selector("adcs-home-version-select", "index.html"));

    var latest = versions.filter(function (v) { return !v.path; })[0];
    var oldBanner = document.querySelector(".adcs-version-banner");
    if (oldBanner) oldBanner.remove();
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

  ready(function () { render({ versions: [{ label: "latest", path: "" }] }); });
  if (window.fetch) {
    fetch(new URL("versions.json", root).href, { cache: "no-cache" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (data) { if (data) ready(function () { render(data); }); })
      .catch(function () {});
  }
})();
