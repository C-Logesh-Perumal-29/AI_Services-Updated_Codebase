/**
 * AIP Documentation — sidebar toggle, tooltip, active nav, persisted state.
 */
(function () {
  "use strict";

  var STORAGE_KEY = "aip-docs-sidebar-collapsed";
  var NAV_ITEMS = [
    { section: "Start", links: [{ href: "0_INDEX_AND_NAVIGATION.html", num: "0", label: "Index & navigation" }] },
    {
      section: "Guides",
      links: [
        { href: "1_AI_OCR_SERVICES_USECASE.html", num: "1", label: "Use cases" },
        { href: "2_ARCHITECTURE_AND_SYSTEM_OVERVIEW.html", num: "2", label: "Architecture" },
        { href: "3_EXTRACTION_PIPELINE_OCR_AND_HYBRID.html", num: "3", label: "OCR pipeline" },
        { href: "4_ACCURACY_SCORING_AND_METHOD_SELECTION.html", num: "4", label: "Accuracy & methods" },
        { href: "5_SINGLE_FILE_API_REFERENCE.html", num: "5", label: "Single-file API" },
        { href: "6_BATCH_PROCESSING_API_REFERENCE.html", num: "6", label: "Batch API" },
        { href: "7_TEMPLATE_METADATA_AND_AUTHENTICATION.html", num: "7", label: "Templates & auth" },
        { href: "8_CONFIGURATION_ENVIRONMENT_AND_LIMITS.html", num: "8", label: "Config & limits" },
        { href: "9_VALIDATIONS_FOLDER_STRUCTURE_AND_PATHS.html", num: "9", label: "Paths & validation" },
        { href: "10_UTILITIES_TOKENS_COMPRESSION_AND_DOCX.html", num: "10", label: "Utilities" },
        { href: "11_LIBRARIES_LICENSING_AND_DEPENDENCIES.html", num: "11", label: "Libraries & license" },
        { href: "12_LOGGING_METRICS_AND_OBSERVABILITY.html", num: "12", label: "Logs & metrics" },
        { href: "13_PRODUCTION_READINESS_SUMMARY.html", num: "13", label: "Production readiness" },
        { href: "14_STATUS_API_FUNCTIONALITY.html", num: "14", label: "Status API" },
      ],
    },
  ];

  var TOGGLE_ICON =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">' +
    '<path d="M3 6h18M3 12h18M3 18h18"/>' +
    "</svg>";

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function currentPage() {
    var path = window.location.pathname || "";
    var file = path.split("/").pop() || window.location.href.split("/").pop() || "";
    if (file.indexOf("?") !== -1) file = file.split("?")[0];
    if (!file || file === "") return "0_INDEX_AND_NAVIGATION.html";
    return file;
  }

  function buildSidebarHtml() {
    var page = currentPage();
    var html = "";
    NAV_ITEMS.forEach(function (group) {
      html += '<p class="nav-section-label">' + group.section + "</p>";
      group.links.forEach(function (link) {
        var active = link.href === page ? " active" : "";
        html +=
          '<a href="' +
          link.href +
          '" class="nav-link' +
          active +
          '" aria-label="' +
          escapeHtml(link.label) +
          '">' +
          '<span class="nav-num">' +
          link.num +
          "</span>" +
          '<span class="nav-label">' +
          escapeHtml(link.label) +
          "</span>" +
          '<span class="nav-tooltip" role="tooltip">' +
          escapeHtml(link.label) +
          "</span></a>";
      });
    });
    return html;
  }

  function wrapContentHero() {
    var main = document.querySelector(".doc-content") || document.querySelector("main.content");
    if (!main) return;
    var h1 = main.querySelector(":scope > h1");
    if (!h1 || main.querySelector(".page-hero")) return;
    var hero = document.createElement("div");
    hero.className = "page-hero";
    var muted = h1.nextElementSibling;
    if (muted && muted.classList && muted.classList.contains("muted")) {
      hero.appendChild(h1);
      hero.appendChild(muted);
    } else {
      hero.appendChild(h1);
    }
    main.insertBefore(hero, main.firstChild);
  }

  function wrapTables() {
    document.querySelectorAll("main.content table, .doc-content table").forEach(function (table) {
      if (table.parentElement && table.parentElement.classList.contains("table-wrap")) return;
      var wrap = document.createElement("div");
      wrap.className = "table-wrap";
      table.parentNode.insertBefore(wrap, table);
      wrap.appendChild(table);
    });
  }

  function enhanceCallouts() {
    document.querySelectorAll(".callout").forEach(function (el) {
      if (!el.classList.contains("card")) el.classList.add("card");
    });
  }

  function setTopbarTitle() {
    var el = document.getElementById("topbar-title");
    var crumb = document.getElementById("topbar-breadcrumb");
    if (!el) return;
    var h1 = document.querySelector(".page-hero h1, main.content > h1, .doc-content > h1");
    var title = h1 ? h1.textContent.trim() : document.title.replace(/ — AIP Documentation$/, "");
    el.textContent = title;
    if (crumb) crumb.textContent = "AIP Documentation";
  }

  function updateTooltip(collapsed, mobile) {
    var btn = document.getElementById("sidebar-toggle");
    if (!btn) return;
    var tip = btn.querySelector(".toggle-tooltip");
    if (!tip) return;
    var app = document.getElementById("doc-app");
    if (mobile && app && app.classList.contains("sidebar-mobile-open")) {
      tip.textContent = "Close navigation menu";
    } else if (mobile) {
      tip.textContent = "Open navigation menu";
    } else if (collapsed) {
      tip.textContent = "Expand sidebar";
    } else {
      tip.textContent = "Collapse sidebar";
    }
  }

  function isMobile() {
    return window.matchMedia("(max-width: 900px)").matches;
  }

  function initShell() {
    var legacyLayout = document.querySelector(".layout");
    var existingApp = document.getElementById("doc-app");
    if (existingApp) return existingApp;

    var main =
      document.querySelector("main.content") ||
      (legacyLayout && legacyLayout.querySelector("main.content"));
    if (!main) return null;

    var app = document.createElement("div");
    app.className = "doc-app";
    app.id = "doc-app";

    var backdrop = document.createElement("div");
    backdrop.className = "sidebar-backdrop";
    backdrop.id = "sidebar-backdrop";

    var sidebar = document.createElement("aside");
    sidebar.className = "sidebar";
    sidebar.id = "sidebar";
    sidebar.setAttribute("aria-label", "Documentation navigation");
    sidebar.innerHTML =
      '<div class="sidebar-header">' +
      '<div class="sidebar-header-inner">' +
      '<a href="0_INDEX_AND_NAVIGATION.html" class="sidebar-logo">' +
      '<span class="logo-icon" aria-hidden="true">◇</span>' +
      '<span class="logo-text"><span class="logo-title">AIP Docs</span>' +
      '<span class="logo-sub">CV_Insight · LP-AI</span></span></a>' +
      '<button type="button" class="sidebar-toggle" id="sidebar-toggle" aria-expanded="true" aria-controls="sidebar">' +
      TOGGLE_ICON +
      '<span class="toggle-tooltip" role="tooltip">Collapse sidebar</span></button>' +
      "</div></div>" +
      '<div class="sidebar-scroll" id="sidebar-nav">' +
      buildSidebarHtml() +
      "</div>";

    var docMain = document.createElement("div");
    docMain.className = "doc-main";

    var topbar = document.createElement("header");
    topbar.className = "doc-topbar";
    topbar.innerHTML =
      '<div class="topbar-meta">' +
      '<span class="topbar-breadcrumb" id="topbar-breadcrumb">AIP Documentation</span>' +
      '<span class="topbar-title" id="topbar-title"></span></div>';

    main.classList.add("doc-content");

    if (legacyLayout) {
      var oldNav = legacyLayout.querySelector("nav.sidebar");
      if (oldNav) oldNav.remove();
      legacyLayout.replaceWith(app);
    } else {
      document.body.insertBefore(app, main);
      main.remove();
    }

    docMain.appendChild(topbar);
    docMain.appendChild(main);
    app.appendChild(backdrop);
    app.appendChild(sidebar);
    app.appendChild(docMain);

    return app;
  }

  function setupCollapsedNavTooltips() {
    document.querySelectorAll(".sidebar .nav-link").forEach(function (link) {
      if (link.dataset.tipBound === "1") return;
      link.dataset.tipBound = "1";
      var tip = link.querySelector(".nav-tooltip");
      if (!tip) return;

      function showTip() {
        var app = document.getElementById("doc-app");
        if (!app || !app.classList.contains("sidebar-collapsed") || isMobile()) return;
        var rect = link.getBoundingClientRect();
        tip.classList.add("is-visible");
        tip.style.position = "fixed";
        tip.style.left = rect.right + 10 + "px";
        tip.style.top = rect.top + rect.height / 2 + "px";
        tip.style.transform = "translateY(-50%)";
      }

      function hideTip() {
        tip.classList.remove("is-visible");
        tip.style.position = "";
        tip.style.left = "";
        tip.style.top = "";
        tip.style.transform = "";
      }

      link.addEventListener("mouseenter", showTip);
      link.addEventListener("focus", showTip);
      link.addEventListener("mouseleave", hideTip);
      link.addEventListener("blur", hideTip);
    });
  }

  function applyCollapsed(app, collapsed) {
    if (collapsed) {
      app.classList.add("sidebar-collapsed");
    } else {
      app.classList.remove("sidebar-collapsed");
      document.querySelectorAll(".nav-tooltip.is-visible").forEach(function (tip) {
        tip.classList.remove("is-visible");
        tip.style.position = "";
        tip.style.left = "";
        tip.style.top = "";
        tip.style.transform = "";
      });
    }
    var btn = document.getElementById("sidebar-toggle");
    if (btn) btn.setAttribute("aria-expanded", collapsed ? "false" : "true");
    updateTooltip(collapsed, isMobile());
  }

  function migrateToggleIntoSidebar() {
    var header = document.querySelector(".sidebar-header");
    var btn = document.getElementById("sidebar-toggle");
    if (!header || !btn) return;

    var inner = header.querySelector(".sidebar-header-inner");
    if (!inner) {
      inner = document.createElement("div");
      inner.className = "sidebar-header-inner";
      var logo = header.querySelector(".sidebar-logo");
      if (logo) inner.appendChild(logo);
      header.appendChild(inner);
    }

    if (btn.closest(".doc-topbar") || !inner.contains(btn)) {
      inner.appendChild(btn);
    }
  }

  function init() {
    var app = initShell();
    if (!app) return;
    migrateToggleIntoSidebar();

    var navEl = document.getElementById("sidebar-nav");
    if (navEl) navEl.innerHTML = buildSidebarHtml();

    var collapsed = false;
    try {
      collapsed = localStorage.getItem(STORAGE_KEY) === "1";
    } catch (e) {}

    if (isMobile()) {
      app.classList.remove("sidebar-collapsed");
    } else if (collapsed) {
      applyCollapsed(app, true);
    }

    var btn = document.getElementById("sidebar-toggle");
    var backdrop = document.getElementById("sidebar-backdrop");

    function toggle() {
      if (isMobile()) {
        app.classList.toggle("sidebar-mobile-open");
        var open = app.classList.contains("sidebar-mobile-open");
        if (btn) btn.setAttribute("aria-expanded", open ? "true" : "false");
        updateTooltip(!open, true);
        return;
      }
      collapsed = !app.classList.contains("sidebar-collapsed");
      applyCollapsed(app, collapsed);
      try {
        localStorage.setItem(STORAGE_KEY, collapsed ? "1" : "0");
      } catch (e) {}
    }

    if (btn) btn.addEventListener("click", toggle);
    if (backdrop) {
      backdrop.addEventListener("click", function () {
        app.classList.remove("sidebar-mobile-open");
        updateTooltip(app.classList.contains("sidebar-collapsed"), true);
      });
    }

    window.addEventListener("resize", function () {
      if (!isMobile()) {
        app.classList.remove("sidebar-mobile-open");
        try {
          collapsed = localStorage.getItem(STORAGE_KEY) === "1";
        } catch (e) {}
        applyCollapsed(app, collapsed);
      } else {
        app.classList.remove("sidebar-collapsed");
        updateTooltip(!app.classList.contains("sidebar-mobile-open"), true);
      }
    });

    wrapContentHero();
    wrapTables();
    enhanceCallouts();
    setTopbarTitle();
    setupCollapsedNavTooltips();
    updateTooltip(app.classList.contains("sidebar-collapsed"), isMobile());

    if (window.mermaid && typeof window.mermaid.run === "function") {
      try {
        window.mermaid.run({ querySelector: ".mermaid" });
      } catch (e) {}
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
