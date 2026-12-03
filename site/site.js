/* Shared Tenon site interactions: copy buttons, accessible ARIA tabs, filter search, scrollspy */

document.querySelectorAll("[data-copy]").forEach((button) => {
  const code = document.getElementById(button.dataset.copy);
  if (!code) return;

  const label = button.textContent;
  let reset;
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Selected";
    }
    clearTimeout(reset);
    reset = setTimeout(() => { button.textContent = label; }, 1800);
  });
});

/* Accessible ARIA Tabs with roving tabindex + keyboard navigation */
document.querySelectorAll("[data-tabs]").forEach((shell) => {
  const tabs = Array.from(shell.querySelectorAll(':scope > [role="tablist"] [role="tab"], :scope > .tab-bar [role="tab"], :scope > .demo-tabs [role="tab"]'));
  if (!tabs.length) return;

  function activate(targetTab, focus) {
    tabs.forEach((tab) => {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      const panelId = tab.getAttribute("aria-controls");
      const panel = panelId ? document.getElementById(panelId) : null;
      if (panel) panel.hidden = !active;
    });
    if (focus) targetTab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activate(tab, false));
    tab.addEventListener("keydown", (e) => {
      let next = null;
      if (e.key === "ArrowRight") next = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabs.length - 1;
      if (next !== null) {
        e.preventDefault();
        activate(tabs[next], true);
      }
    });
  });
});

/* Client-side search & category filter for Stdlib / References / Cookbook */
document.querySelectorAll("[data-filter-root]").forEach((root) => {
  const input = root.querySelector("[data-filter-input]");
  const chips = Array.from(root.querySelectorAll("[data-filter-chip]"));
  const items = Array.from(root.querySelectorAll("[data-filter-item]"));
  const counter = root.querySelector("[data-filter-count]");
  let activeCat = "all";

  function apply() {
    const q = (input ? input.value : "").trim().toLowerCase();
    let shown = 0;
    items.forEach((el) => {
      const cat = (el.dataset.category || "").toLowerCase();
      const hay = (el.dataset.search || el.textContent || "").toLowerCase();
      const matchCat = activeCat === "all" || cat.split(/\s+/).includes(activeCat);
      const matchQ = !q || hay.includes(q);
      const visible = matchCat && matchQ;
      el.hidden = !visible;
      if (visible) shown += 1;
    });
    if (counter) {
      counter.textContent = `${shown} of ${items.length} shown`;
    }
  }

  if (input) input.addEventListener("input", apply);
  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      activeCat = (chip.dataset.filterChip || "all").toLowerCase();
      chips.forEach((c) => c.setAttribute("aria-pressed", String(c === chip)));
      apply();
    });
  });
  apply();
});

/* Docs sidebar active section scrollspy */
const asideLinks = Array.from(document.querySelectorAll(".guide-aside nav a[href^='#']"));
if (asideLinks.length && "IntersectionObserver" in window) {
  const sections = asideLinks
    .map((a) => ({ a, el: document.querySelector(a.getAttribute("href")) }))
    .filter((x) => x.el);

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          sections.forEach(({ a, el }) => a.classList.toggle("is-active", el === entry.target));
        }
      }
    },
    { rootMargin: "-15% 0px -70% 0px", threshold: 0 }
  );
  sections.forEach(({ el }) => observer.observe(el));
}

/* Close mobile popover drawer on link click */
const navDrawer = document.getElementById("site-menu");
if (navDrawer) {
  navDrawer.querySelectorAll("a").forEach((a) => {
    a.addEventListener("click", () => {
      if (typeof navDrawer.hidePopover === "function") {
        try { navDrawer.hidePopover(); } catch {}
      }
    });
  });
}
