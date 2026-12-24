// Leave the original links visible if scripts are unavailable.
(() => {
  const header = document.querySelector("body > .site-header, body > .report-nav");
  const links = header?.querySelector("nav");
  if (!links) return;
  // Keep a local section highlighted while scrolling the experiment.
  const sections = Array.from(links.querySelectorAll('a[href^="#"]'), link => ({
    link, section: document.getElementById(link.hash.slice(1)),
  })).filter(({ section }) => section);
  if (sections.length) {
    let current;
    function updateCurrent() {
      const active = sections.filter(({ section }) =>
        section.getBoundingClientRect().top <= window.innerHeight * .35
      ).pop() || sections[0];
      if (current === active.link) return;
      current?.removeAttribute("aria-current");
      current = active.link;
      current.setAttribute("aria-current", "location");
    }
    window.addEventListener("scroll", updateCurrent, { passive: true });
    window.addEventListener("resize", updateCurrent);
    updateCurrent();
  }

  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "menu-toggle";
  links.id = "site-links";
  toggle.setAttribute("aria-controls", links.id);
  const setOpen = open => {
    toggle.textContent = open ? "Close" : "Menu";
    toggle.setAttribute("aria-expanded", String(open));
  };
  setOpen(false);
  links.before(toggle);
  toggle.addEventListener("click", () => setOpen(toggle.getAttribute("aria-expanded") !== "true"));
  links.addEventListener("click", event => {
    if (event.target.closest("a")) setOpen(false);
  });
  header.addEventListener("keydown", event => {
    if (event.key === "Escape" && toggle.getAttribute("aria-expanded") === "true") {
      setOpen(false);
      toggle.focus();
    }
  });
  matchMedia("(min-width: 1100px)").addEventListener("change", () => setOpen(false));
})();
