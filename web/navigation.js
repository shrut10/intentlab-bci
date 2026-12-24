// Leave the original links visible if scripts are unavailable.
(() => {
  const header = document.querySelector("body > .site-header, body > .report-nav");
  const links = header?.querySelector("nav");
  if (!links) return;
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
