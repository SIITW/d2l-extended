// Render Mermaid diagrams from ```mermaid / ~~~mermaid fences.
// Supports MkDocs Material instant navigation via document$.
function renderD2LMermaid() {
  if (typeof mermaid === "undefined") return;
  const nodes = document.querySelectorAll(".mermaid");
  if (!nodes.length) return;
  try {
    if (!renderD2LMermaid.initialized) {
      const dark = document.body.getAttribute("data-md-color-scheme") === "slate";
      mermaid.initialize({
        startOnLoad: false,
        theme: dark ? "dark" : "default",
        securityLevel: "loose",
        flowchart: { htmlLabels: true, useMaxWidth: true }
      });
      renderD2LMermaid.initialized = true;
    }
    mermaid.run({ querySelector: ".mermaid" });
  } catch (err) {
    console.error("Mermaid render failed:", err);
  }
}

if (typeof document$ !== "undefined") {
  document$.subscribe(function () {
    renderD2LMermaid();
  });
} else {
  document.addEventListener("DOMContentLoaded", renderD2LMermaid);
}
