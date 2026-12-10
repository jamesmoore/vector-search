const results = document.querySelector(".results");
const toggle = document.querySelector(".view-toggle");
if (results && toggle) {
  toggle.hidden = false;
  toggle.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-view]");
    if (!button) return;
    results.dataset.view = button.dataset.view;
    document.cookie = `view=${button.dataset.view}; path=/; max-age=31536000; samesite=lax`;
    for (const option of toggle.querySelectorAll("button[data-view]")) {
      option.setAttribute("aria-pressed", String(option === button));
    }
  });
}
