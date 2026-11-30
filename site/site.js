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

const demo = document.querySelector("[data-demo]");
if (demo) {
  const switcher = demo.querySelector("[data-demo-switch]");
  const buttons = switcher.querySelectorAll("button");
  const value = demo.querySelector("[data-demo-value]");
  const passingResult = demo.querySelector("[data-demo-pass]");
  const failingResult = demo.querySelector("[data-demo-fail]");

  switcher.hidden = false;
  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      const valid = button.dataset.input === "42";
      value.textContent = button.dataset.input;
      passingResult.hidden = !valid;
      failingResult.hidden = valid;
      demo.classList.toggle("demo-invalid", !valid);
      buttons.forEach((option) => {
        option.setAttribute("aria-pressed", String(option === button));
      });
    });
  });
}
