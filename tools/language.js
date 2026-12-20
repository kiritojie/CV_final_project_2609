// The page works offline. Only update the labels so the current data selection stays in place.
let zh = new URLSearchParams(location.search).get("lang") === "zh" || location.hash === "#zh"
const tr = (english, chinese) => zh ? chinese : english

function useLanguages(redraw) {
  const button = document.getElementById("lang")
  const labels = []
  for (const el of document.querySelectorAll("[data-zh], [data-zh-aria], [data-zh-alt]")) {
    for (const [key, attr] of [["zh", "textContent"], ["zhAria", "aria-label"], ["zhAlt", "alt"]]) {
      if (!(key in el.dataset)) continue
      const english = attr === "textContent" ? el.textContent : el.getAttribute(attr)
      labels.push(() => {
        const value = tr(english, el.dataset[key])
        if (attr === "textContent") el.textContent = value
        else el.setAttribute(attr, value)
      })
    }
  }
  function apply() {
    document.documentElement.lang = tr("en", "zh-Hans")
    button.lang = tr("zh-Hans", "en")
    button.textContent = tr("中文", "English")
    for (const label of labels) label()
    redraw()
  }
  button.onclick = () => { zh = !zh; apply() }
  apply()
}
