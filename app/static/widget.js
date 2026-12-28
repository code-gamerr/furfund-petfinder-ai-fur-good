// FurFund Embeddable 1-Line Widget for PetFinder.my Listing Pages
(function () {
  const script = document.currentScript;
  const host = (script && script.dataset.api) || window.location.origin;
  const petName = (script && script.dataset.petName) || "Uncle Boy";
  const riskPct = (script && script.dataset.riskPct) || "71.4";
  const tier = (script && script.dataset.tier) || "CRITICAL";
  const amount = (script && script.dataset.amount) || "5";

  const container = document.createElement("div");
  container.style.cssText =
    "font-family:system-ui,-apple-system,sans-serif;max-width:380px;border:1px solid #e2e8f0;border-radius:14px;padding:16px;background:linear-gradient(135deg,#fff7ed,#ffffff);box-shadow:0 4px 14px rgba(15,23,42,0.08);";
  container.innerHTML =
    '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">' +
    '<span style="font-weight:700;color:#0f172a;font-size:15px;">🐾 FurFund Long-Stay Triage</span>' +
    '<span style="background:#dc2626;color:#fff;font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;">' + tier + ' • ' + riskPct + '% Risk</span>' +
    '</div>' +
    '<p style="margin:0 0 12px;color:#334155;font-size:13px;line-height:1.45;">' +
    '<strong>' + petName + '</strong> is flagged as high risk of staying >100 days in shelter. Your <strong>$' + amount + '</strong> micro-sponsorship is matched 1:1 and protected by ONNX anti-fraud screening.</p>' +
    '<a href="' + host + '/#checkout" target="_blank" style="display:block;text-align:center;background:#ea580c;color:#fff;text-decoration:none;font-weight:700;padding:10px 14px;border-radius:10px;font-size:13px;">Sponsor ' + petName + ' ($' + amount + ' -> $' + (Number(amount)*2) + ' to Shelter)</a>';

  if (script && script.parentNode) {
    script.parentNode.insertBefore(container, script.nextSibling);
  } else {
    document.body.appendChild(container);
  }
})();
