// Shared language support for the pages embedded in Grafana (/control, /data, /quiz, /recovery).
// The language comes from ?lang= (each Grafana dashboard opens its pages with its own language), then the last choice
// in this browser, then Vietnamese. Switching language inside an embedded page switches the whole dashboard.
window.I18N = (() => {
  let lang = "vi";
  try { lang = new URLSearchParams(location.search).get("lang") || localStorage.getItem("fldna-lang") || "vi"; } catch (e) {}
  if (lang !== "en") lang = "vi";
  try { localStorage.setItem("fldna-lang", lang); } catch (e) {}
  document.documentElement.lang = lang;
  const DASH = { vi: "http://localhost:3000/d/fldna-main", en: "http://localhost:3000/d/fldna-main-en" };
  const embedded = window.top !== window;

  function switchTo(l) {
    try { localStorage.setItem("fldna-lang", l); } catch (e) {}
    if (embedded) {
      try { window.top.location.href = DASH[l]; return; } catch (e) { /* fall through */ }
      window.open(DASH[l], "_top");
    } else {
      const u = new URL(location.href); u.searchParams.set("lang", l); location.href = u.toString();
    }
  }

  const en = lang === "en";
  const locale = en ? "en-US" : "vi-VN";
  // Values that come from the backend in Vietnamese, mapped by key or by text.
  const TYPE = { CASH_OUT: ["Rút tiền", "Cash-out"], TRANSFER: ["Chuyển khoản", "Transfer"], PAYMENT: ["Thanh toán", "Payment"],
    CASH_IN: ["Nạp tiền", "Cash-in"], DEBIT: ["Ghi nợ", "Debit"] };
  const TEXT_EN = {
    "Thời điểm (giờ thứ)": "Time (hour)", "Loại giao dịch": "Transaction type", "Số tiền": "Amount",
    "Số dư người gửi, trước": "Sender balance, before", "Số dư người gửi, sau": "Sender balance, after",
    "Số dư người nhận, trước": "Recipient balance, before", "Số dư người nhận, sau": "Recipient balance, after",
    "Số dư người gửi giảm": "Sender balance decrease", "Số dư người nhận tăng": "Recipient balance increase",
    "TabLeak thường": "plain TabLeak", "co nhiễu James–Stein": "James–Stein shrinkage", "giải mã hậu nghiệm DNA": "DNA posterior decoding",
    "chuẩn": "standard", "bình phương tối thiểu": "least squares",
    "FedAvg không bảo vệ": "FedAvg, unprotected", "FedAvg + đột biến DNA": "FedAvg + DNA mutation",
    "FedAvg + Gaussian DP": "FedAvg + Gaussian DP", "Tự huấn luyện": "Local only",
    // backend error messages
    "cơ chế phải là dna, dp hoặc unprotected": "protection must be dna, dp or unprotected",
    "p hoặc số vòng không phải là số": "p or the number of rounds is not a number",
    "p phải nằm trong 0 đến 0,7": "p must be between 0 and 0.7",
    "số vòng phải từ 1 đến 200": "rounds must be between 1 and 200",
    "dữ liệu gửi lên không hợp lệ": "invalid request body",
    "giao dịch hoặc p không phải là số": "transaction or p is not a number",
    "giao dịch phải từ 1 đến 39": "transaction must be between 1 and 39",
    "đang chạy một lượt khôi phục, đợi lượt đó xong": "a recovery run is in progress, wait for it to finish",
    "số giao dịch phải từ 1 đến 1000": "number of transactions must be between 1 and 1000",
    "số giao dịch hoặc seed không phải là số nguyên": "number of transactions or seed is not an integer",
    "seed phải là số nguyên không âm": "seed must be a non-negative integer",
    "số dòng phải là số nguyên": "row number must be an integer",
    "yêu cầu chạy không hợp lệ": "invalid run request",
  };
  for (const [k, [vi, e]] of Object.entries(TYPE)) TEXT_EN[vi] = e;

  function tr(s) {   // backend text -> current language (unknown text is shown as is)
    if (!en || typeof s !== "string") return s;
    if (TEXT_EN[s]) return TEXT_EN[s];
    const m = s.match(/^dòng (\d+) không thuộc test 2/);
    if (m) return `row ${m[1]} is not in test 2 (it may belong to train, validation, the thesis test or the unused part)`;
    return s;
  }
  const type = (code) => (TYPE[code] || [code, code])[en ? 1 : 0];
  const num = (n, d = 0) => n == null || !Number.isFinite(Number(n)) ? "–"
    : Number(n).toLocaleString(locale, { minimumFractionDigits: d, maximumFractionDigits: d });
  const dec = (x, d = 2) => en ? Number(x).toFixed(d) : Number(x).toFixed(d).replace(".", ",");

  function toggle(el) {   // renders a "Tiếng Việt | English" switch into el
    el.classList.add("radio", "lang");
    el.innerHTML = `<button data-l="vi" class="${en ? "" : "on"}">Tiếng Việt</button><button data-l="en" class="${en ? "on" : ""}">English</button>`;
    el.querySelectorAll("button").forEach((b) => (b.onclick = () => { if (b.dataset.l !== lang) switchTo(b.dataset.l); }));
  }
  function statics(dict) {   // English for the fixed Vietnamese text of a page: exact matches of text nodes and attributes
    if (!en) return;
    const look = (t) => { const k = t.trim(); return k && dict[k] ? t.replace(k, dict[k]) : null; };
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) { const r = look(n.nodeValue); if (r) n.nodeValue = r; }
    document.querySelectorAll("[title],[placeholder]").forEach((el) => {
      for (const a of ["title", "placeholder"]) { const v = el.getAttribute(a); const r = v && look(v); if (r) el.setAttribute(a, r); }
    });
    if (dict[document.title]) document.title = dict[document.title];
  }
  return { lang, en, locale, switchTo, tr, type, num, dec, toggle, statics, pick: (vi, e) => (en ? e : vi) };
})();
