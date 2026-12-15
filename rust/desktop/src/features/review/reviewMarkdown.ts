// The Review panel's output view and its "Font Settings" (review_dialog.py `_md_to_html`,
// `_get_font_kwargs`, `_on_review_font_changed`, `_reset_font_settings`).

export interface ReviewFont {
  family: string;
  /** pt, 5-36 */
  size: number;
  /** %, 20-300 */
  lineHeight: number;
  color: string;
  /** px, -4..24 */
  headerSpacing: number;
  /** px, 0-24 */
  spacing: number;
  /** px, 0-24 */
  listGap: number;
}

/** PySide6's defaults (`_reset_font_settings`). */
export const REVIEW_FONT_DEFAULTS: ReviewFont = {
  family: "Segoe UI",
  size: 9,
  lineHeight: 100,
  color: "#e0e0e0",
  headerSpacing: 6,
  spacing: 8,
  listGap: 10,
};

/** The config keys PySide6 saves them under. */
export const REVIEW_FONT_KEYS: Record<keyof ReviewFont, string> = {
  family: "review_font_family",
  size: "review_font_size",
  lineHeight: "review_line_height",
  color: "review_font_color",
  headerSpacing: "review_header_spacing",
  spacing: "review_spacing",
  listGap: "review_list_gap",
};

export const REVIEW_FONT_RANGES: Record<"size" | "lineHeight" | "headerSpacing" | "spacing" | "listGap", [number, number]> = {
  size: [5, 36],
  lineHeight: [20, 300],
  headerSpacing: [-4, 24],
  spacing: [0, 24],
  listGap: [0, 24],
};

function intOf(v: unknown, fallback: number): number {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() ? Number(v) : NaN;
  return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

/** `_get_font_kwargs`: the saved font settings, PySide6's defaults where unset. */
export function reviewFont(config: Record<string, unknown>): ReviewFont {
  const d = REVIEW_FONT_DEFAULTS;
  const str = (k: string, fallback: string) => {
    const v = config[k];
    return typeof v === "string" && v.trim() ? v : fallback;
  };
  return {
    family: str(REVIEW_FONT_KEYS.family, d.family),
    size: intOf(config[REVIEW_FONT_KEYS.size], d.size),
    lineHeight: intOf(config[REVIEW_FONT_KEYS.lineHeight], d.lineHeight),
    color: str(REVIEW_FONT_KEYS.color, d.color),
    headerSpacing: intOf(config[REVIEW_FONT_KEYS.headerSpacing], d.headerSpacing),
    spacing: intOf(config[REVIEW_FONT_KEYS.spacing], d.spacing),
    listGap: intOf(config[REVIEW_FONT_KEYS.listGap], d.listGap),
  };
}

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

/** Only #rgb / #rrggbb or a plain colour name goes into a style attribute. */
function safeColor(color: string): string {
  return /^#[0-9a-fA-F]{3,8}$/.test(color) || /^[a-zA-Z]+$/.test(color) ? color : REVIEW_FONT_DEFAULTS.color;
}

function safeFamily(family: string): string {
  return family.replace(/[^\w \-.]/g, "").trim() || REVIEW_FONT_DEFAULTS.family;
}

/**
 * `_inline`. The text is HTML-escaped first (the webview must never run markup from a model answer).
 * Remote images can't load in the app (its content policy allows local images only; PySide6 downloads
 * them), so an image shows as a link to it.
 */
function inline(raw: string): string {
  let text = escapeHtml(raw);
  text = text.replace(/!\[([^\]]*)\]\((https?:\/\/[^)]+)\)/g, '<br/><a href="$2" target="_blank" rel="noreferrer" style="color:#5a9fd4;text-decoration:underline;">🖼 $1</a><br/>');
  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^)]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer" style="color:#5a9fd4;text-decoration:underline;">$1</a>');
  text = text.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  text = text.replace(/\*(.+?)\*/g, "<i>$1</i>");
  text = text.replace(/`([^`]+)`/g, '<code style="background:#2a2a2a;padding:1px 4px;border-radius:3px;font-size:95%;">$1</code>');
  return text;
}

const isTableRow = (s: string) => s.startsWith("|") && s.endsWith("|") && (s.match(/\|/g)?.length ?? 0) >= 3;
const isSeparatorRow = (s: string) => /^\|[\s:]*-{2,}[\s:]*(\|[\s:]*-{2,}[\s:]*)+\|$/.test(s);
const parseCells = (s: string) => s.replace(/^\|+|\|+$/g, "").split("|").map((c) => c.trim());

function parseAlignment(s: string): string[] {
  return parseCells(s).map((c) => (c.startsWith(":") && c.endsWith(":") ? "center" : c.endsWith(":") ? "right" : "left"));
}

/** `_md_to_html`: the review markdown as the dialog shows it (headers, lists, tables, rules, inline marks). */
export function reviewMarkdownToHtml(md: string, font: ReviewFont): string {
  const { spacing, headerSpacing, listGap, lineHeight } = font;
  const color = safeColor(font.color);

  const renderTable = (tableLines: string[]): string => {
    if (tableLines.length < 2) {
      return tableLines.map((l) => `<p style="margin-top:${spacing}px; margin-bottom:${spacing}px;">${inline(l)}</p>\n`).join("");
    }
    const headerLine = tableLines[0].trim();
    const sepLine = tableLines.length > 1 ? tableLines[1].trim() : "";
    const hasHeader = isSeparatorRow(sepLine);
    const aligns = hasHeader ? parseAlignment(sepLine) : [];
    const th = `border:1px solid #555; padding:6px 10px; background-color:#3a4f66; color:${color}; font-weight:bold;`;
    const tdEven = `border:1px solid #444; padding:5px 10px; background-color:#2b2b2b; color:${color};`;
    const tdOdd = `border:1px solid #444; padding:5px 10px; background-color:#333333; color:${color};`;
    let html = '<table style="border-collapse:collapse; margin:8px 0; width:100%;">\n';
    let dataLines = tableLines;
    if (hasHeader) {
      html += "<tr>";
      parseCells(headerLine).forEach((cell, ci) => {
        html += `<th style="${th} text-align:${aligns[ci] ?? "left"};">${inline(cell)}</th>`;
      });
      html += "</tr>\n";
      dataLines = tableLines.slice(2);
    }
    dataLines.forEach((rowLine, ri) => {
      const row = rowLine.trim();
      if (!isTableRow(row) || isSeparatorRow(row)) return;
      const style = ri % 2 ? tdOdd : tdEven;
      html += "<tr>";
      parseCells(row).forEach((cell, ci) => {
        html += `<td style="${style} text-align:${aligns[ci] ?? "left"};">${inline(cell)}</td>`;
      });
      html += "</tr>\n";
    });
    return html + "</table>";
  };

  const lines = md.split("\n");
  const out: string[] = [];
  let inList = false;
  let table: string[] = [];
  const sizes: Record<number, string> = { 1: "18pt", 2: "15pt", 3: "13pt", 4: "12pt", 5: "11pt", 6: "10pt" };

  for (const line of lines) {
    const stripped = line.trim();
    if (isTableRow(stripped)) {
      table.push(line);
      continue;
    }
    if (table.length) {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      out.push(renderTable(table));
      table = [];
    }
    if (inList && !(stripped.startsWith("- ") || stripped.startsWith("* ") || stripped.startsWith("• "))) {
      out.push("</ul>");
      inList = false;
    }
    const h = /^(#{1,6})\s+(.*)/.exec(stripped);
    if (h) {
      out.push(`<p style="font-size:${sizes[h[1].length] ?? "10pt"}; font-weight:bold; margin-top:${headerSpacing + 4}px; margin-bottom:${headerSpacing}px;">${inline(h[2])}</p>`);
      continue;
    }
    const li = /^[-*•]\s+(.*)/.exec(stripped);
    if (li) {
      if (!inList) {
        out.push(`<ul style="margin-top:${spacing}px; margin-bottom:${spacing}px;">`);
        inList = true;
      }
      out.push(`<li style="margin-bottom:${listGap}px;">${inline(li[1])}</li>`);
      continue;
    }
    if (/^[-*_]{3,}\s*$/.test(stripped)) {
      out.push("<hr/>");
      continue;
    }
    if (!stripped) {
      out.push(`<div style="margin:0; padding:0; line-height:${Math.max(spacing, 1)}px; font-size:1px;">&nbsp;</div>`);
      continue;
    }
    out.push(`<p style="margin-top:${spacing}px; margin-bottom:${spacing}px;">${inline(stripped)}</p>`);
  }
  if (table.length) {
    if (inList) {
      out.push("</ul>");
      inList = false;
    }
    out.push(renderTable(table));
  }
  if (inList) out.push("</ul>");
  return `<div style="font-family: ${safeFamily(font.family)}, sans-serif; line-height: ${lineHeight}%; color: ${color};">\n${out.join("\n")}\n</div>`;
}
