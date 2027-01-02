"use strict";

const byId = id => document.getElementById(id);
const repo = "https://github.com/siyulai21/tephra-fallout-isopachs";
const model = "steered-phase-shapes";
const shapes = {
  measurement: ["Measured", "M8 2a6 6 0 1 0 0 12a6 6 0 1 0 0-12"],
  lower_limit: ["Minimum", "M8 1L15 14H1Z"],
  upper_limit: ["Upper limit", "M1 2H15L8 15Z"],
  interval: ["Interval", "M8 1L15 8L8 15L1 8Z"],
  bed_only: ["Bed limits only", "M8 1L15 8L8 15L1 8Z M8 5L5 8L8 11L11 8Z"],
  packages: ["Individual layers only", "M1 5H15V7H1Z M1 9H15V11H1Z"],
  inferred: ["Estimated unassigned ash", "M2 2H14V14H2Z"],
  report: ["Archive report", "M8 1a7 7 0 1 0 0 14a7 7 0 1 0 0-14M8 5a3 3 0 1 1 0 6a3 3 0 1 1 0-6"],
  mixed: ["Several readings", "M6 1H10V6H15V10H10V15H6V10H1V6H6Z"]
};

const useShapes = {
  both: ["Both models", shapes.inferred[1]],
  whole: ["Whole deposit only", shapes.measurement[1]],
  phase: ["By phase only", shapes.interval[1]],
  neither: ["Unused reading", "M1 4L4 1L8 5L12 1L15 4L11 8L15 12L12 15L8 11L4 15L1 12L5 8Z"],
  catalogue: ["Catalogue entry", "M1 6H15V10H1Z"],
  report: shapes.report,
  mixed: ["Different uses", shapes.mixed[1]]
};

// Join the signed model inputs by evidence ID, never by proximity or site name.
function annotateUses(rows, single, phases) {
  const whole = new Map(), joint = new Map();
  const routes = new Map(phases?.records.map(r => [r.EvidenceID.trim(), r.section_use]));
  for (const section of single.rows) {
    for (const id of section.evidence.split(" | ")) whole.set(id.trim(), section);
  }
  for (const section of phases ? constraintRows(phases, "Joint") : []) {
    for (const r of section.log) {
      const target = r.mapped && dataLabel(r.mapped, single.slug);
      const operator = {cap: "Upper limit for ", floor: "Minimum for ",
        mixture: "Possible layers · ", package: "Constrains "}[r.operator];
      joint.set(r.EvidenceID.trim(), [target && (operator || "Layer · ") + target,
        readingRole(r.sparse_use), constraintText(section, "Joint", single.slug)].filter(Boolean).join(". "));
    }
  }
  for (const row of rows) {
    const id = row.evidence?.trim();
    const section = whole.get(id);
    const upper = row.qualifier === "upper_limit";
    const used = section && !(upper && section.qualifier === "lower_limit");
    const archive = row.qualifier === "report";
    const note = archive ? "Archive report only. No separate thickness input." :
      !id ? "Catalogue entry only. The fit uses the original section records." : "";
    row.use = archive ? "report" : !id ? "catalogue" : used ?
      (joint.has(id) ? "both" : "whole") : joint.has(id) ? "phase" : "neither";
    row.whole_deposit_use = note || (used ?
      (section.evidence.includes(" | ") ? "Combined with other beds. " : "") +
        constraintText(section, "Single", single.slug) :
      upper && section ? "Not used. An upper limit cannot raise the minimum thickness." :
      upper ? "Not used. A limit on one bed cannot bound the total in an incomplete section." :
        "Not used. No whole-section constraint includes this reading.");
    row.by_phase_use = !phases ? "No by-phase model published." : note || joint.get(id) ||
      (routes.get(id) === "total floor" ? "Not used. This bed has no separate fit and its upper limit cannot raise the section minimum." :
        routes.get(id) === "reference only" ? "Reference only. No fitted layer or section constraint uses this reading." :
        upper ? "Not used. This bed has no separate fit and its limit cannot bound the incomplete section." :
        "Not used in a fitted layer or shared section constraint.");
  }
}

function siteUse(rows) {
  // Co-located summaries and reports remain in the popup, not in the fit.
  const inputs = rows.filter(r => r.evidence);
  const records = inputs.length ? inputs : rows;
  return records.every(r => r.use === records[0].use) ? records[0].use : "mixed";
}

function symbol(kind, palette = shapes) {
  const icon = element("span", "");
  icon.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
    <path d="${palette[kind][1]}" fill="currentColor" stroke="#132f36" stroke-linejoin="round"/>
  </svg>`;
  return icon;
}

// The same scale drives map lines, observations, legend and summed chart.
function thicknessBands(bands) {
  return bands.map((band, i) => {
    const t = i / Math.max(1, bands.length - 1);
    const hue = Math.round(228 + 125 * t);
    const light = Math.round(51 - 18 * t * t);
    return {...band, color: "hsl(" + hue + ", 88%, " + light + "%)"};
  });
}

const fitColor = "#4923bc", tailColor = "#c10d62";

function bandLabel({lower_cm: lower, upper_cm: upper}) {
  if (lower === null) return upper === null ? "All thicknesses" : "<" + upper;
  return upper === null ? "≥" + lower : lower + "–<" + upper;
}

function swatch(color) {
  const chip = element("span", "", "band-swatch");
  chip.style.backgroundColor = color;
  chip.setAttribute("aria-hidden", true);
  return chip;
}

function volumeView(event) {
  return event.joint_km3 > event.km3 ? "Joint" : "Single";
}

function sortedEruptions(events, sort, reverse) {
  const value = e => sort === "volume" ? Math.max(e.km3, e.joint_km3 ?? -Infinity) : e[sort] ?? -Infinity;
  events.sort((a, b) => (sort === "title" ? 0 : value(b) - value(a)) || a.title.localeCompare(b.title));
  return reverse ? events.reverse() : events;
}

function openingVolume(event, largest = false) {
  const joint = (largest ? volumeView(event) : event.opening) === "Joint";
  const volume = largest ? (joint ? event.joint_km3 : event.km3) : event.opening_km3;
  const label = joint ? ({
    conditional_pool: "Includes grouped layers",
    local_only: "Mapped phases only · incomplete",
    shared_excess: "Includes unassigned ash",
    unassigned_only: "Includes unassigned ash",
    mapped_only: "Mapped phases"
  })[event.joint_kind] || "By phase" : "Whole deposit";
  return label + " · " + formatVolume(volume);
}

function formatVolume(km3) {
  if (!Number.isFinite(km3)) return "Unavailable";
  const digits = km3 >= 1000 ? {maximumFractionDigits: 0} : {maximumSignificantDigits: 3};
  return km3.toLocaleString(undefined, digits) + "\u00a0km³";
}

function element(tag, text, style) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (style) node.className = style;
  return node;
}

function decode(atlas, sources) {
  const cases = new Map();
  for (const {geometry: g, properties: p} of atlas.features) {
    if (g.type === "Point") {
      if (p.model !== model) throw new Error("The atlas and model editions differ. Reload the page.");
      cases.set(p.slug, {...p, vent: g.coordinates});
    }
  }
  for (const {geometry: g, properties: p} of atlas.features) {
    const event = cases.get(p.slug);
    if (g.type === "MultiPoint") {
      if (sources[p.slug]?.length !== p.sites.length) throw Error("Missing site citations");
      event.rows = p.sites.map(([suffix, ...fields], i) => {
        const id = (p.id_prefix ?? "") + suffix;
        const name = typeof fields[0] === "number" ? null : fields.shift();
        const [kind, value, doi = 0, number] = fields;
        const [sourceId, lat, lon, fit_event, source] = sources[p.slug][i];
        const [x, y] = g.coordinates[i];
        if (sourceId !== id || Number(lon) !== x || Number(lat) !== y || !source)
          throw Error("Site and citation editions differ");
        const interval = Array.isArray(value);
        return {eruption_slug: p.slug, site_id: id, lat, lon, fit_event, source, thickness_cm: interval ? "" : value,
                qualifier: atlas.qualifiers[kind], source_doi: p.dois[doi],
                lower_cm: interval ? value[0] : "", upper_cm: interval ? value[1] : "",
                site_name: name ?? (p.name_prefix + id), source_row: number ?? (i + 2)};
      });
    }
  }
  return cases;
}

function download(link, columns, rows, filename) {
  const quote = value => '"' + String(value ?? "").replaceAll('"', '""') + '"';
  const csv = [columns.join(","), ...rows.map(row => columns.map(c => quote(row[c])).join(","))];
  csvFile(link, csv.join("\r\n") + "\r\n", filename);
}

function csvFile(link, text, filename) {
  if (link.href.startsWith("blob:")) URL.revokeObjectURL(link.href);
  link.href = URL.createObjectURL(new Blob([text], {type: "text/csv;charset=utf-8"}));
  link.download = filename;
}

const normalize = s => s.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
const eventNames = {measurement: "Measured thickness", lower_limit: "Minimum thickness",
                    upper_limit: "Upper limit", interval: "Thickness range"};

function modelRole(text) {
  const role = element("details", "");
  role.append(element("summary", "How the model uses this site"));
  if (text) role.append(text);
  return role;
}

// Source tables carry at most eight significant digits. Remove round-off
// from log-space sums without rounding small or fractional measurements to zero.
function cleanCm(value) {
  if (!Number.isFinite(value)) return value;
  const short = Number(value.toPrecision(8));
  return Math.abs(value - short) <= Math.abs(value) * 1e-8 ? short : Number(value.toPrecision(14));
}

function thickness(row) {
  const cm = row.inferred ? v => Number(v.toPrecision(5)) : cleanCm;
  if (row.qualifier === "interval") return cm(row.lower_cm) + "–" + cm(row.upper_cm);
  return {measurement: "", lower_limit: "≥", upper_limit: "≤"}[row.qualifier] + cm(row.thickness_cm);
}

function coordinates(lat, lon) {
  const line = element("div", "Lat " + lat + "° · Lon " + lon + "°", "site-coords");
  const copy = element("button", "Copy");
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(lat + ", " + lon);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Select coordinates to copy";
    }
  };
  line.append(copy);
  return line;
}

function doiLink(doi) {
  if (!doi) return element("small", "See source citation below");
  const link = element("a", "Open publication");
  link.href = "https://doi.org/" + doi;
  link.title = doi;
  link.target = "_blank";
  link.rel = "noopener";
  return link;
}

// Decode the builder’s five-decimal encoded polylines only on demand.
function decodePath(encoded) {
  let i = 0, lat = 0, lon = 0;
  const path = [];
  function delta() {
    let code = 0, shift = 0, part;
    do {
      part = encoded.charCodeAt(i++) - 63;
      code |= (part & 31) << shift;
      shift += 5;
    } while (part >= 32);
    return code & 1 ? ~(code >> 1) : code >> 1;
  }
  while (i < encoded.length) {
    lat += delta();
    lon += delta();
    path.push([lon / 1e5, lat / 1e5]);
  }
  return path;
}

// Eruptions without a joint fit carry their original CSV in the signed event.
function readBedTable(csv) {
  let quoted = false, field = "", row = [], columns;
  const records = [];
  for (let i = 0; i <= csv.length; i++) {
    const c = csv[i] ?? "\n";
    if (c === '"') {
      if (quoted && csv[i + 1] === '"') { field += '"'; i++; }
      else quoted = !quoted;
    } else if (!quoted && [",", "\r", "\n"].includes(c)) {
      row.push(field);
      field = "";
      if (c === ",") continue;
      if (row.length > 1) {
        if (!columns) columns = row;
        else records.push(Object.fromEntries(columns.map((key, j) => [key, row[j]])));
      }
      row = [];
    } else field += c;
  }
  return records;
}

function allObservations(event, records) {
  const rows = records.map(r => ({
    site_id: r.SectionID.trim(), evidence: r.EvidenceID, site_name: r.Site,
    lon: +r.Lon, lat: +r.Lat, source: r.Reference, phase: r.Phases, attribution: r.PhaseAttribution,
    qualifier: r.Kind, thickness_cm: r.Thickness || r.Limit_cm,
    lower_cm: r.Lower_cm, upper_cm: r.Upper_cm
  }));
  // Retain distinct catalogue readings alongside their beds, without repeating
  // the same observation when it is present in both registers.
  const identity = (r, id) => [id, +r.lon, +r.lat, r.qualifier,
    +r.thickness_cm, +r.lower_cm, +r.upper_cm].join("|");
  const seen = new Set();
  for (const r of rows) {
    seen.add(identity(r, r.evidence));
    seen.add(identity(r, r.site_id));
  }
  for (const r of event.rows) {
    if (!seen.has(identity(r, r.site_id))) rows.push({...r});
  }
  const evidence = new Set(records.map(r => r.EvidenceID));
  if (event.bedOnly.some(site => site.limits.some(([, id]) => !evidence.has(id))))
    throw Error("Missing partial-section observations");
  for (const report of event.reports || []) rows.push({...report, qualifier: "report"});
  return rows;
}

// '+' joins beds in one reading. '|' separates possible attributions.
// Keep the original reading intact even if several selected phases match.
function phaseNames(records) {
  const names = new Set(records.flatMap(r => r.Phases.split(/[+|]/).map(s => s.trim())));
  const order = name => name === "ALL" ? 2 : name === "undifferentiated" ? 1 : 0;
  return [...names].sort((a, b) => order(a) - order(b) || a.localeCompare(b, "en", {numeric: true}));
}

function filterReadings(rows, names, definite) {
  if (!names.size) return rows;
  return rows.filter(row => {
    if (!row.phase) return false;
    if (row.phase === "undifferentiated" || row.phase === "ALL") return names.has(row.phase);
    const matches = group => group.split("+").some(name => names.has(name.trim()));
    const groups = row.phase.split("|");
    return definite ? groups.every(matches) && row.attribution !== "unknown" &&
      (groups.length > 1 || row.attribution !== "ambiguous") : groups.some(matches);
  });
}

function dataHash(slug, names, definite = false) {
  if (!names.size) return "#" + slug + "/Data";
  return "#" + slug + "/Data/" + [...names].map(encodeURIComponent).join(",") +
    (definite ? "/definite" : "");
}

function showUnmapped(slug, phase) {
  const names = phaseNames(phase.records).filter(name =>
    !["ALL", "undifferentiated"].includes(name) && !Object.hasOwn(phase.layers, name));
  // Make phase names in the publication summary open the same data filter.
  const summary = byId("unit");
  const tokens = summary.textContent.split(/([\s,;()+|]+)/);
  summary.replaceChildren(...tokens.map(token => {
    if (!names.includes(token)) return token;
    const link = element("a", dataLabel(token, slug));
    link.href = dataHash(slug, new Set([token]));
    return link;
  }));
  const links = byId("unmapped");
  links.hidden = !names.length;
  links.replaceChildren("No individual map. Select a layer to see its observations in All data.");
  for (const name of names) {
    const link = element("a", dataLabel(name, slug));
    link.href = dataHash(slug, new Set([name]));
    links.append(link);
  }
}

function reportLabel(row) {
  return ({
    occurrence_only: "Tephra reported · thickness unknown",
    unclear_thickness: "Thickness uncertain",
    unresolved_horizon: "Tephra horizon uncertain",
    attribution_uncertain: "Eruption attribution uncertain",
    cryptotephra_only: "Cryptotephra only",
    dispersed_no_continuous_bed: "Dispersed tephra · no continuous bed"
  })[row.status] || "Archive report";
}

function observationPopup(row, slug) {
  const box = element("article", "");
  const uses = [element("div", "Whole deposit · " + row.whole_deposit_use, "constraint-text"),
    element("div", "By phase · " + row.by_phase_use, "constraint-text")];
  if (row.qualifier === "report") {
    box.append(element("b", row.site_name), element("div", reportLabel(row)),
      element("small", "Archive report · " + row.site_id), coordinates(row.lat, row.lon));
    if (row.reported_fallout_limit_cm != null)
      box.append(element("div", "Reported fallout limit · " + cm(row.reported_fallout_limit_cm) + " cm"));
    box.append(...uses);
    for (const text of [row.confidence, row.notes, row.source])
      if (text) box.append(element("small", text));
    return box;
  }
  const label = row.phase ? dataLabel(row.phase, slug) : "Catalogue reading";
  box.append(element("b", row.site_id + " · " + row.site_name),
    element("div", "Observed · " + label + " · " + thickness(row) + " cm"),
    coordinates(row.lat, row.lon));
  box.append(...uses);
  if (row.attribution && row.attribution !== "certain")
    box.append(element("div", "Phase identification · " + row.attribution));
  if (row.evidence) box.append(element("div", row.evidence));
  box.append(element("small", row.source));
  return box;
}

// Integrate signed edges in the same equal-area chart as the contour builder.
// Date-line pieces share endpoints. Closing them separately would add chords.
function contourRoot(vent, paths) {
  let twiceArea = 0;
  for (const path of paths) {
    let previous;
    for (const [lon, lat] of path) {
      const [r, turn] = polarLocation(vent, lon, lat);
      const angle = turn * 2 * Math.PI;
      const x = r * Math.sin(angle), y = r * Math.cos(angle);
      if (previous) twiceArea += previous[0] * y - previous[1] * x;
      previous = [x, y];
    }
  }
  return Math.sqrt(Math.abs(twiceArea) / 2);
}

// The volume law starts at the outer supported rank. Inside that anchor the
// dashed regression estimates the initial slope only, not the mapped volume.
function drawCurve(profile, meta, volumes) {
  const curve = byId("curve");
  if (!profile.lines.length) {
    curve.replaceChildren(element("p", "Select a contour below to plot its area.", "small"));
    return;
  }
  const {lines, count} = profile;
  const [start, anchor] = lines[0];
  const inner = Math.min(...lines.map(p => p[0]));
  const initial = meta ? anchor * Math.exp(meta.rate * (start - inner)) : anchor;
  const outer = Math.max(...lines.map(p => p[0]));
  const logs = lines.map(p => Math.log(p[1]));
  const top = Math.max(Math.log(initial), ...logs);
  const bottom = Math.min(...logs);
  const x = r => outer === inner ? 173 : 51 + 244 * (r - inner) / (outer - inner);
  const y = t => top === bottom ? 84 : 20 + 128 * (top - Math.log(t)) / (top - bottom);
  const fmt = n => Number(n.toPrecision(4));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 320 303");
  function add(tag, attrs, text) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    svg.append(node);
    return node;
  }
  add("text", {x: 2, y: 10}, "T (cm, log)");
  add("text", {x: 145, y: 300}, "√A (km)");
  for (let i = 0; i <= 3; i++) {
    if (i && lines.length === 1) break;
    const r = inner + (outer - inner) * i / 3;
    add("text", {x: x(r), y: 278, "text-anchor": "middle"}, fmt(r));
    const t = Math.exp(top + (bottom - top) * i / 3);
    add("line", {x1: 51, x2: 295, y1: y(t), y2: y(t), stroke: "#d7e0de"});
    add("text", {x: 46, y: y(t) + 4, "text-anchor": "end"}, fmt(t));
  }
  if (meta) {
    add("line", {x1: x(inner), y1: y(initial), x2: x(start), y2: y(anchor),
      stroke: fitColor, "stroke-width": 2, "stroke-dasharray": "4 2"});
    add("polyline", {points: [lines[0], ...lines.slice(count)].map(([r,t]) => x(r) + "," + y(t)).join(" "),
      fill: "none", stroke: tailColor, "stroke-width": 2});
  }
  lines.forEach(([r,t], i) => {
    const point = add("circle", {cx: x(r), cy: y(t), r: i ? 3 : 4, fill: meta ? (i < count ? fitColor : tailColor) : lines[i][2],
      stroke: "white", "stroke-width": 0.75});
    const title = document.createElementNS(svg.namespaceURI, "title");
    title.textContent = fmt(t) + " cm · √A " + fmt(r) + " km";
    point.append(title);
  });
  const sorted = [...lines].sort((a,b) => a[0]-b[0]);
  if (!meta) add("polyline", {points: sorted.map(([r,t]) => x(r)+","+y(t)).join(" "),
    fill: "none", stroke: fitColor, "stroke-width": 1.5});
  const blue = "#354eb1";
  const readout = element("output", "", "small");
  const hint = element("p", "Move the pointer, drag or use the arrow keys to read both curves. Cumulative volume estimates how much tephra lies inside that area, starting with the thickest deposits.", "small");
  const marker = color => add("circle", {r: 4, fill: color, stroke: "white", "stroke-width": 1.5});
  const dot = marker(fitColor);
  let volumeAt, vdot, vy, position = start, status = "Loading volume…";
  function inspect(r) {
    position = r;
    const i = Math.max(0, sorted.findIndex(p => p[0] >= r));
    const [a,t] = sorted[Math.max(0,i-1)], [b,u] = sorted[i];
    const thickness = meta && r <= start ? anchor*Math.exp(meta.rate*(start-r))
      : b === a ? u : t*Math.pow(u/t, (r-a)/(b-a));
    const show = n => Number(n.toPrecision(6));
    const label = "√A " + show(r) + " km · A " + show(r*r) + " km²";
    const detail = "T " + show(thickness) + " cm · " + (volumeAt
      ? "V ≈ " + show(volumeAt(r)) + " km³" : status);
    readout.replaceChildren(label, document.createElement("br"), detail);
    svg.setAttribute("aria-valuenow", r);
    svg.setAttribute("aria-valuetext", label + " · " + detail);
    dot.setAttribute("cx", x(r));
    dot.setAttribute("cy", y(thickness));
    if (volumeAt) {
      vdot.setAttribute("cx", x(r));
      vdot.setAttribute("cy", vy(volumeAt(r)));
    }
  }
  svg.setAttribute("role", "slider");
  svg.setAttribute("tabindex", "0");
  svg.setAttribute("aria-valuemin", inner);
  svg.setAttribute("aria-valuemax", outer);
  svg.setAttribute("aria-label", "Thickness and cumulative volume by square root of area");
  svg.style.touchAction = "pan-y";
  svg.style.cursor = "crosshair";
  svg.onpointermove = svg.onpointerdown = e => {
    const px = new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()).x;
    inspect(px <= 51 ? inner : px >= 295 ? outer : inner + (outer-inner)*(px-51)/244);
  };
  svg.onkeydown = e => {
    const step = (outer-inner)/500;
    const r = {ArrowRight: position+step, ArrowLeft: position-step, Home: inner, End: outer}[e.key];
    if (r === undefined) return;
    e.preventDefault();
    inspect(Math.min(outer,Math.max(inner,r)));
  };
  inspect(start);
  volumes.then(fn => {
    if (!svg.isConnected) return;
    volumeAt = fn;
    const max = fn(outer) || 1;
    vy = v => 260-80*v/max;
    svg.setAttribute("viewBox","0 0 320 303");
    add("text", {x: 2, y: 168, style: "fill:"+blue}, "Cumulative volume (km³)");
    for (const v of [0,max/2,max]) {
      add("line", {x1:51,x2:295,y1:vy(v),y2:vy(v),stroke:"#d7e0de"});
      add("text", {x:46,y:vy(v)+4,"text-anchor":"end"}, Number(v.toPrecision(3)));
    }
    const points = Array.from({length:245}, (_,i) => {
      const r = inner+(outer-inner)*i/244;
      return x(r)+","+vy(fn(r));
    });
    add("polyline", {points:points.join(" "), fill:"none", stroke:blue, "stroke-width":2});
    vdot = marker(blue);
    inspect(position);
  }).catch(() => {
    status = "Volume unavailable. Reload to try again.";
    inspect(position);
  });
  if (!meta) {
    curve.replaceChildren(svg, readout, hint, element("p", "Dot colours match the contours you see on the map. The line connects mapped thicknesses on the log scale. No separate exponential curve was fitted to the sum.", "small"));
    return;
  }
  const legend = element("div", "", "small");
  legend.append(element("strong", meta.screen === "conditional sparse pool" ? "● Assumed thinning rate" : meta.screen === "model-slope" ? "● Model thinning rate" : "● Contours used for fitting (" + count + ")", "fit-key"),
    element("strong", "● Extrapolated", "tail-key"));
  const note = element("p", "The dashed line shows the fitted trend. The dots show the model contours. Beyond the " + fmt(anchor) +
    " cm contour (√A = " + fmt(start) + " km), the model estimates volume by extending the thinning trend in exponential segments.", "small");
  byId("curve").replaceChildren(svg, readout, hint, legend, note);
}

// Volcano membership comes from the published catalogue, independent of zoom.
function volcanoGroups(events) {
  const groups = new Map();
  for (const event of events) {
    const id = event.volcano || event.slug;
    if (!groups.has(id)) groups.set(id, {name: event.volcano || event.title, events: []});
    groups.get(id).events.push(event);
  }
  for (const group of groups.values()) {
    // This overview centre stays fixed when the phase filter changes.
    const members = group.events;
    group.center = [0, 1].map(i => members.reduce((sum, e) => sum + e.vent[i], 0) / members.length);
    members.sort((a, b) => b.year - a.year || a.title.localeCompare(b.title));
  }
  return [...groups.values()];
}

function verifyModel(data, methods, kind) {
  if (!methods?.[kind] || data.observation_model !== methods[kind] ||
      data.method !== methods.thinning) throw Error("Different Atlas model edition");
}

// start() attaches decoded layers to the index. Compare pristine copies,
// otherwise merely opening an eruption would trigger a reload.
function watchPublication(atlas) {
  const initial = JSON.stringify(atlas);
  let checking = false;
  async function check() {
    if (document.hidden || checking) return;
    checking = true;
    try {
      const latest = await loadLayer("atlas-index.json", null);
      if (latest.edition && Array.isArray(latest.events) && latest.events.length &&
          JSON.stringify(latest) !== initial) location.reload();
    } catch (error) {
      // Keep the verified map usable offline and retry on the next check.
      console.warn("Could not check for an Atlas update", error);
    } finally {
      checking = false;
    }
  }
  document.addEventListener("visibilitychange", check);
  window.addEventListener("pageshow", e => { if (e.persisted) check(); });
  window.addEventListener("online", check);
  setInterval(check, 300000);
}

async function start(atlas) {
  if (atlas.edition !== 2 || atlas.contour_policy !== "segmented-sps-v1") throw Error("Unknown atlas edition");
  watchPublication(atlas);
  const all = atlas.events;
  const cases = new Map(all.map(e => [e.slug, e]));
  const columns = [...atlas.columns, "fit_event", "source"];
  byId("totals").textContent = all.length + " eruptions  ·  " + all.reduce((n, e) => n + e.section_count, 0).toLocaleString() + " modeled sections";

  for (const [kind, [name]] of Object.entries(shapes)) {
    const item = element("span", name);
    item.prepend(symbol(kind));
    byId("shapes").append(item);
  }
  byId("key").open = matchMedia("(min-width: 1100px)").matches;
  const {map, setTerrain} = await createGlobe(repo);
  const ml = maplibregl;
  const markers = [];
  const volcanoes = volcanoGroups(all);
  const popup = new ml.Popup({maxWidth: "300px", offset: 12});
  const tip = new ml.Popup({closeButton: false, closeOnClick: false, offset: 12, className: "hover-tip"});
  function markerAt(node, coords, text, click) {
    const marker = new ml.Marker({element: node, subpixelPositioning: true, opacityWhenCovered: "0"}).setLngLat(coords).addTo(map);
    markers.push(marker);
    node.setAttribute("aria-label", text);
    node.onmouseenter = () => tip.setLngLat(coords).setText(text).addTo(map);
    node.onmouseleave = () => tip.remove();
    node.onclick = e => { e.stopPropagation(); tip.remove(); click(); };
    return marker;
  }
  let prediction, gridRequest;
  function currentGrid() {
    if (gridRequest?.event !== active) gridRequest = {event: active, data: predictionGrid(active)};
    return gridRequest;
  }
  function predictedAt(point, row) {
    const {label, members, phase} = prediction;
    const line = element("div", "Getting prediction…", "prediction");
    function show(value, estimate = false) {
      line.textContent = Number.isFinite(value)
        ? "Predicted · " + label + " · " + (estimate ? "≈ " : "") + Number(value.toPrecision(4)) + " cm"
        : "Prediction unavailable";
    }
    if (Number.isFinite(row?.fitted_cm) && fieldKey === "Single") show(row.fitted_cm);
    else if (row?.budget && fieldKey === "Joint") show(row.budget.map_sum_cm);
    else if (row?.budget && fieldKey === row.budget.carrier) show(row.budget.carrier_cm);
    else if (row && phase.fitted?.[row.site_id]) {
      const amounts = phase.fitted[row.site_id];
      show(members.reduce((v, name) => v + amounts[phase.component_order.indexOf(name)], 0));
    } else {
      // Keep only the last eruption’s grid. A late result updates only its own popup.
      const request = currentGrid();
      request.data.then(grid => {
        const polar = polarLocation(grid.vent, point.lng, point.lat);
        const values = members.map(name => fieldThickness(grid, name,
          name === "Single" ? phase : phase.components[name], ...polar));
        show(values.reduce((a,b) => a + b, 0), true);
      }).catch(() => {
        if (gridRequest === request) gridRequest = null;
        line.textContent = "Prediction unavailable. Check your connection and try again.";
      });
    }
    return line;
  }
  function pointPopup(point) {
    tip.remove();
    popup.setLngLat(point).setDOMContent(predictedAt(point)).addTo(map);
  }
  map.on("click", e => {
    if (active && prediction && map.project(e.lngLat).dist(e.point) < 1) pointPopup(e.lngLat);
  });
  function resetMap() {
    prediction = null;
    popup.remove();
    tip.remove();
    for (const marker of markers) marker.remove();
    markers.length = 0;
    map.getSource("contours").setData({type: "FeatureCollection", features: []});
  }
  function world() {
    const size = Math.min(map.getContainer().clientWidth, map.getContainer().clientHeight);
    map.jumpTo({center: [142, 23], zoom: Math.log2(size * 0.84 * Math.PI / 512)});
  }
  document.querySelector(".brand").onclick = () => world();
  byId("drawer").onclick = () => {
    const expanded = document.body.classList.toggle("expanded");
    byId("drawer").textContent = expanded ? "Show details" : "Expand map";
    byId("drawer").setAttribute("aria-expanded", expanded);
    map.resize();
    if (active) displayLabels();
  };
  for (const id of ["all", "none"]) byId(id).onclick = () => {
    for (const button of byId("levels").children)
      if (button.getAttribute("aria-pressed") !== String(id === "all")) button.click();
  };
  const frames = [...byId("scales").querySelectorAll("button")];
  let active, selected, fieldKey, edition = 0;
  const saved = new Map();
  const singles = new Map();
  byId("phase-count").textContent = all.filter(e => e.packages).length;
  byId("only-joint").onchange = () => render();
  byId("data").onclick = () => { location.hash = active.slug + "/Data"; };
  byId("single").onclick = () => { location.hash = active.slug + "/Single"; };
  byId("joint").onclick = () => { location.hash = active.slug + "/Joint"; };
  byId("field").onchange = () => { location.hash = active.slug + "/" + encodeURIComponent(byId("field").value); };
  const go = event => { location.hash = event.slug; };

  function ventButton(style) {
    const node = element("button", "", style);
    node.append(element("span", "", "vent"));
    return node;
  }

  function volcanoMarker(group) {
    const events = byId("only-joint").checked ? group.events.filter(e => e.packages) : group.events;
    if (!events.length) return;
    const caption = e => [e.title, e.age, openingVolume(e)].join(" · ");
    const heading = group.name + " · " + events.length + (events.length === 1 ? " eruption" : " eruptions");
    const multiple = group.events.length > 1;
    markerAt(ventButton("eruption"), group.center, multiple ? heading : caption(events[0]), () => {
      if (!multiple) return go(events[0]);
      const options = element("div", "", "volcano-list");
      options.append(element("strong", heading));
      for (const event of events) {
        const button = element("button", event.title);
        button.append(element("small", event.age + " · " + openingVolume(event)));
        button.onclick = () => go(event);
        options.append(button);
      }
      popup.setDOMContent(options).setLngLat(group.center).addTo(map);
    });
  }

  function list() {
    const query = normalize(byId("filter").value.trim());
    const matches = all.filter(e => (!byId("only-joint").checked || e.packages) && normalize([e.title, e.slug, e.age].join(" ")).includes(query));
    const result = byId("list");
    result.replaceChildren();
    const sort = byId("sort").value;
    byId("sort-note").hidden = sort !== "volume";
    sortedEruptions(matches, sort, byId("reverse").getAttribute("aria-pressed") === "true");
    for (const event of matches) {
      const button = element("button", "", "row");
      const name = element("span", "");
      name.append(element("b", event.title), element("small", openingVolume(event, sort === "volume")),
                  element("small", event.age + " · " + event.section_count + " modeled sections" + (event.packages ? "  ·  " + event.packages + (event.packages === 1 ? " phase group" : " phase groups") : "")));
      if (sort === "added" || sort === "edited") {
        const date = new Date(event[sort] * 1000).toISOString().slice(0, 10);
        name.append(element("small", (sort === "added" ? "Added " : "Phase table edited ") + date));
      }
      button.append(name, element("span", "→", "arrow"));
      button.onclick = () => go(event);
      result.append(button);
    }
    if (!matches.length) result.append(element("p", "No match. Try another volcano, eruption or year."));
  }

  const query = byId("site-query");
  const results = byId("site-results");
  const labels = byId("show-labels");
  const show = byId("show-sites");
  const entries = [];
  const tags = [];

  function search() {
    const term = normalize(query.value.trim());
    results.replaceChildren();
    results.hidden = true;
    byId("site-status").textContent = "";
    if (!term) return;
    const matches = entries.filter(e => e.terms.some(t => t.includes(term)));
    matches.sort((a, b) => Number(b.terms.includes(term)) - Number(a.terms.includes(term)));
    byId("site-status").textContent = matches.length ? matches.length + (matches.length === 1 ? " match" : " matches") :
      "No matching sites in this layer.";
    for (const {site, marker, open} of matches) {
      const button = element("button", site.qualifier === "report" ? site.site_name + " · Archive report" : site.site_id + " · " + site.site_name);
      button.type = "button";
      button.onclick = () => {
        query.value = site.qualifier === "report" ? site.site_name : site.site_id;
        results.hidden = true;
        byId("site-status").textContent = "";
        show.checked = true;
        displaySites();
        map.jumpTo({center: marker.getLngLat(), zoom: Math.max(11, map.getZoom())});
        // Put the requested record first, even at a shared position.
        popup.remove();
        open();
      };
      results.append(button);
    }
    results.hidden = !matches.length;
  }

  query.oninput = search;
  byId("find-site").onsubmit = e => {
    e.preventDefault();
    search();
    if (results.firstChild) results.firstChild.click();
    else query.focus();
  };

  function displayLabels() {
    const enabled = show.checked && labels.checked;
    const size = {x: map.getContainer().clientWidth, y: map.getContainer().clientHeight};
    const used = [];
    const points = enabled ? tags.map(t => map.project(t.marker.getLngLat())) : [];
    for (const [i, {tag}] of tags.entries()) {
      tag.hidden = true;
      if (!enabled) continue;
      const {x, y} = points[i];
      if (x < 0 || y < 0 || x > size.x || y > size.y) continue;
      const width = 12 + tag.textContent.length * 7;
      for (const left of [x + 11, x - 11 - width]) {
        const right = left + width;
        if (left < 2 || right > size.x - 2) continue;
        if (points.some(p => p.x > left - 9 && p.x < right + 9 && Math.abs(p.y - y) < 18)) continue;
        if (used.some(old => Math.abs(old.y - y) < 21 && left < old.right && right > old.left)) continue;
        used.push({left, y, right});
        tag.style.left = left > x ? "19px" : "auto";
        tag.style.right = left > x ? "auto" : "19px";
        tag.hidden = false;
        break;
      }
    }
  }
  labels.onchange = displayLabels;
  map.on("moveend", displayLabels);

  function displaySites() {
    for (const {marker} of tags) marker.getElement().hidden = !show.checked;
    displayLabels();
  }

  function bounds(name) {
    const box = new ml.LngLatBounds();
    const extend = ([lon, lat]) => box.extend([+lon + 360 * Math.round((active.vent[0] - lon) / 360), +lat]);
    extend(active.vent);
    const lines = selected.displayLines || selected.lines;
    if (name === "sites" || !lines.length) {
      for (const r of selected.rows) extend([r.lon, r.lat]);
    } else {
      for (const line of lines) for (const path of line.paths) path.forEach(extend);
    }
    return box;
  }

  function frame(name, instant = false) {
    const duration = instant ? 0 : 480;
    if (name === "proximal" || name === "intermediate") {
      map.easeTo({center: active.vent, zoom: name === "proximal" ? 10 : 7, duration});
    } else {
      map.fitBounds(bounds(name), {padding: {left: 30, right: 30, top: 82, bottom: 76},
                                   maxZoom: 12, duration, linear: true});
    }
    frames.forEach(b => b.setAttribute("aria-pressed", b.dataset.frame === name));
  }
  for (const button of frames) button.onclick = () => frame(button.dataset.frame);
  for (const type of ["dragstart", "zoomstart"]) map.on(type, () =>
    frames.forEach(b => b.setAttribute("aria-pressed", false)));

  function drawContours(lines, updateChart) {
    byId("levels").replaceChildren();
    const features = lines.map(({cm, paths, stroke}, i) => ({
      type: "Feature", properties: {cm, color: stroke || selected.observation_bands[i + 1].color},
      geometry: {type: "MultiLineString", coordinates: paths}
    }));
    map.getSource("contours").setData({type: "FeatureCollection", features});
    map.setFilter("contours", null);
    for (const {properties: {cm, color}} of features) {
      const button = element("button", Number(cm.toPrecision(5)));
      button.dataset.cm = cm;
      button.style.setProperty("--stroke", color);
      button.setAttribute("aria-pressed", true);
      button.onclick = () => {
        button.setAttribute("aria-pressed", button.getAttribute("aria-pressed") !== "true");
        const visible = [...byId("levels").children].filter(b => b.getAttribute("aria-pressed") === "true");
        updateChart?.(new Set(visible.map(b => Number(b.dataset.cm))));
        map.setFilter("contours", ["in", "cm", ...visible.map(b => Number(b.dataset.cm))]);
      };
      byId("levels").append(button);
    }
  }

  function showCase(phase, keep, filters, definite) {
    byId("age").textContent = active.age;
    byId("phase-guide").hidden = !active.joint;
    byId("compare-guide").hidden = !active.joint;
    byId("ash-guide").hidden = !active.beds.some(([name]) => /CIA|coignimbrite/i.test(name));
    byId("name").textContent = active.title;
    const key = fieldKey;
    const dataOnly = key === "Data";
    byId("data").setAttribute("aria-pressed", dataOnly);
    byId("detail").classList.toggle("observations", dataOnly);
    frames.find(b => b.dataset.frame === "full").hidden = dataOnly;
    byId("data-filters").hidden = !dataOnly;
    byId("unmapped").hidden = true;
    byId("shapes").children[Object.keys(shapes).indexOf("report")].hidden = true;
    byId("shapes").hidden = dataOnly;
    byId("uses").hidden = byId("use-note").hidden = !dataOnly;
    if (dataOnly) return showObservations(phase, filters, definite);
    const single = key === "Single";
    const joint = !single;
    byId("single-info").hidden = !single;
    const layer = single ? phase : phase.layers[key];
    selected = joint ? {...layer, rows: constraintRows(phase, key)} : {...layer};
    selected.observation_bands = thicknessBands(layer.observation_bands);
    byId("shapes").children[Object.keys(shapes).indexOf("packages")].hidden =
      !selected.rows.some(row => row.qualifier === "packages");
    const bedOnly = selected.rows.filter(row => row.qualifier === "bed_only");
    byId("shapes").children[Object.keys(shapes).indexOf("bed_only")].hidden = !bedOnly.length;
    const neutral = {color: "#485164"};
    for (const row of selected.rows) {
      if (row.shared || row.qualifier === "bed_only" || row.qualifier === "packages") {
        row.band = neutral;
        continue;
      }
      for (const field of ["thickness_cm", "lower_cm", "upper_cm"]) row[field] = cleanCm(row[field]);
      row.band = selected.observation_bands.find(b => b.upper_cm === null || row.thickness_cm < b.upper_cm);
    }
    if (joint) {
      byId("field").replaceChildren(...phase.keys.map(k => {
        const option = element("option", phaseLabel(k, phase) + " · " + formatVolume(phase.layers[k].km3));
        option.value = k;
        return option;
      }));
      byId("field").value = key;
    }
    byId("mode").hidden = false;
    byId("joint").hidden = !active.joint;
    byId("single").setAttribute("aria-pressed", single);
    byId("joint").setAttribute("aria-pressed", joint);
    byId("layer-choice").hidden = byId("evidence").hidden = !joint;
    byId("row-options").hidden = !joint;
    byId("map-label").hidden = false;
    byId("map-label").textContent = joint ? phaseLabel(key, phase) : "Whole deposit";
    const sparse = joint ? phase.update.sparse : null;
    const unresolved = ["Joint", "Subtotal", "Unassigned"].includes(key) && sparse.unresolved.length;
    byId("unit").textContent = mapSummary(key, phase) + (unresolved ?
      " Some layers cannot be matched reliably to a phase. They have no separate volume estimate." : "");
    if (joint) {
      const included = byId("included");
      const layers = includedLayers(phase, key);
      included.hidden = !layers.length;
      included.replaceChildren(element("strong", "Included in this estimate"));
      for (const name of layers) {
        const link = element("a", phaseLabel(name, phase).replace(/^\d+\. /, ""));
        link.href = "#" + active.slug + "/" + encodeURIComponent(name);
        included.append(link);
      }
      if (key === "Joint" || key === "Subtotal")
        showUnmapped(active.slug, phase);
    }
    byId("geology").open = true;
    byId("shapes").children[Object.keys(shapes).indexOf("inferred")].hidden = key !== "Unassigned";
    const partial = single && layer.rows.filter(r => r.completeness === "partial").length;
    byId("review").textContent = joint ? reviewText(active.joint.note, active.slug) :
      partial + " of " + layer.rows.length +
      " sections are incomplete. At those sites the original deposit may have been thicker.";
    let warning = joint ? describePhase(phase, key) : describeSingle(layer);
    if (single && active.joint_kind === "local_only")
      warning += " The phase map leaves out layers with too few observations to estimate their extent.";
    if (layer.tail_km3 > layer.km3/2) warning += " Over half of this volume is extrapolated.";
    byId("warning").textContent = warning;
    byId("warning").hidden = !warning;
    const bends = byId("bends").querySelector("tbody");
    bends.replaceChildren();
    for (const [label, g] of [["Map", selected.bends.geometry], ["Thin", selected.bends.thin_geometry]]) {
      const row = bends.insertRow();
      const heading = element("th", label + " " + g.resolved + "/" + g.levels);
      heading.scope = "row";
      row.append(heading);
      for (const n of [g.loops, g.inward, g.outward]) row.insertCell().textContent = n;
    }
    const {km3, tail_km3: tail} = layer;
    const anchor = joint ? phase.components[key]?.anchor_cm : layer.anchor_cm;
    const share = km3 ? tail / km3 : 0;
    byId("basis").textContent = key === "Subtotal" || (key === "Joint" && sparse.kind === "local_only")
      ? "Partial bulk volume" : "Bulk fallout volume";
    byId("volume").textContent = formatVolume(km3);
    byId("inside").parentElement.hidden = !km3;
    byId("inside").style.width = (100 * (1 - share)) + "%";
    byId("partition-labels").hidden = !km3;
    const how = anchor ? "beyond the " + Number(anchor.toPrecision(3)) + " cm contour" : "by extending each layer beyond its own outer reference contour";
    byId("volume-note").textContent = km3
      ? (100 * share).toFixed(1) + "% of the volume is estimated " + how + "."
      : "Too few observations to draw the contours needed for a volume estimate.";
    const home = repo + "/tree/main/eruptions/" + active.slug;
    byId("case").href = home;
    byId("packet").href = joint ? repo + "/blob/main/docs/methods/joint-sps.md" : repo + "/blob/main/docs/methods/section-evidence.md";
    byId("packet").textContent = joint ? "How the layers add up" : "Method and results";
    byId("reported").href = repo + "/blob/main/data/" + active.reported;
    const phases = byId("phases");
    phases.hidden = !active.phases_file;
    if (active.phases_file) phases.href = repo + "/blob/main/data/" + active.phases_file;
    else phases.removeAttribute("href");
    byId("download").textContent = single ? "Sites CSV · sections used in the model ↓" : "Observations CSV ↓";
    if (single) download(byId("download"), Object.keys(layer.rows[0]).filter(k => k !== "band"),
                         layer.rows, active.slug + "-sections.csv");
    else download(byId("download"), columns, active.rows, active.slug + "-observations.csv");
    const evidence = byId("phase-download");
    evidence.hidden = !active.phases_file;
    evidence.removeAttribute("aria-disabled");
    const filename = active.slug + "-phase-evidence.csv";
    const slug = active.slug;
    if (active.joint) {
      const ready = saved.get(slug);
      if (ready) download(evidence, ready.columns, ready.records, filename);
      else {
        if (evidence.href.startsWith("blob:")) URL.revokeObjectURL(evidence.href);
        evidence.href = phases.href;
        evidence.removeAttribute("download");
      }
    } else if (!evidence.hidden) {
      csvFile(evidence, active.table, filename);
    }
    evidence.onclick = async e => {
      if (evidence.hasAttribute("download")) return;
      e.preventDefault();
      if (evidence.getAttribute("aria-disabled")) return;
      evidence.setAttribute("aria-disabled", "true");
      const request = edition;
      try {
        const data = await loadPhases(active);
        if (request !== edition) return;
        download(evidence, data.columns, data.records, filename);
        evidence.click();
      } catch {
        if (request !== edition) return;
        byId("status").textContent = "Could not load phase evidence. Use the phase table link below.";
        byId("status").hidden = false;
      } finally {
        if (request === edition) evidence.removeAttribute("aria-disabled");
      }
    };
    const fitLink = byId("section-download");
    fitLink.hidden = !(joint && phase.section_fit);
    if (!fitLink.hidden) {
      const fits = phaseRows(phase, "Unassigned", false, true).map(r => ({
        SectionID: r.site_id, Lon: r.lon, Lat: r.lat, Kind: r.qualifier,
        lower_cm: cleanCm(r.lower_cm) || "", upper_cm: Number.isFinite(r.upper_cm) ? cleanCm(r.upper_cm) : "",
        excess_scope: phase.menu.Unassigned, sparse_beds: sparse.known.join(" | "),
        sparse_lower_cm: r.budget?.lower_cm ?? "", sparse_shortfall_cm: r.budget?.deficit_cm ?? "",
        initial_positive: Boolean(r.seed), fitted_named_cm: r.fit[0],
        fitted_unassigned_cm: r.fit[1], fitted_sum_cm: r.fit[0] + r.fit[1]
      }));
      download(fitLink, Object.keys(fits[0]), fits, active.slug + "-complete-sections.csv");
    }
    const bands = selected.observation_bands;
    showBands(bands);
    const members = single ? ["Single"] : layer.members;
    const label = single ? "Whole deposit" : phaseLabel(key, phase);
    prediction = {label, members, phase};
    const fit = active.fits[key];
    const overlay = byId("fit-lines");
    overlay.parentElement.hidden = !fit;
    if (!keep || !fit) overlay.checked = false;
    const meta = fit && (single ? phase : phase.components[key]);
    const request = currentGrid();
    const volumes = request.data.then(grid => enclosedVolume(grid, members, phase, meta));
    volumes.catch(() => { if (gridRequest === request) gridRequest = null; });
    if (fit) {
      drawCurve(fit, meta, volumes);
      overlay.onchange = () => {
        selected.displayLines = overlay.checked ? fit.lines.map(([,cm,paths], i) => ({
          cm, paths: paths.map(decodePath), stroke: i < fit.count ? fitColor : tailColor
        })).filter(line => line.paths.length) : selected.lines;
        drawContours(selected.displayLines);
        byId("map-label").textContent = overlay.checked ? "Volume contours · " + label : label;
      };
      overlay.onchange();
    } else {
      overlay.onchange = null;
      const points = selected.lines.map(({cm, paths}, i) =>
        [contourRoot(active.vent, paths), cm, bands[i + 1].color]);
      const plot = visible => drawCurve({lines: points.filter(([,cm]) => !visible || visible.has(cm))}, null, volumes);
      drawContours(selected.lines, plot);
      plot();
    }
    const unit = " sections used in this model";
    byId("count").textContent = selected.rows.length.toLocaleString("en-US") + unit +
      (bedOnly.length ? " · " + bedOnly.length + " with bed limits only" : "");
    drawSites(key, joint, keep);
  }

  function showBands(bands) {
    byId("thickness-bands").replaceChildren(...bands.map(b => {
      const item = element("li", bandLabel(b));
      item.prepend(swatch(b.color));
      return item;
    }));
  }

  function showObservations(records, filters, definite) {
    byId("mode").hidden = false;
    byId("single").setAttribute("aria-pressed", false);
    byId("joint").setAttribute("aria-pressed", false);
    byId("joint").hidden = !active.joint;
    byId("layer-choice").hidden = byId("row-options").hidden = true;
    byId("unit").textContent = "Shapes show which models use the readings. Colors show thickness or limits. Select a site for all records." +
      (records.some(r => r.Phases === "undifferentiated") ? " Undifferentiated means the source did not distinguish phases." : "");
    byId("map-label").hidden = false;
    byId("map-label").textContent = "All data";
    byId("levels").replaceChildren();
    byId("curve").replaceChildren();
    byId("fit-lines").onchange = null;
    show.checked = true;
    const names = phaseNames(records);
    const chosen = new Set(names.filter(name => filters.includes(name)));
    const readings = allObservations(active, records);
    annotateUses(readings, singles.get(active.slug), saved.get(active.slug));
    const matching = filterReadings(readings, chosen, false);
    const certain = filterReadings(matching, chosen, true);
    const canRestrict = certain.length > 0 && certain.length < matching.length;
    const onlyCertain = canRestrict && definite;
    const rows = onlyCertain ? certain : matching;
    const options = byId("data-phases");
    const scroll = options.scrollTop;
    options.replaceChildren();
    function option(name, pressed) {
      const button = element("button", name ? dataLabel(name, active.slug) : "All data");
      button.setAttribute("aria-pressed", pressed);
      button.onclick = () => {
        const next = new Set(chosen);
        if (!name) next.clear();
        else if (next.has(name)) next.delete(name);
        else next.add(name);
        location.hash = dataHash(active.slug, next, onlyCertain);
      };
      options.append(button);
    }
    option("", !chosen.size);
    for (const name of names) option(name, chosen.has(name));
    options.scrollTop = scroll;
    byId("certainty").hidden = !canRestrict;
    byId("definite").checked = onlyCertain;
    byId("definite").onchange = e => { location.hash = dataHash(active.slug, chosen, e.target.checked); };
    if (chosen.size) {
      byId("map-label").textContent = chosen.size > 3 ? chosen.size + " selected groups" :
        [...chosen].map(name => dataLabel(name, active.slug)).join(" · ");
      byId("unit").textContent = "Each reading includes at least one selected group. If several layers were measured together, the value is their combined thickness." +
        (matching.length > certain.length && !onlyCertain ? " Possible assignments are included." : "");
    }
    selected = {rows, lines: []};
    const reportBand = {color: "#fafafa"};
    const reports = rows.filter(r => r.qualifier === "report").length;
    const edges = [null, 1, 10, 100, 1000, null];
    const bands = thicknessBands(edges.slice(1).map((upper_cm, i) => ({lower_cm: edges[i], upper_cm})));
    for (const row of rows) {
      if (row.qualifier === "report") {
        row.band = reportBand;
        continue;
      }
      const value = Number(row.thickness_cm || row.lower_cm);
      row.band = bands.find(b => b.upper_cm === null || value < b.upper_cm);
    }
    showBands(bands);
    byId("count").textContent = (rows.length - reports).toLocaleString("en-US") +
      (rows.length - reports === 1 ? " reading" : " readings") +
      (reports ? " · " + reports + (reports === 1 ? " report" : " reports") : "");
    byId("download").textContent = chosen.size ? "Filtered readings CSV ↓" : reports ? "Readings and reports CSV ↓" : "All readings CSV ↓";
    download(byId("download"), ["site_id", "site_name", "evidence", "phase", "attribution", "lat", "lon",
      "qualifier", "thickness_cm", "lower_cm", "upper_cm", "source",
      "use", "whole_deposit_use", "by_phase_use",
      ...(reports ? ["status", "confidence", "notes", "reported_fallout_limit_cm"] : [])], rows, active.slug + (chosen.size ? "-filtered" : "") + "-readings.csv");
    byId("case").href = repo + "/tree/main/eruptions/" + active.slug;
    byId("reported").href = repo + "/blob/main/data/" + active.reported;
    byId("phases").href = repo + "/blob/main/data/" + active.phases_file;
    byId("phases").hidden = false;
    drawSites("Data", false, false);
  }

  function showUseLegend(groups) {
    const visible = new Set(Array.from(groups.values(), siteUse));
    byId("uses").replaceChildren();
    for (const [kind, [name]] of Object.entries(useShapes)) {
      if (!visible.has(kind)) continue;
      const item = element("span", name);
      item.prepend(symbol(kind, useShapes));
      byId("uses").append(item);
    }
  }

  function drawSites(key, joint, keep) {
    const groups = new Map();
    for (const row of selected.rows) {
      const key = [Number(row.lon), Number(row.lat)].join(",");
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(row);
    }
    if (key === "Data") showUseLegend(groups);
    for (const rows of groups.values()) {
      const site = rows[0];
      const colored = key === "Data" && rows.some(r => r.evidence) ? rows.filter(r => r.evidence) : rows;
      const sameBand = colored.every(row => row.band === colored[0].band);
      const mixed = !sameBand || rows.some(row => row.qualifier !== site.qualifier);
      const use = key === "Data" && siteUse(rows);
      const glyph = key === "Data" ? symbol(use, useShapes) :
        symbol(mixed ? "mixed" : site.inferred ? "inferred" : site.qualifier);
      if (rows.some(row => row.shared))
        glyph.classList.add("constraint");
      if (sameBand) glyph.style.color = colored[0].band.color;
      else if (key === "Data") glyph.style.color = "#fafafa";
      const distinct = joint ? rows.filter((r, i) => rows.findIndex(s => s.site_id === r.site_id) === i) : rows;
      const reading = key === "Data" && rows.length > 1 ? useShapes[use][0] + " · Select for details" :
        site.qualifier === "report" ? reportLabel(site) : site.qualifier === "bed_only" ? "Bed limits only" :
        site.qualifier === "packages" ? "Individual layers only" :
        (site.shared ? "Section · " : "") + thickness(site) + " cm";
      const tag = element("span", (site.qualifier === "report" ? site.site_name : site.site_id) + " · " + reading +
        (rows.length > 1 ? " +" + (rows.length - 1) : ""), "site-tag");
      tag.hidden = true;
      glyph.append(tag);
      const node = element("button", "", "station");
      node.append(glyph);
      const open = first => {
        const info = element("div", "");
        const point = map.project(marker.getLngLat());
        const height = map.getContainer().clientHeight;
        const width = map.getContainer().clientWidth;
        if (point.y < 215 || point.y > height - 200 || point.x < 160 || point.x > width - 160)
          map.easeTo({center: marker.getLngLat(), offset: [0, Math.min(50, height / 8)], duration: 250});
        // Whole-deposit rows can combine several original readings. Resolve
        // them from the signed register, never from the fitted section value.
        const event = active;
        const records = key === "Single" && (event.joint
          ? loadPhases(event).then(data => data.records)
          : Promise.resolve(readBedTable(event.table)));
        for (const row of distinct) {
          const part = key === "Data" ? observationPopup(row, active.slug) : joint ? logPopup(row, active.slug) : sectionPopup(row, active.beds, active.slug);
          if (prediction) {
            const observed = element("div", "Loading readings…", "observed");
            const show = log => { observed.textContent = "Observed · " + observedReadings(log, event.slug); };
            if (joint) show(row.log);
            else records.then(log => {
              const ids = new Set(row.evidence.split(" | "));
              const original = log.filter(r => ids.has(r.EvidenceID.trim()) && r.SectionID.trim() === row.site_id);
              if (original.length !== ids.size) throw Error("Missing section readings");
              show(original);
            }).catch(() => { observed.textContent = "Original readings unavailable. Reload to retry."; });
            const constraint = element("div", "Model constraint · " + constraintText(row, key, event.slug), "constraint-text");
            part.firstElementChild.after(observed, constraint, predictedAt(marker.getLngLat(), row));
          }
          if (row === first) info.prepend(part);
          else info.append(part);
        }
        popup.setDOMContent(info).setLngLat(marker.getLngLat()).addTo(map);
      };
      const marker = markerAt(node, [+site.lon, +site.lat],
        (site.site_name || site.site_id) + " · " + reading, () => open(site));
      tags.push({marker, tag});
      for (const row of distinct) {
        const terms = [row.site_id, row.site_name, row.evidence || "", ...(row.log || []).map(r => r.EvidenceID)].map(normalize);
        entries.push({site: row, marker, terms, open: () => open(row)});
      }
    }
    displaySites();
    markerAt(ventButton("selected"), active.vent, active.title + " · Eruption vent", () => {
      if (prediction) pointPopup(ml.LngLat.convert(active.vent));
    });
    const view = map.getBounds(), target = bounds("full");
    if (!keep || view.getNorth() < target.getSouth() || view.getSouth() > target.getNorth() ||
        ![-360, 0, 360].some(d => view.getEast() >= target.getWest() + d && view.getWest() <= target.getEast() + d))
      frame(key === "Data" ? "sites" : "full", true);
    if (key === "Single") byId("name").focus({preventScroll: true});
  }

  async function loadEvent(event) {
    if (event.rows) return;
    const {slug, digest, sites} = event;
    const data = await loadLayer("events/" + slug + ".json", digest);
    const survey = decode({...atlas, features: data.features}, {[slug]: data.sources}).get(slug);
    if (!survey || survey.rows.length !== sites)
      throw Error("Different survey edition");
    Object.assign(event, survey, {terrain: data.terrain, menu: data.menu, table: data.table, beds: data.beds, reports: data.reports, bedOnly: data.bed_only || []});
  }

  const master = byId("master");
  master.onclick = async e => {
    if (master.download) return;
    e.preventDefault();
    if (master.ariaBusy === "true") return;
    master.ariaBusy = "true";
    master.textContent = "Preparing observations…";
    try {
      await Promise.all(all.map(loadEvent));
      download(master, columns, all.flatMap(event => event.rows), "all-observations.csv");
      master.click();
    } catch {
      master.onclick = null;
      master.textContent = "Download from GitHub ↓";
      return;
    } finally {
      master.ariaBusy = "false";
    }
    master.textContent = "Download all observations ↓";
  };

  async function loadPhases(event) {
    if (!saved.has(event.slug)) {
      const data = await loadLayer("phases/" + event.slug + ".json", event.joint.digest);
      verifyModel(data, atlas.methods, "joint");
      saved.set(event.slug, preparePhases(data, event));
    }
    return saved.get(event.slug);
  }

  async function render() {
    const request = ++edition;
    const [slug, encoded, selection, certainty] = location.hash.slice(1).split("/");
    const next = cases.get(slug);
    let phase, key, filters = [];
    const same = next && next === active;
    const status = byId("status");
    status.hidden = true;
    if (next) {
      try {
        key = encoded ? decodeURIComponent(encoded) : next.opening;
        if (key === "Survey") {
          key = "Single";
          history.replaceState(null, "", "#" + slug + "/Single");
        }
        if (!next.rows) {
          status.textContent = "Loading eruption…";
          status.hidden = false;
          await loadEvent(next);
          if (request !== edition) return;
        }
        const single = key === "Single";
        if (key !== "Data" && !next.fits) {
          const fits = await loadLayer("fits/" + slug + ".json", next.fit_digest);
          if (fits.prediction_digest !== next.grid || fits.sections !== next.section_digest ||
              fits.phases !== next.joint?.digest)
            throw Error("Different section, phase or prediction grid edition");
          next.fits = fits;
          if (request !== edition) return;
        }
        status.textContent = key === "Data" ? "Loading observations…" :
          single ? "Loading sections…" : "Loading phase maps…";
        status.hidden = false;
        if (single || key === "Data") {
          if (!singles.has(slug)) {
            const data = await loadLayer("sections/" + slug + ".json", next.section_digest);
            verifyModel(data, atlas.methods, "single");
            if (data.slug !== slug || data.sha256 !== next.section_sha256 ||
                data.rows.length !== next.section_count) throw Error("Different section edition");
            singles.set(slug, data);
          }
          phase = singles.get(slug);
          if (key === "Data") {
            if (selection) filters = selection.split(",").map(decodeURIComponent);
            phase = next.joint ? (await loadPhases(next)).records : readBedTable(next.table);
          }
        } else {
          phase = await loadPhases(next);
          if (!phase.keys.includes(key)) throw Error("Unknown phase");
        }
      } catch (error) {
        if (request !== edition) return;
        // An old layer must never appear under a new phase or eruption.
        resetMap();
        active = selected = fieldKey = undefined;
        setTerrain();
        byId("site-key").hidden = true;
        byId("detail").hidden = byId("map-label").hidden = byId("scales").hidden = true;
        byId("overview").hidden = false;
        list();
        const single = key === "Single";
        status.replaceChildren(element("span", "Could not load this map. "));
        const back = element("a", "Back to catalogue");
        back.href = "#world";
        status.append(back);
        status.hidden = false;
        console.error(error);
        return;
      }
    }
    if (request !== edition) return;
    status.hidden = true;
    const filtering = same && key === "Data" && fieldKey === key;
    if (!filtering) document.querySelector("aside").scrollTop = 0;
    if (!same) byId("diagnostics").open = false;
    entries.length = tags.length = 0;
    query.value = "";
    search();
    active = next;
    fieldKey = key;
    resetMap();
    setTerrain(active);
    byId("site-key").hidden = !active;
    byId("vent-label").textContent = active ? "Eruption vent" : "Volcano";
    byId("overview").hidden = !!active;
    byId("detail").hidden = byId("scales").hidden = !active;
    byId("map-label").hidden = true;
    document.title = active ? active.title + " · Tephra atlas" : "Tephra atlas · Fallout thickness and isopachs";
    if (active) return showCase(phase, same, filters, certainty === "definite");
    if (request === 1) world();
    else map.stop();
    volcanoes.forEach(volcanoMarker);
    list();
  }

  byId("show-sites").onchange = displaySites;
  byId("sort").onchange = list;
  const reverse = byId("reverse");
  reverse.onclick = () => {
    reverse.setAttribute("aria-pressed", reverse.getAttribute("aria-pressed") !== "true");
    for (const option of byId("sort").options)
      [option.textContent, option.dataset.reverse] = [option.dataset.reverse, option.textContent];
    list();
  };
  byId("filter").oninput = list;
  window.addEventListener("hashchange", () => render());
  window.addEventListener("resize", () => {
    map.resize();
    const current = frames.find(b => b.getAttribute("aria-pressed") === "true");
    if (active && current) frame(current.dataset.frame);
  });
  map.on("mousemove", "contours", e => {
    if (e.features.length) tip.setLngLat(e.lngLat).setText(Number(e.features[0].properties.cm.toPrecision(5)) + " cm").addTo(map);
  });
  map.on("mouseleave", "contours", () => tip.remove());
  return render();
}

async function loadLayer(path, digest, binary = false) {
  const response = await fetch(path + (digest ? "?v=" + digest : ""), {cache: digest ? "no-cache" : "no-store"});
  if (!response.ok) throw Error("Catalogue request failed for " + path);
  if (!digest || !globalThis.crypto?.subtle) return binary ? response.arrayBuffer() : response.json();
  const raw = await response.arrayBuffer();
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", raw));
  if (Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("") !== digest)
    throw Error("Stale atlas asset " + path);
  if (binary) return raw;
  return JSON.parse(new TextDecoder().decode(raw));
}

loadLayer("atlas-index.json").then(start)
  .catch(error => {
    byId("status").hidden = false;
    byId("status").textContent = "Could not load the atlas. Reload the page or use the catalogue and CSV links.";
    console.error(error);
  });
