"use strict";

const byId = id => document.getElementById(id);
const repo = "https://github.com/siyulai21/tephra-fallout-isopachs";
const model = "steered-phase-shapes";
const shapes = {
  measurement: ["Measured", "M8 2a6 6 0 1 0 0 12a6 6 0 1 0 0-12"],
  lower_limit: ["Minimum", "M8 1L15 14H1Z"],
  upper_limit: ["Upper limit", "M1 2H15L8 15Z"],
  interval: ["Interval", "M8 1L15 8L8 15L1 8Z"],
  mixed: ["Mixed", "M6 1H10V6H15V10H10V15H6V10H1V6H6Z"]
};

function symbol(kind) {
  const icon = element("span", "");
  icon.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
    <path d="${shapes[kind][1]}" fill="currentColor" stroke="#132f36" stroke-linejoin="round"/>
  </svg>`;
  return icon;
}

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

// Keep sites and contour fragments on the world copy closest to the vent.
function latLng([lon, lat], reference) {
  lon = Number(lon);
  lat = Number(lat);
  return [lat, lon + 360 * Math.round((reference - lon) / 360)];
}

function decode(atlas, sources) {
  const cases = new Map();
  for (const {geometry: g, properties: p} of atlas.features) {
    if (g.type === "Point") {
      if (p.model !== model) throw new Error("The atlas and model editions differ. Reload the page.");
      cases.set(p.slug, {...p, vent: g.coordinates, lines: []});
    }
  }
  for (const {geometry: g, properties: p} of atlas.features) {
    const event = cases.get(p.slug);
    if (g.type === "MultiLineString") {
      event.lines.push({cm: p.cm, paths: g.coordinates});
    } else if (g.type === "MultiPoint") {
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
  for (const event of cases.values()) {
    for (const row of event.rows) {
      const cm = Number(row.qualifier === "interval" ? row.lower_cm : row.thickness_cm);
      row.band = event.observation_bands.find(band => band.upper_cm === null || cm < band.upper_cm);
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
  role.append(element("summary", "Model role"));
  if (text) role.append(text);
  return role;
}

function thickness(row) {
  if (row.qualifier === "interval") return row.lower_cm + "–" + row.upper_cm;
  return {measurement: "", lower_limit: "≥", upper_limit: "≤"}[row.qualifier] + row.thickness_cm;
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
  if (!doi) return element("small", "No source DOI recorded");
  const link = element("a", "Source DOI");
  link.href = "https://doi.org/" + doi;
  link.title = doi;
  link.target = "_blank";
  link.rel = "noopener";
  return link;
}

function siteInfo(row) {
  const box = element("article", "");
  const reading = element("div", eventNames[row.qualifier] + " · " + thickness(row) + " cm");
  reading.prepend(swatch(row.band.color), " ");
  const link = element("a", row.site_id + " · row " + row.source_row);
  link.href = byId("reported").href + "#L" + row.source_row;
  link.target = "_blank";
  link.rel = "noopener";
  box.append(element("b", row.site_name || row.site_id), reading,
             element("div", byId("unit").textContent), modelRole(row.fit_event), coordinates(row.lat, row.lon),
             link, " · ", doiLink(row.source_doi), document.createElement("br"), element("small", row.source));
  return box;
}

function start(atlas) {
  if (atlas.contour_policy !== "segmented-sps-v1") throw Error("Unknown atlas edition");
  const all = atlas.events;
  const cases = new Map(all.map(e => [e.slug, e]));
  const columns = [...atlas.columns, "fit_event", "source"];
  byId("totals").textContent = all.length + " eruptions  ·  " + all.reduce((n, e) => n + e.section_count, 0).toLocaleString() + " sections";

  for (const [kind, [name]] of Object.entries(shapes)) {
    const item = element("span", name);
    item.prepend(symbol(kind));
    byId("shapes").append(item);
  }
  byId("key").open = matchMedia("(min-width: 1100px)").matches;
  const map = L.map("map", {zoomControl: false, minZoom: 0, zoomSnap: 0.25, maxZoom: 18});
  // Static rasters are sampled in Leaflet's spherical Mercator projection.
  // Repeating the global sheet keeps background relief across the date line.
  const relief = L.layerGroup().addTo(map);
  const world = atlas.world[0];
  for (const offset of [-360, 0, 360]) {
    L.imageOverlay("terrain/world.webp", world.bounds.map(([y, x]) => [y, x + offset]),
      {pane: "tilePane", zIndex: 0}).addTo(map);
  }
  map.attributionControl.addAttribution('<a href="' + repo + '/blob/main/THIRD_PARTY_NOTICES.md">NOAA · Copernicus · GSHHG</a>');
  const base = byId("base");
  let tiles;
  base.onchange = () => {
    tiles?.remove();
    if (base.value === "relief") return;
    const street = base.value === "street";
    const service = "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer";
    const osm = '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>';
    const layer = L.tileLayer(street ? "https://tile.openstreetmap.org/{z}/{x}/{y}.png" : service + "/tile/{z}/{y}/{x}", {
      attribution: street ? osm : '<a href="' + service + '">Esri, HERE, Garmin, GIS community</a> · ' + osm,
      minNativeZoom: street ? 0 : 2, zIndex: 10, maxZoom: 18
    });
    tiles = layer;
    layer.once("tileerror", () => {
      if (tiles === layer) {
        layer.remove();
        base.value = "relief";
      }
    });
    layer.addTo(map);
  };
  if (navigator.onLine) base.onchange();
  else base.value = "relief";
  byId("drawer").onclick = () => {
    const expanded = document.body.classList.toggle("expanded");
    byId("drawer").textContent = expanded ? "Show details" : "Expand map";
    byId("drawer").setAttribute("aria-expanded", expanded);
    map.invalidateSize({animate: false});
  };
  for (const id of ["all", "none"]) byId(id).onclick = () => {
    for (const button of byId("levels").children)
      if (button.getAttribute("aria-pressed") !== String(id === "all")) button.click();
  };
  let terrainSlug;
  function setTerrain(slug) {
    if (slug === terrainSlug) return;
    terrainSlug = slug;
    relief.clearLayers();
    (cases.get(slug)?.terrain || []).forEach((layer, i) => {
      L.imageOverlay("terrain/" + layer.name + ".webp", layer.bounds, {
        pane: "tilePane", zIndex: i+1, alt: layer.source + " " + layer.arcseconds + " arcseconds"
      }).addTo(relief);
    });
  }
  L.control.zoom({position: "topright"}).addTo(map);
  L.control.scale({imperial: false}).addTo(map);
  const overlay = L.layerGroup().addTo(map);
  const stations = L.layerGroup();
  const frames = [...byId("scales").querySelectorAll("button")];
  let active, selected, fieldKey, edition = 0;
  const saved = new Map();
  const singles = new Map();
  byId("phase-count").textContent = all.filter(e => e.packages).length;
  byId("only-joint").onchange = () => render();
  byId("survey").onclick = () => { location.hash = active.slug + "/Survey"; };
  byId("single").onclick = () => { location.hash = active.slug + "/Single"; };
  byId("joint").onclick = () => { location.hash = active.slug + "/Joint"; };
  byId("field").onchange = () => { location.hash = active.slug + "/" + encodeURIComponent(byId("field").value); };
  byId("show-rows").onchange = () => render(true);
  const position = coords => latLng(coords, active ? active.vent[0] : coords[0]);
  const go = event => { location.hash = event.slug; };

  function vent(event) {
    const size = active ? 19 : 15;
    const icon = L.divIcon({html: '<span class="vent"></span>', iconSize: [size, size],
                            className: active ? "selected" : "eruption"});
    const marker = L.marker(position(event.vent), {icon,
                            zIndexOffset: 1000}).addTo(overlay);
    marker.bindTooltip(element("b", [event.title, event.age, formatVolume(event.km3)].join(" · ")));
    marker.on("click", () => {
      if (active) return marker.openTooltip();
      // Co-located vents and close neighbours must all remain selectable.
      const here = map.latLngToLayerPoint(marker.getLatLng());
      const nearby = all.filter(e => map.latLngToLayerPoint(position(e.vent)).distanceTo(here) < 16);
      if (nearby.length === 1) return go(event);
      const options = element("div", "");
      for (const other of nearby) {
        const button = element("button", [other.title, other.age, formatVolume(other.km3)].join(" · "));
        button.onclick = () => go(other);
        options.append(button, document.createElement("br"));
      }
      map.openPopup(options, marker.getLatLng());
    });
  }

  function list() {
    const query = normalize(byId("filter").value.trim());
    const matches = all.filter(e => (!byId("only-joint").checked || e.packages) && normalize([e.title, e.slug, e.age, e.unit].join(" ")).includes(query));
    const result = byId("list");
    result.replaceChildren();
    const sort = byId("sort").value;
    matches.sort((a, b) => (sort === "title" ? 0 : (b[sort] ?? -Infinity) - (a[sort] ?? -Infinity))
      || a.title.localeCompare(b.title));
    for (const event of matches) {
      const button = element("button", "", "row");
      const name = element("span", "");
      name.append(element("b", event.title), element("small", event.age + " · " + formatVolume(event.km3) + " · " + event.section_count + " sections" + (event.packages ? "  ·  " + event.packages + " phases" : "")));
      button.append(name, element("span", "→", "arrow"));
      button.onclick = () => go(event);
      result.append(button);
    }
    if (!matches.length) result.append(element("p", "No match. Try another name, unit or year."));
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
      const button = element("button", site.site_id + " · " + site.site_name);
      button.type = "button";
      button.onclick = () => {
        query.value = site.site_id;
        results.hidden = true;
        byId("site-status").textContent = "";
        show.checked = true;
        displaySites();
        map.setView(marker.getLatLng(), Math.max(12, map.getZoom()), {animate: false});
        // Put the requested record first, even at a shared position.
        marker.closePopup();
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
    const size = map.getSize();
    const used = [];
    const points = enabled ? tags.map(t => map.latLngToContainerPoint(t.marker.getLatLng())) : [];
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
  map.on("moveend zoomend", displayLabels);

  function displaySites() {
    if (show.checked) stations.addTo(map);
    else stations.remove();
    displayLabels();
  }

  function bounds(name) {
    let coords = active.views[name];
    if (name === "sites") coords = [active.vent, ...selected.rows.map(r => [r.lon, r.lat])];
    if (name === "full" && fieldKey && selected.lines.length) {
      coords = [active.vent, ...selected.lines.flatMap(line => line.paths.flat())];
    }
    if (coords.length < 2) coords = active.views.proximal;
    return L.latLngBounds(coords.map(position));
  }

  function frame(name) {
    map.fitBounds(bounds(name), {padding: [22, 50], animate: false});
    frames.forEach(b => b.setAttribute("aria-pressed", b.dataset.frame === name));
  }
  for (const button of frames) button.onclick = () => frame(button.dataset.frame);
  map.on("dragstart zoomstart", () => frames.forEach(b => b.setAttribute("aria-pressed", false)));

  function showCase(phase, keep, changeRows) {
    byId("age").textContent = active.age;
    byId("name").textContent = active.title;
    const key = fieldKey;
    const single = key === "Single";
    const joint = !!key && !single;
    byId("single-info").hidden = !single;
    const layer = single ? phase : joint && phase.layers[key];
    const raw = byId("show-rows").value === "all";
    const context = byId("show-rows").value === "sections";
    selected = joint ? {...layer, rows: phaseRows(phase, context ? "Joint" : key, raw)}
      : single ? layer : active;
    if (layer) {
      for (const row of selected.rows) {
        row.band = selected.observation_bands.find(b => b.upper_cm === null || row.thickness_cm < b.upper_cm);
      }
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
    byId("survey").setAttribute("aria-pressed", !layer);
    byId("single").setAttribute("aria-pressed", single);
    byId("joint").setAttribute("aria-pressed", joint);
    byId("layer-choice").hidden = byId("evidence").hidden = !joint;
    byId("row-options").hidden = !joint;
    byId("map-label").hidden = false;
    const title = joint ? phaseLabel(key, phase) : single ? "Whole deposit" : "Source survey";
    byId("map-label").textContent = title;
    byId("unit").textContent = active.unit;
    byId("caution").hidden = !active.provisional;
    byId("geology").open = true;
    byId("review").textContent = (joint ? active.joint.note + " " : "") + (layer ? "Source survey · " : "") + active.review;
    let warning = joint ? describePhase(phase, key, raw) : single ? describeSingle(layer)
      : active.caution?.replaceAll("extended-perimeter", "sparse outer sites")
          .replaceAll("model-slope", "estimated thinning rate");
    if (joint && context) byId("row-note").textContent =
      "Markers show whole-section constraints. Select one to compare every fitted contribution at this site.";
    if (layer && layer.tail_km3 > layer.km3/2) warning += " Over half of this volume is extrapolated.";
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
    const km3 = layer ? layer.km3 : active.principal_volume_km3;
    const tail = layer ? layer.tail_km3 : active.tail_km3;
    const anchor = joint ? phase.components[key]?.anchor_cm : single ? layer.anchor_cm : active.terminal_cm;
    const share = km3 ? tail / km3 : 0;
    byId("basis").textContent = joint && key === "Unassigned" ? "Inferred excess" :
      joint && (key === "Subtotal" || (key === "Joint" && !phase.components.Unassigned)) ?
        "Named subtotal" : "Bulk fallout";
    byId("volume").textContent = formatVolume(km3);
    byId("inside").parentElement.hidden = !km3;
    byId("inside").style.width = (100 * (1 - share)) + "%";
    byId("partition-labels").hidden = !km3;
    const how = anchor ? "the " + Number(anchor.toPrecision(3)) + " cm contour" : "the outer supported contours of each phase";
    byId("volume-note").textContent = km3
      ? (100 * share).toFixed(1) + "% of the volume is estimated beyond " + how + "."
      : "Too few supported contours for a volume estimate.";
    byId("joint-error").hidden = !layer;
    for (const id of ["scores", "scores-note", "gap"]) byId(id).hidden = !!layer;
    byId("gap").textContent = "The widest gap between sampled bearings spans " + active.gap_deg +
      "°. It contains " + (100 * active.gap_fraction).toFixed(1) + "% of the segmented single-field volume.";
    const minimaOnly = Number.isFinite(active.geographic_minimum_nll);
    byId("scores").caption.textContent = minimaOnly ? "Native fit · withheld minima" : "Native fit · withheld beds";
    byId("scores-note").textContent = minimaOnly
      ? "Loss tests the probability of exceeding each minimum. No measured totals are available for coverage."
      : "Lower log loss is better. Coverage measures how often a bed falls within its 95% prediction interval.";
    for (const design of ["geographic", "distal"]) {
      const loss = active[design + (minimaOnly ? "_minimum_nll" : "_measured_negative_log_score")];
      const rate = active[design + "_measured_coverage95"];
      const absolute = active[design + "_measured_absolute_log_error"];
      byId(design + "-absolute").textContent = Number.isFinite(absolute) ? absolute.toFixed(3) : "—";
      byId(design + "-loss").textContent = Number.isFinite(loss) ? loss.toFixed(3) : "—";
      const cell = byId(design + "-coverage");
      cell.textContent = Number.isFinite(rate) ? (100 * rate).toFixed(1) + "%" : "—";
      cell.classList.toggle("below", Number.isFinite(rate) && rate < 0.95);
    }
    const home = repo + "/tree/main/eruptions/" + active.slug;
    byId("case").href = home;
    byId("packet").href = joint ? repo + "/blob/main/docs/methods/joint-sps.md" : single ? repo + "/blob/main/docs/methods/section-evidence.md" : home + "/results/" + active.model;
    byId("packet").textContent = joint ? "How the phases add" : "Method and results";
    byId("reported").href = repo + "/blob/main/data/" + active.reported;
    const phases = byId("phases");
    phases.hidden = !active.phases_file;
    if (active.phases_file) phases.href = repo + "/blob/main/data/" + active.phases_file;
    else phases.removeAttribute("href");
    byId("download").textContent = single ? "Sites CSV · fitted sections ↓" : "Sites CSV · source survey ↓";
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
      const fits = phaseRows(phase, "Unassigned", false).map(r => ({
        SectionID: r.site_id, Lon: r.lon, Lat: r.lat, Kind: r.qualifier,
        lower_cm: r.lower_cm || "", upper_cm: Number.isFinite(r.upper_cm) ? r.upper_cm : "",
        initial_positive: Boolean(r.seed), fitted_named_cm: r.fit[0],
        fitted_unassigned_cm: r.fit[1], fitted_sum_cm: r.fit[0] + r.fit[1]
      }));
      download(fitLink, Object.keys(fits[0]), fits, active.slug + "-complete-sections.csv");
    }
    const bands = selected.observation_bands;
    byId("thickness-bands").replaceChildren(...bands.map(band => {
      const item = element("li", bandLabel(band));
      item.prepend(swatch(band.color));
      return item;
    }));
    byId("levels").replaceChildren();
    selected.lines.forEach(({cm, paths}, i) => {
      const color = bands[i + 1].color;
      const line = L.polyline(paths.map(path => path.map(position)),
        {color, weight: 2.5, smoothFactor: 0}).addTo(overlay);
      line.bindTooltip(cm + " cm", {sticky: true});
      const button = element("button", cm);
      button.style.setProperty("--stroke", color);
      button.setAttribute("aria-pressed", true);
      button.onclick = () => {
        if (overlay.hasLayer(line)) overlay.removeLayer(line);
        else overlay.addLayer(line);
        button.setAttribute("aria-pressed", overlay.hasLayer(line));
      };
      byId("levels").append(button);
    });
    const unit = single || (joint && context) ? " sections" : !joint ? " observations" : raw ? " reported readings" :
      key === "Unassigned" ? " complete sections" : " evidence records";
    byId("count").textContent = selected.rows.length.toLocaleString("en-US") + unit;
    const groups = new Map();
    for (const row of selected.rows) {
      const key = [Number(row.lon), Number(row.lat)].join(",");
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(row);
    }
    for (const rows of groups.values()) {
      const site = rows[0];
      const sameBand = rows.every(row => row.band === site.band);
      const mixed = !sameBand || rows.some(row => row.qualifier !== site.qualifier);
      const glyph = symbol(mixed ? "mixed" : site.qualifier);
      if (joint && !raw && !context && key === "Unassigned" && rows.some(row => !row.seed))
        glyph.classList.add("constraint");
      if (sameBand) glyph.style.color = site.band.color;
      const distinct = joint ? rows.filter((r, i) => rows.findIndex(s => s.site_id === r.site_id) === i) : rows;
      const tag = element("span", site.site_id + " · " + thickness(site) + " cm" +
        (rows.length > 1 ? " +" + (rows.length - 1) : ""), "site-tag");
      tag.hidden = true;
      glyph.append(tag);
      const icon = L.divIcon({html: glyph, className: "station", iconSize: [16, 16]});
      const marker = L.marker(position([site.lon, site.lat]), {icon, keyboard: false});
      marker.bindTooltip(element("span", (site.site_name || site.site_id) + " · " + thickness(site) + " cm"));
      tags.push({marker, tag});
      let first;
      for (const row of distinct) {
        const terms = [row.site_id, row.site_name, row.evidence || "", ...(row.log || []).map(r => r.EvidenceID)].map(normalize);
        entries.push({site: row, marker, terms, open() {
          first = row;
          marker.openPopup();
        }});
      }
      marker.bindPopup(() => {
        const info = element("div", "");
        for (const row of distinct) {
          const part = joint ? logPopup(row) : single ? sectionPopup(row, active.beds) : siteInfo(row);
          if (row === first) info.prepend(part);
          else info.append(part);
        }
        first = null;
        return info;
      }, {maxWidth: 320, autoPanPaddingTopLeft: [8, 82], autoPanPaddingBottomRight: [54, 76]}).addTo(stations);
    }
    displaySites();
    vent(active);
    if (!keep || !map.getBounds().intersects(bounds("full"))) frame("full");
    if (!changeRows && !joint) byId("name").focus({preventScroll: true});
  }

  async function loadEvent(event) {
    if (event.rows) return;
    const {slug, digest, grid, sites} = event;
    const data = await loadLayer("events/" + slug + ".json", digest);
    const survey = decode({...atlas, features: data.features}, {[slug]: data.sources}).get(slug);
    if (survey?.median_grid_sha256 !== grid || survey.rows.length !== sites)
      throw Error("Different survey edition");
    Object.assign(event, survey, {terrain: data.terrain, menu: data.menu, table: data.table, beds: data.beds});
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
      saved.set(event.slug, preparePhases(data, event));
    }
    return saved.get(event.slug);
  }

  async function render(changeRows = false) {
    const request = ++edition;
    const [slug, encoded] = location.hash.slice(1).split("/");
    const next = cases.get(slug);
    let phase, key;
    const same = next && next === active;
    const status = byId("status");
    status.hidden = true;
    if (next) {
      try {
        key = encoded ? decodeURIComponent(encoded) : next.opening;
        if (!next.rows) {
          status.textContent = "Loading eruption…";
          status.hidden = false;
          await loadEvent(next);
          if (request !== edition) return;
        }
        const single = key === "Single";
        status.textContent = single ? "Loading sections…" : "Loading phase maps…";
        status.hidden = false;
        if (key === "Survey") key = undefined;
        else if (single) {
          if (!singles.has(slug)) {
            const data = await loadLayer("sections/" + slug + ".json", next.section_digest);
            if (data.slug !== slug || data.sha256 !== next.section_sha256 ||
                data.rows.length !== next.section_count) throw Error("Different section edition");
            singles.set(slug, data);
          }
          phase = singles.get(slug);
        } else {
          phase = await loadPhases(next);
          if (!phase.keys.includes(key)) throw Error("Unknown phase");
        }
      } catch (error) {
        if (request !== edition) return;
        // An old layer must never appear under a new phase or eruption.
        map.closePopup();
        overlay.clearLayers();
        stations.clearLayers();
        active = selected = fieldKey = undefined;
        setTerrain();
        byId("site-key").hidden = true;
        byId("detail").hidden = byId("map-label").hidden = byId("scales").hidden = true;
        byId("overview").hidden = false;
        list();
        const single = key === "Single";
        status.replaceChildren(element("span", "Could not load this map. "));
        const back = element("a", !next.rows ? "Back to catalogue" : single ? "Open the source survey" : "Open the whole deposit");
        back.href = !next.rows ? "#world" : "#" + slug + (single ? "/Survey" : "/Single");
        status.append(back);
        status.hidden = false;
        console.error(error);
        return;
      }
    }
    if (request !== edition) return;
    status.hidden = true;
    if (!same || (!changeRows && key !== fieldKey)) byId("show-rows").value = "active";
    if (!changeRows) document.querySelector("aside").scrollTop = 0;
    if (!same) byId("diagnostics").open = false;
    entries.length = tags.length = 0;
    query.value = "";
    search();
    active = next;
    fieldKey = key;
    map.closePopup();
    overlay.clearLayers();
    stations.clearLayers();
    setTerrain(active?.slug);
    byId("site-key").hidden = !active;
    byId("overview").hidden = !!active;
    byId("detail").hidden = byId("scales").hidden = !active;
    byId("map-label").hidden = true;
    document.title = active ? active.title + " · Tephra atlas" : "Tephra atlas · Fallout thickness and isopachs";
    if (active) return showCase(phase, same, changeRows);
    map.fitBounds(all.map(e => position(e.vent)), {padding: [22, 30], animate: false});
    all.filter(e => !byId("only-joint").checked || e.packages).forEach(vent);
    list();
  }

  byId("show-sites").onchange = displaySites;
  byId("sort").onchange = list;
  byId("filter").oninput = list;
  window.addEventListener("hashchange", () => render());
  window.addEventListener("resize", () => {
    map.invalidateSize();
    const current = frames.find(b => b.getAttribute("aria-pressed") === "true");
    if (!active && !location.hash.includes("/")) render();
    else if (current) frame(current.dataset.frame);
  });
  return render();
}

async function loadLayer(path, digest) {
  const response = await fetch(path + (digest ? "?v=" + digest : ""), {cache: "no-cache"});
  if (!response.ok) throw Error("Catalogue request failed for " + path);
  if (!digest || !globalThis.crypto?.subtle) return response.json();
  const raw = await response.arrayBuffer();
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", raw));
  if (Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("") !== digest)
    throw Error("Stale atlas asset " + path);
  return JSON.parse(new TextDecoder().decode(raw));
}

loadLayer("atlas-index.json").then(start)
  .catch(error => {
    byId("status").hidden = false;
    byId("status").textContent = "Could not load the atlas. Reload the page or use the catalogue and CSV links.";
    console.error(error);
  });
