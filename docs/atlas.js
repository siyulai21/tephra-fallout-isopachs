"use strict";

const byId = id => document.getElementById(id);
const repo = "https://github.com/siyulai21/tephra-fallout-isopachs";
const model = "steered-phase-shapes";
const symbols = {measurement: "●", lower_limit: "▲", upper_limit: "▼", interval: "◆"};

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
  return [lat, lon + 360 * Math.round((reference - lon) / 360)];
}

function joinLayers(atlas, contours) {
  // Do not overlay cached isopachs on a different grid edition.
  const vents = atlas.features.filter(f => f.geometry.type === "Point");
  if (atlas.contour_policy !== "segmented-sps-v1" || atlas.contour_policy !== contours.contour_policy ||
      vents.length !== Object.keys(contours.grids).length ||
      vents.some(({properties: p}) => contours.grids[p.slug] !== p.median_grid_sha256)) {
    throw new Error("Atlas layers differ. Reload the page.");
  }
  return {...atlas, features: atlas.features.concat(contours.features)};
}

function decode(atlas) {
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
      event.rows = p.sites.map(([suffix, ...fields], i) => {
        const id = (p.id_prefix ?? "") + suffix;
        const name = typeof fields[0] === "number" ? null : fields.shift();
        const [kind, value, doi = 0, number] = fields;
        const [lon, lat] = g.coordinates[i];
        const interval = Array.isArray(value);
        return {eruption_slug: p.slug, site_id: id, lat, lon, thickness_cm: interval ? "" : value,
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
  const quote = value => '"' + String(value).replaceAll('"', '""') + '"';
  const csv = [columns.join(","), ...rows.map(row => columns.map(c => quote(row[c])).join(","))];
  if (link.href.startsWith("blob:")) URL.revokeObjectURL(link.href);
  link.href = URL.createObjectURL(new Blob([csv.join("\r\n") + "\r\n"], {type: "text/csv;charset=utf-8"}));
  link.download = filename;
}

function siteInfo(row) {
  const box = element("div", "");
  const value = {measurement: row.thickness_cm, lower_limit: "≥ " + row.thickness_cm,
    upper_limit: "≤ " + row.thickness_cm, interval: row.lower_cm + "–" + row.upper_cm};
  const reading = element("span", value[row.qualifier] + " cm · " + row.qualifier.replace("_", " "));
  reading.prepend(swatch(row.band.color), " ");
  box.append(element("b", row.site_name || row.site_id), document.createElement("br"), reading,
             document.createElement("br"), element("small", row.site_id + " · row " + row.source_row));
  if (row.source_doi) {
    const link = element("a", "Source DOI");
    link.href = "https://doi.org/" + row.source_doi;
    box.append(" · ", link);
  }
  return box;
}

function start(atlas, terrain) {
  const cases = decode(atlas);
  const all = [...cases.values()];
  const observations = all.flatMap(e => e.rows);
  byId("totals").textContent = all.length + " eruptions  ·  " + observations.length.toLocaleString() + " observations";
  download(byId("master"), atlas.columns, observations, "all-observations.csv");

  const map = L.map("map", {zoomControl: false, minZoom: 0, zoomSnap: 0.25, maxZoom: 18});
  // Static rasters are sampled in Leaflet's spherical Mercator projection.
  // Repeating the global sheet keeps background relief across the date line.
  const relief = L.layerGroup().addTo(map);
  const world = terrain.world[0];
  for (const offset of [-360, 0, 360]) {
    L.imageOverlay("terrain/world.webp", world.bounds.map(([y, x]) => [y, x + offset]),
      {pane: "tilePane", zIndex: 0}).addTo(map);
  }
  map.attributionControl.addAttribution('<a href="https://github.com/siyulai21/tephra-fallout-isopachs/blob/main/THIRD_PARTY_NOTICES.md">NOAA ETOPO · Copernicus DEM · GSHHG &amp; local coasts</a>');
  let terrainSlug;
  function setTerrain(slug) {
    if (slug === terrainSlug) return;
    terrainSlug = slug;
    relief.clearLayers();
    (terrain[slug] || []).forEach((layer, i) => {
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
  const selectedJoint = () => !!fieldKey;
  byId("phase-count").textContent = all.filter(e => e.joint).length;
  byId("only-joint").onchange = () => render();
  byId("single").onclick = () => go(active);
  byId("joint").onclick = () => { location.hash = active.slug + "/Joint"; };
  byId("field").onchange = () => { location.hash = active.slug + "/" + encodeURIComponent(byId("field").value); };
  byId("show-rows").onchange = () => render(true);
  const position = coords => latLng(coords, active ? active.vent[0] : coords[0]);
  const go = event => { location.hash = event.slug; };

  function vent(event) {
    const size = active ? 19 : 15;
    const icon = L.divIcon({html: '<span class="vent"></span>', iconSize: [size, size],
                            className: active ? "selected" : "eruption"});
    const marker = L.marker(position(event.vent), {icon, title: event.title,
                            zIndexOffset: 1000}).addTo(overlay);
    marker.bindTooltip(element("b", event.title));
    marker.on("click", () => {
      if (active) return marker.openTooltip();
      // Co-located vents and close neighbours must all remain selectable.
      const here = map.latLngToLayerPoint(marker.getLatLng());
      const nearby = all.filter(e => map.latLngToLayerPoint(position(e.vent)).distanceTo(here) < 16);
      if (nearby.length === 1) return go(event);
      const options = element("div", "");
      for (const other of nearby) {
        const button = element("button", other.title + " · " + other.age);
        button.onclick = () => go(other);
        options.append(button, document.createElement("br"));
      }
      map.openPopup(options, marker.getLatLng());
    });
  }

  function list() {
    const normalize = s => s.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase();
    const query = normalize(byId("filter").value.trim());
    const matches = all.filter(e => (!byId("only-joint").checked || e.joint) && normalize([e.title, e.slug, e.age, e.unit].join(" ")).includes(query));
    const result = byId("list");
    result.replaceChildren();
    for (const event of matches.sort((a, b) => a.title.localeCompare(b.title))) {
      const button = element("button", "", "row");
      const name = element("span", "");
      name.append(element("b", event.title), element("small", event.age + " · " + event.sites + " sites" + (event.joint ? "  ·  " + event.joint.packages + " packages" : "")));
      button.append(name, element("span", "→", "arrow"));
      button.onclick = () => go(event);
      result.append(button);
    }
    if (!matches.length) result.append(element("p", "No match. Try another name, unit or year."));
  }

  function displaySites() {
    if (byId("show-sites").checked) stations.addTo(map);
    else stations.remove();
  }

  function frame(name) {
    let coords = active.views[name];
    if (name === "sites") coords = [active.vent, ...selected.rows.map(r => [r.lon, r.lat])];
    if (name === "full" && selectedJoint() && selected.lines.length) {
      coords = [active.vent, ...selected.lines.flatMap(line => line.paths.flat())];
    }
    if (coords.length < 2) coords = active.views.proximal;
    map.fitBounds(coords.map(position), {padding: [22, 50], animate: false});
    frames.forEach(b => b.setAttribute("aria-pressed", b.dataset.frame === name));
  }
  for (const button of frames) button.onclick = () => frame(button.dataset.frame);
  map.on("dragstart zoomstart", () => frames.forEach(b => b.setAttribute("aria-pressed", false)));

  function showCase(phase, keep, changeRows) {
    byId("age").textContent = active.age;
    byId("name").textContent = active.title;
    const joint = selectedJoint();
    const key = fieldKey;
    const layer = joint && phase.layers[key];
    const raw = byId("show-rows").value === "all";
    selected = joint ? {...layer, rows: phaseRows(phase, key, raw)} : active;
    if (joint) {
      for (const row of selected.rows) {
        row.band = selected.observation_bands.find(b => b.upper_cm === null || row.thickness_cm < b.upper_cm);
      }
      byId("field").replaceChildren(...phase.keys.map(k => {
        const option = element("option", phaseLabel(k, phase));
        option.value = k;
        return option;
      }));
      byId("field").value = key;
    }
    byId("mode").hidden = !active.joint;
    byId("single").setAttribute("aria-pressed", !joint);
    byId("joint").setAttribute("aria-pressed", joint);
    byId("layer-choice").hidden = byId("evidence").hidden = !joint;
    byId("geology").hidden = joint;
    byId("map-label").hidden = false;
    const title = joint ? phaseLabel(key, phase) : "Single field";
    byId("map-label").textContent = title;
    byId("unit").textContent = joint ? "Joint SPS · " + title : active.unit;
    byId("caution").hidden = !active.provisional;
    byId("geology").open = true;
    byId("review").textContent = active.review;
    let warning = joint ? describePhase(phase, key, raw, active.joint.note) : active.caution;
    if (joint && layer.tail_km3 > layer.km3/2) warning += " Over half of this volume is extrapolated.";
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
    const km3 = joint ? layer.km3 : active.principal_volume_km3;
    const tail = joint ? layer.tail_km3 : active.tail_km3;
    const anchor = joint ? phase.components[key]?.anchor_cm : active.terminal_cm;
    const share = km3 ? tail / km3 : 0;
    byId("basis").textContent = joint && key === "Unassigned" ? "Inferred excess" :
      joint && (key === "Subtotal" || (key === "Joint" && !phase.components.Unassigned)) ?
        "Named subtotal" : "Bulk fallout";
    byId("volume").textContent = formatVolume(km3);
    byId("inside").parentElement.hidden = !km3;
    byId("inside").style.width = (100 * (1 - share)) + "%";
    const how = anchor ? "beyond " + Number(anchor.toPrecision(3)) + " cm" : "beyond component joins";
    byId("volume-note").textContent = km3
      ? "Segmented exponential · " + (100 * share).toFixed(1) + "% extrapolated " + how + "." +
        (joint ? "" : " Outer contours follow that curve in area and SPS in shape.")
      : "Too few supported contours for a volume estimate.";
    byId("joint-error").hidden = !joint;
    for (const id of ["scores", "scores-note", "gap"]) byId(id).hidden = joint;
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
    byId("packet").href = joint ? repo + "/blob/main/docs/methods/joint-sps.md" : home + "/results/" + active.model;
    byId("packet").textContent = joint ? "How the phases add" : "Steered Phase Shapes";
    byId("observations").href = home + "/observations";
    byId("reported").href = repo + "/blob/main/data/" + active.reported;
    const phases = byId("phases");
    phases.hidden = !active.phases_file;
    if (active.phases_file) phases.href = repo + "/blob/main/data/" + active.phases_file;
    else phases.removeAttribute("href");
    byId("download").textContent = joint ? "Download all phase readings · CSV ↓" : "Download sites · CSV ↓";
    if (joint) download(byId("download"), phase.columns, phase.records, active.slug + "-phase-evidence.csv");
    else download(byId("download"), atlas.columns, active.rows, active.slug + "-observations.csv");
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
    const unit = !joint ? " observations" : raw ? " reported readings" :
      key === "Unassigned" ? " complete sections" : " evidence records";
    byId("count").textContent = selected.rows.length.toLocaleString("en-US") + unit;
    const groups = new Map();
    for (const row of selected.rows) {
      const key = [row.lon, row.lat].join(",");
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(row);
    }
    for (const rows of groups.values()) {
      const site = rows[0];
      const sameBand = rows.every(row => row.band === site.band);
      const mixed = !sameBand || rows.some(row => row.qualifier !== site.qualifier);
      const glyph = element("span", mixed ? "✚" : symbols[site.qualifier]);
      if (joint && !raw && key === "Unassigned" && rows.some(row => !row.seed))
        glyph.classList.add("constraint");
      if (sameBand) glyph.style.color = site.band.color;
      const icon = L.divIcon({html: glyph, className: "station", iconSize: [16, 16]});
      const description = sameBand ? bandLabel(site.band) + " cm" : "multiple thickness bands";
      const marker = L.marker(position([site.lon, site.lat]), {
        icon, keyboard: false, title: site.site_id + " · " + description
      });
      marker.bindPopup(() => {
        const info = element("div", "");
        const shown = new Set();
        for (const row of rows) {
          if (joint && shown.has(row.site_id)) continue;
          info.append(joint ? logPopup(row) : siteInfo(row));
          shown.add(row.site_id);
        }
        return info;
      }).addTo(stations);
    }
    displaySites();
    vent(active);
    if (!keep) frame("full");
    if (!changeRows && !joint) byId("name").focus({preventScroll: true});
  }

  async function render(changeRows = false) {
    const request = ++edition;
    const [slug, encoded] = location.hash.slice(1).split("/");
    const next = cases.get(slug);
    let phase, key;
    const same = next && next === active;
    const keep = same && (changeRows || byId("keep-view").checked);
    const status = byId("status");
    status.hidden = true;
    if (next?.joint && encoded) {
      try {
        key = decodeURIComponent(encoded);
        if (!saved.has(slug)) {
          status.textContent = "Loading phase maps…";
          status.hidden = false;
          const response = await fetch("phases/" + slug + ".json?v=" + next.joint.digest, {cache: "no-cache"});
          if (!response.ok) throw Error("Missing phase layer");
          const raw = await response.arrayBuffer();
          if (crypto.subtle) {
            const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", raw));
            if (Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("") !== next.joint.digest)
              throw Error("Stale phase map");
          }
          saved.set(slug, preparePhases(JSON.parse(new TextDecoder().decode(raw)), next));
        }
        phase = saved.get(slug);
        if (!phase.keys.includes(key)) throw Error("Unknown phase");
      } catch (error) {
        if (request !== edition) return;
        // An old layer must never appear under a new phase or eruption.
        map.closePopup();
        overlay.clearLayers();
        stations.clearLayers();
        active = selected = fieldKey = undefined;
        setTerrain();
        byId("detail").hidden = byId("map-label").hidden = byId("scales").hidden = true;
        byId("overview").hidden = false;
        list();
        status.replaceChildren(element("span", "Could not load this phase. "));
        const back = element("a", "Open the single field");
        back.href = "#" + slug;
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
    active = next;
    fieldKey = key;
    map.closePopup();
    overlay.clearLayers();
    stations.clearLayers();
    setTerrain(active?.slug);
    byId("overview").hidden = !!active;
    byId("detail").hidden = byId("scales").hidden = !active;
    byId("map-label").hidden = true;
    document.title = active ? active.title + " · Tephra atlas" : "Tephra atlas · Fallout thickness and isopachs";
    if (active) return showCase(phase, keep, changeRows);
    map.fitBounds(all.map(e => position(e.vent)), {padding: [22, 30], animate: false});
    all.filter(e => !byId("only-joint").checked || e.joint).forEach(vent);
    list();
  }

  byId("show-sites").onchange = displaySites;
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

async function loadLayer(path) {
  const response = await fetch(path, {cache: "no-cache"});
  if (!response.ok) throw new Error("Catalogue request failed for " + path);
  return response.json();
}

Promise.all([loadLayer("catalogue.geojson"), loadLayer("isopachs.geojson"), loadLayer("terrain/index.json")])
  .then(([atlas, contours, terrain]) => start(joinLayers(atlas, contours), terrain))
  .catch(error => {
    byId("status").hidden = false;
    byId("status").textContent = "Could not load the atlas. Reload the page or use the catalogue and CSV links.";
    console.error(error);
  });
