"use strict";

// Retain the source identifier in labels and use it unchanged in links and exports.
const bedNames = {
  mazama: {BAB: "Basal ash bed", DAB: "Divider ash bed", LPU: "Lower pumice",
    UPU: "Upper pumice", ELPU: "Lower pumice, inferred eastern lobe", NLPU: "Lower pumice, inferred northern lobe"},
  "askja-1875": {IA: "Initial ash", B: "Subplinian fallout", C1: "Phreatoplinian fallout", C2ash: "Ash from later currents", D: "Plinian pumice"},
  "taupo-232": {Y1: "Initial ash", Y2: "Hatepe Plinian pumice", Y5base: "Basal Taupō ash", Y5main: "Main Taupō Plinian deposit"},
  "vesuvius-pollena-472": {"472_PRIM": "Primary fallout", "472_ASH": "Primary ash"},
  "pelee-p1": {BU1: "Basal phreatic ash", P1A: "Plinian pumice", P1C: "Plinian pumice"},
  "cape-tripiti": {CTP: "Cape Tripiti"},
  "kelud-2014": {TFa: "Lower fine layer K110", TFb: "Lower fine layer K111"},
  "soufriere-st-vincent-2021": {U4_7: "Units 4 to 7", Apr09_10_24h: "9–10 April, 24 hours"},
  "corbetti-wkyp": {WKYP: "Wendo Koshe Younger Pumice"},
  "raluan-scoria": {RS: "Raluan Scoria"},
  "salak-orange-tuff": {OT: "Orange Tuff"},
  "laacher-see": {ULST: "Upper Laacher See Tephra", LLST: "Lower Laacher See Tephra"},
  "makushin-driftwood": {PL: "Basal pumice", PM: "Main pumice", PU: "Upper mixed pumice and scoria", Mcap: "Dark glassy ash cap"},
  "spurr-1992": {Jun: "June", Aug: "August", Sep: "September"}
};

function bedLabel(name, slug) {
  if (slug === "shikotsu-1" && name === "Spfa1_package") return "Shikotsu 1 pumice fall (Spfa1)";
  if (name === "ALL") return "Whole sequence";
  if (name === "undifferentiated") return "Undifferentiated";
  if (name === "Unassigned") return "Unassigned ash";
  if (name === "Pooled known") return "Layers modelled together";
  const full = bedNames[slug]?.[name] ||
    (slug === "taupo-232" && name.startsWith("Ha") && "Hatepe ash " + name.slice(2)) ||
    (slug === "taupo-232" && name.startsWith("Rn") && "Rotongaio ash " + name.slice(2)) ||
    (name === "CIA" && "Co-ignimbrite ash") ||
    (slug === "laacher-see" && name.startsWith("MLST_") && "Middle Laacher See Tephra " + name.slice(5));
  if (full) return full + " (" + name + ")";
  if (/^coignimbrite$/i.test(name)) return "Co-ignimbrite ash";
  return name.replaceAll("_", " ").replace(/([a-z])([A-Z][a-z])/g, "$1 $2");
}

function dataLabel(name, slug) {
  return name.split("|").map(group => group.split("+").map(k => bedLabel(k.trim(), slug)).join(" + ")).join(" or ");
}

function phaseLabel(key, data) {
  const sparse = data.update.sparse;
  if (key === "Joint") return sparse.kind === "local_only" ? "Mapped phases only (incomplete)" :
    data.components.Unassigned ? "Total including unassigned ash" : "All mapped phases";
  if (key === "Subtotal") return "Mapped phases without unassigned ash";
  if (key === "Pooled known") return "Combined layers " + sparse.known.join(" + ");
  if (key === "Unassigned") return "Unassigned ash";
  const label = dataLabel(key, data.slug);
  const order = data.menu[key].match(/^\d+\. /)?.[0] || "";
  return label === key ? data.menu[key] : order + label;
}

// Follow the published menu order and count only the layers actually summed.
// An intermediate sum (e.g. Mazama lower pumice) must not be counted again.
function includedLayers(data, key) {
  const members = data.layers[key].members;
  return data.keys.filter(k => members.includes(k) && k !== key);
}

function mapSummary(key, data) {
  if (key === "Single") return "The model combines the recorded layers at each site and fits a single tephra thickness field to the site totals, without distinguishing eruption phases. Incomplete sections give minimum thicknesses.";
  if (data.slug === "mazama" && key === "LPU")
    return "The lower pumice map combines two inferred lobes. Their volumes are already included here and in the eruption total.";
  if (data.slug === "mazama" && ["ELPU", "NLPU"].includes(key))
    return "The model divides the lower pumice deposit into two lobes. The measurements are for the combined deposit. This lobe’s thickness is inferred.";
  const sparse = data.update.sparse;
  const names = sparse.known.map(name => key === "Joint" ? name : dataLabel(name, data.slug)).join(", ");
  if (key === "Subtotal") return "This subtotal sums the separately fitted phase thicknesses at each location. It excludes the unassigned ash estimate.";
  if (key === "Pooled known") return "Too few sites record " + names + " to map them separately. This map estimates their combined thickness. How far they spread depends on the assumed dispersal pattern.";
  if (key === "Unassigned" || (key === "Joint" && data.components.Unassigned)) {
    const intro = key === "Joint" ? "The model fits a separate thickness field for each mappable phase and for unassigned ash, then sums them at each location. " : "";
    return intro + "Unassigned ash accounts for excess thickness in complete sections that the mapped phases cannot explain. " +
      (names ? "It may include " + names + " and other fallout. Their separate volumes are unknown." : "It may come from several phases.");
  }
  if (key === "Joint") {
    const combined = "The model fits a separate thickness field for each mappable phase and sums the fields at each location. ";
    if (sparse.kind === "local_only") return combined + "Too few sites record " + names + " to estimate how far the material spread. Its volume is missing from this total.";
    if (sparse.kind === "conditional_pool") return combined + "Layers " + names + " share one map because too few sites record them separately.";
    return combined + "There is no separate estimate for unassigned ash.";
  }
  return "Estimated fallout thickness for " + phaseLabel(key, data).replace(/^\d+\. /, "") + ". Select a site to see which layers were measured there.";
}

function preparePhases(data, event) {
  if (data.slug !== event.slug || data.sha256 !== event.joint.sha256 ||
      data.method !== "anchored segmented exponential") throw Error("Different phase edition");
  const records = data.readings.map(row => Object.fromEntries(data.columns.map((col, i) => [col, row[i]])));
  const sparse = data.update.sparse;
  if (!sparse || sparse.kind !== event.joint.scope ||
      (data.components.Unassigned && data.components["Pooled known"]))
    throw Error("Inconsistent sparse phase accounting");
  const budget = new Map(sparse.local_budgets.map(row => [row.section, row]));
  const known = new Set(sparse.known);
  const mixed = new Set(sparse.mixed_evidence);
  const logs = new Map();
  for (const row of records) {
    const key = row.SectionID.trim();
    const direct = row.PhaseAttribution === "certain" &&
      ["single_phase", "phase_subset"].includes(row.SequenceScope) &&
      row.Phases.trim().split("+").every(name => known.has(name));
    row.sparse_use = mixed.has(row.EvidenceID.trim())
      ? (data.components.Unassigned ? "Combined lower bound on mapped phases plus excess" : "Mixed package")
      : direct && budget.has(key) ? ({
        conditional_pool: "Conditional pool of sparse phases",
        shared_excess: "Sparse bed within unassigned excess",
        local_only: "Local constraint only, no mapped contribution"
      })[sparse.kind] : "";
    if (!logs.has(key)) logs.set(key, []);
    logs.get(key).push(row);
  }
  if (data.components.Unassigned) {
    const complete = [...logs].filter(([, rows]) => rows[0].SectionCompleteness === "complete");
    if (data.reach?.sections !== complete.length ||
        complete.some(([id]) => !Object.hasOwn(data.section_fit || {}, id))) {
      throw Error("Missing complete-section fits");
    }
  }
  const keys = Object.keys(event.menu);
  if (keys.length !== Object.keys(data.layers).length || keys.some(k => !Object.hasOwn(data.layers, k)))
    throw Error("Different phase menu edition");
  return {...data, records, logs, keys, budget, menu: event.menu,
          columns: [...data.columns, "sparse_use"]};
}

function sourceValue(r) {
  if (r.Kind === "interval") return r.Lower_cm + "–" + r.Upper_cm;
  if (r.Kind === "measurement") return r.Thickness;
  return (r.Kind === "upper_limit" ? "≤ " : "≥ ") + r.Limit_cm;
}

function readingRole(role) {
  return ({
    "Conditional pool of sparse phases": "Used to estimate several layers together",
    "Sparse bed within unassigned excess": "May contribute to unassigned ash",
    "Local constraint only, no mapped contribution": "Used at this site only",
    "Combined lower bound on mapped phases plus excess": "Minimum for mapped phases and unassigned ash together",
    "Mixed package": "Several layers measured together",
    "subtotal ceiling": "Upper limit for mapped layers",
    "total floor": "Minimum total thickness",
    "named sum and overall ceiling": "Mapped layers and an upper limit on total thickness",
    "unbounded partial section": "Incomplete section with no limit on total thickness",
    "covered by package": "Already counted with the layer group"
  })[role] || role;
}

function observedReadings(records, slug) {
  return records.map(r => dataLabel(r.Phases, slug) + " · " + sourceValue(r) + " cm").join(" / ");
}

function constraintText(row, key, slug) {
  if (row.qualifier === "packages") return "Individual layers constrain the fit separately. No total was used.";
  if (row.qualifier === "bed_only") return "Upper limits on individual layers only. The total is unknown.";
  const value = thickness(row) + " cm";
  if (row.inferred) return "Initial estimate of unassigned ash · " + value +
    " from the section thickness minus the initial phase estimates.";
  const route = row.log?.[0].section_use;
  if (row.origin === "Section ceiling") {
    const target = route === "subtotal ceiling" ? "the sum of mapped layers" : "the whole section";
    return "Upper bound on " + target + " · " + value;
  }
  const kind = {measurement: "Measurement", lower_limit: "Lower bound",
    upper_limit: "Upper bound", interval: "Range"}[row.qualifier];
  if (key === "Single") return kind + " for the whole deposit · " + value;
  if (route === "named sum and overall ceiling" && (key === "Joint" || key === "Subtotal"))
    return kind + " for the mapped phases · " + value +
      (key === "Joint" ? ". Including unassigned ash, the total is bounded above by " +
        cleanCm(row.upper_cm) + " cm." : "");
  if (row.shared || (key === "Subtotal" && row.fit))
    return kind + " for the whole section · " + value + ". The layers are constrained together.";
  if (row.origin === "Sparse bed constraint") return kind + " for the grouped layers · " + value;
  if (row.origin?.startsWith("Pooled ")) return kind + " for " + dataLabel(row.origin.slice(7), slug) +
    " together · " + value;
  if (row.origin?.startsWith("Reported ") && row.origin !== "Reported section")
    return kind + " for " + dataLabel(row.origin.slice(9), slug) + " · " + value;
  return kind + " · " + value;
}

function logPopup(site, slug) {
  const box = element("div", "");
  box.append(element("b", site.site_name + " · " + site.site_id));
  const fmt = v => Number(v).toLocaleString(undefined, {maximumSignificantDigits: 5});
  box.append(coordinates(site.lat, site.lon));
  const role = modelRole();
  if (site.fit) {
    const [named, excess] = site.fit;
    role.append(element("div", "Predicted thickness • " + fmt(named) + " in mapped phases + " + fmt(excess) +
      " unassigned = " + fmt(named + excess) + " cm"));
    const initial = site.seed ? "Initially unexplained thickness • " +
      site.seed.map(fmt).filter((v, i, a) => !i || v !== a[0]).join("–") + " cm"
      : "The initial phase estimates already accounted for the measured thickness here.";
    role.append(element("small", initial));
  }
  if (site.budget) {
    const b = site.budget;
    if (b.carrier) role.append(element("div", bedLabel(b.carrier, slug) + " at this location · " + fmt(b.carrier_cm) + " cm"));
    if (b.deficit_cm > 1e-8) role.append(element("small", "The estimate falls below the minimum for these layers by " +
      fmt(b.deficit_cm) + " cm. This local difference adds no separate volume."));
  }
  if (site.components) {
    role.append(element("div", "Modelled at this section (cm)"));
    for (const [name, value] of site.components)
      role.append(element("small", dataLabel(name, slug) + " " + fmt(value) + " cm"), document.createElement("br"));
  }
  for (const r of site.log) {
    const part = element("article", "");
    const lit = site.selected.includes(r);
    const phase = dataLabel(r.Phases, slug);
    part.append(element(lit ? "strong" : "b", phase + " · " + sourceValue(r) + " cm"));
    part.append(element("div", "Phase identification " + r.PhaseAttribution + " · " + r.SectionCompleteness + " section"));
    const op = {package: "Measured layer or group", mixture: "Alternatives", floor: "Minimum for",
                cap: "Upper limit for", section: "Section total only"}[r.operator];
    const mapped = r.sparse_use && op === "Section total only" ? "" : op;
    const target = r.mapped && r.mapped !== r.Phases && dataLabel(r.mapped, slug);
    role.append(element("div", [phase, mapped, target, readingRole(r.sparse_use),
      readingRole(r.section_use)].filter(Boolean).join(" · ")));
    const link = element("a", r.EvidenceID + " · row " + r.source_row);
    link.href = byId("phases").href + "#L" + r.source_row;
    link.target = "_blank";
    link.rel = "noopener";
    const source = element("small", "");
    const doi = r.Reference.match(/10\.\d{4,9}\/[^\s,;]+/i)?.[0].replace(/\.$/, "");
    source.append(link, " · ", doiLink(doi), document.createElement("br"), r.Reference);
    part.append(source);
    box.append(part);
  }
  box.append(role);
  return box;
}

function phaseRows(data, key, all, constraints = false) {
  const comp = data.components[key];
  const owner = comp ? comp.owner : key;
  const sum = key === "Subtotal" || key === "Joint";
  const rows = [];
  function ends(r) {
    if (r.Kind === "interval") return [+r.Lower_cm, +r.Upper_cm];
    if (r.Kind === "lower_limit") return [+r.Limit_cm, Infinity];
    if (r.Kind === "upper_limit") return [0, +r.Limit_cm];
    return [+r.Thickness, +r.Thickness];
  }
  const parts = label => label.split("+").sort().join("+");
  for (const [id, log] of data.logs) {
    const first = log[0];
    const add = (lo, hi, origin, selected) => {
      if (lo === 0 && !Number.isFinite(hi)) {
        // Partial, upper-only beds still have locations and phase evidence.
        rows.push({lon: +first.Lon, lat: +first.Lat, site_name: first.Site, site_id: id,
          log, selected, budget: data.budget.get(id), qualifier: "bed_only"});
        return;
      }
      const kind = lo === hi ? "measurement" : lo === 0 ? "upper_limit"
        : Number.isFinite(hi) ? "interval" : "lower_limit";
      rows.push({lon: +first.Lon, lat: +first.Lat, site_name: first.Site, site_id: id,
        log, origin, selected, budget: data.budget.get(id),
        components: data.fitted[id] && data.component_order.map((name, i) => [name, data.fitted[id][i]]),
        fit: data.section_fit?.[id], seed: data.residual[id], qualifier: kind, thickness_cm: lo || hi, lower_cm: lo, upper_cm: hi});
    };
    if (all) {
      for (const r of log) add(...ends(r), r.Phases, [r]);
    } else if (key === "Pooled known" && !constraints) {
      const b = data.budget.get(id);
      if (!b) continue;
      add(b.lower_cm, b.upper_cm ?? Infinity, "Sparse bed constraint",
          log.filter(r => r.sparse_use === "Conditional pool of sparse phases"));
    } else if (key === "Unassigned" && !constraints) {
      // Positive differences identify the seed sites. Shape sharing also uses bounded sections with no excess.
      // The complete-section fit and CSV also include zero-difference sites.
      if (!data.residual[id]) continue;
      add(...data.residual[id], "Inferred initial excess", []);
      const row = rows.at(-1);
      row.inferred = true;
      const totals = log.map(ends);
      const lower = cleanCm(totals.reduce((sum, pair) => sum + pair[0], 0));
      const upper = cleanCm(totals.reduce((sum, pair) => sum + pair[1], 0));
      row.observed = lower === upper ? lower : !lower ? "≤" + upper :
        Number.isFinite(upper) ? lower + "–" + upper : "≥" + lower;
    } else if (sum || key === "Unassigned") {
      if (key === "Unassigned" && first.SectionCompleteness !== "complete") continue;
      const totals = log.map(ends);
      const lo = totals.reduce((v, r) => v + r[0], 0);
      const hi = first.SectionCompleteness === "partial" ? Infinity : totals.reduce((v, r) => v + r[1], 0);
      add(lo, hi, "Reported section", log);
    } else {
      for (const r of log) {
        if (r.operator === "package" && parts(r.Phases) === parts(owner)) {
          add(...ends(r), owner === key ? "Reported " + owner : "Pooled " + owner, [r]);
        }
      }
    }
  }
  return rows;
}

// The publication records which package operators and reduced section
// constraints entered the joint objective. A shared constraint is not a
// measurement of an individual component.
function constraintRows(data, key) {
  const members = data.layers[key].members;
  const pool = members.includes("Pooled known");
  const excess = members.includes("Unassigned");
  const sum = key === "Joint" || key === "Subtotal";
  const direct = new Map(phaseRows(data, key, false).map(row => [row.site_id, row]));
  const result = [];
  for (const section of phaseRows(data, "Joint", false)) {
    const {site_id: id, log, budget} = section;
    const route = log[0].section_use;
    const ceiling = route === "subtotal ceiling" || route === "named sum and overall ceiling";
    const total = route.startsWith("total ") || ceiling;
    // The conditional pool is appended after the named fit. Only finite
    // section ceilings and its own sparse constraints steer this field.
    const shared = key === "Pooled known"
      ? log[0].SectionCompleteness === "complete" && !log.some(r => r.Kind === "lower_limit")
      : total || (excess && !!data.section_fit?.[id]);
    const relevant = log.filter(r => {
      const mapped = r.mapped.split("|").some(group =>
        members.some(name => ("+" + group + "+").includes("+" + name + "+")));
      if (mapped) return true;
      if (pool && r.sparse_use === "Conditional pool of sparse phases") return true;
      if (excess && r.sparse_use === "Sparse bed within unassigned excess" &&
          budget.lower_cm > 0 && r.Kind !== "upper_limit") return true;
      if (r.sparse_use === "Combined lower bound on mapped phases plus excess" &&
          (excess || members.some(name => data.components[name].owner.split("+")
            .some(atom => r.Phases.split("+").includes(atom))))) return true;
      return shared && !(route === "total floor" && r.Kind === "upper_limit");
    });
    if (!relevant.length) continue;
    const own = direct.get(id);
    const row = !sum && own ? own : section;
    row.log = relevant;
    row.selected = row.selected.filter(r => relevant.includes(r));
    if (!own || sum) {
      // Never label a set of package limits as a bound on an entire stack.
      if (!shared && row.qualifier !== "bed_only") {
        row.qualifier = "packages";
        row.origin = "Individual bed constraints";
      } else if (shared && (route === "subtotal ceiling" || key === "Pooled known" ||
                 (key === "Unassigned" && route === "named sum and overall ceiling"))) {
        row.qualifier = "upper_limit";
        row.thickness_cm = row.upper_cm;
        row.origin = "Section ceiling";
      }
      row.shared = !sum || !shared;
    }
    result.push(row);
  }
  return result;
}

function describePhase(data, key) {
  const field = data.layers[key];
  const c = data.components[key];
  const sum = ["Joint", "Subtotal"].includes(key);
  let info;
  const sparse = data.update.sparse;
  const pool = key === "Pooled known";
  if (pool) {
    info = "The model gives these layers one shared area. We cannot estimate their separate volumes.";
  } else if (key === "Joint" && sparse.kind === "conditional_pool") {
    info = "The model adds the grouped layers to the other phases at each location.";
  } else if (key === "Joint" && sparse.kind === "local_only") {
    info = "The mapped phases form a subtotal. The omitted beds still constrain local thickness.";
  } else if (sum) {
    info = key === "Joint" && data.components.Unassigned
      ? "The model adds the mapped phases and unassigned ash at each location."
      : "This sum covers only the mapped phases. Other fallout may be missing.";
  } else if (key === "Unassigned") {
    const outcome = {
      updated: "Complete sections adjusted the initial reach.",
      stationary: "The starting shape needed no adjustment.",
      retained: "Changing the footprint did not improve the fit.",
      "lost anchor": "Changing the footprint removed a contour supported by observations."
    }[data.reach.status];
    info = "The fit used " + data.reach.sections + " complete sections. " +
      Object.keys(data.residual).length + " supplied positive differences. " + outcome;
    const weight = data.update.shape_sharing?.applied;
    if (Number.isFinite(weight)) {
      info += " The whole-deposit model contributed " + (100 * weight).toFixed(1) +
        "% of the starting shape in log thickness. This weight describes geometry only.";
    }
  } else if ((c && c.owner !== key) || field.members.length > 1) {
    info = "Markers show the combined bed thickness. Individual contributions are inferred.";
  } else {
    info = "Measurements of this layer and total thickness at each site help estimate how thick the layer is and how far it spread.";
  }
  byId("row-note").textContent = sum
    ? "Select a site to see which measurements and thickness limits informed this estimate."
    : "A grey ring means the value applies to several layers together or to the entire section.";
  const warnings = [];
  const total = data.layers.Joint.km3;
  if (field.members.includes("Pooled known"))
    warnings.push("Few measurements show where the grouped layers thin out. Their estimated extent and volume depend on how the model assumes they spread.");
  if (field.members.some(k => data.components[k].screen === "one-sided scenario"))
    warnings.push("For one or more layers, few measurements show where the deposit thins out. Volume depends on how much material is missing and how quickly the layer thins.");
  if (c && c.screen === "model-slope") warnings.push("Only one interval between contours supports the outer estimate.");
  if (field.members.some(k => data.components[k].screen === "model-slope") && !c)
    warnings.push("For at least one phase, only one interval between contours supports the outer estimate.");
  if (field.members.some(k => data.components[k].screen === "extended-perimeter"))
    warnings.push("Some outer contours rely on limited station coverage.");
  if (data.reference_km3) {
    const x = data.reference_km3, factor = data.prior_factor;
    const source = data.reference_source === "catalogue" ? "published whole-deposit estimate" : "whole-deposit estimate from the layer records";
    info += " The expected range for the sum is " + Number((x/factor).toPrecision(4)) + "–" +
      Number((x*factor).toPrecision(4)) + " km³ (" + source + " · " + Number(x.toPrecision(4)) + " km³).";
    if (total > factor*x || total < x/factor)
      warnings.push("The combined volume falls outside the expected range. Check extrapolation.");
  } else {
    warnings.push("There is no whole-deposit estimate to check the combined volume against.");
  }
  const action = {geometry: "adjusted phase reach and amounts", amount: "adjusted amounts only",
                  retained: "kept the original maps"}[data.update.status] || "kept the original maps";
  byId("phase-info").textContent = info + " Fitting the phases together " + action + ".";
  if (field.enclosed < .95 * field.stations) warnings.push("The 0.5 cm contour falls short of the 95% target. It encloses " +
    field.enclosed + " of " + field.stations + (key === "Unassigned" ? " initial positive records." : " supporting records."));
  if (!field.lines.length) warnings.push("No supported contour at the display levels.");
  const errors = data.scores.filter(r => r.scope === "section" && r.kind === "measured");
  const messages = ["The first error is for the combined phases and the second for the whole-deposit model. Both use the same test sites. Individual phases have no independent test."];
  for (const d of ["block", "distal"]) {
    const s = errors.find(r => r.design === d);
    const label = d === "block" ? "Spatial blocks" : "Outer quarter";
    messages.push(label + (s?.available ? " · " + s.joint.toFixed(3) + " vs " + s.survey.toFixed(3) +
      " mean absolute log error (" + s.available + "/" + s.eligible + " scored)." : " · No matched measured sections."));
  }
  byId("joint-error").textContent = messages.join(" ");
  return warnings.join(" ");
}

function sectionPopup(row, beds, slug) {
  const box = element("article", "");
  box.append(element("b", row.site_id + " · " + row.site_name));
  box.append(element("div", row.completeness + " section"), coordinates(row.lat, row.lon));
  const evidence = row.evidence.split(" | ");
  for (const [i, n] of row.source_rows.split(" | ").entries()) {
    const id = evidence[i];
    const [phase, citation] = beds[Number(n) - 2];
    box.append(element("div", dataLabel(phase, slug)));
    const link = element("a", "Source · " + id + " · row " + n);
    link.href = byId("phases").href + "#L" + n;
    link.target = "_blank";
    link.rel = "noopener";
    const doi = citation.match(/10\.\d{4,9}\/[^\s,;]+/i)?.[0].replace(/\.$/, "");
    box.append(link, " · ", doiLink(doi), document.createElement("br"), element("small", citation));
  }
  return box;
}

function describeSingle(data) {
  const minima = data.rows.filter(r => r.qualifier === "lower_limit").length;
  const kind = ["measured", "range", "minimum", "upper"].find(k => data.scores.some(s => s.kind === k && s.available)) || "measured";
  const labels = {minimum: "minima", measured: "measurements", range: "intervals", upper: "upper limits"};
  const score = ["Whole deposit · held-out " + labels[kind]];
  for (const design of ["block", "distal"]) {
    const row = data.scores.find(s => s.design === design && s.kind === kind);
    score.push((design === "block" ? "Spatial blocks" : "Outer quarter") + (row?.available
      ? " · " + row.single.toFixed(3) + " mean absolute log error (" + row.available + "/" + row.eligible + ")."
      : " · No matched predictions."));
  }
  byId("joint-error").textContent = score.join(" ");
  byId("single-info").textContent = "The model adds the measured layers at each site. Incomplete sections give minimum thicknesses. " +
    minima + " of " + data.rows.length + " sites provide only a minimum thickness." +
    (data.unbounded.length ? " " + data.unbounded.length + " sections have no usable bound." : "");
  const warnings = [];
  if (data.screen === "one-sided scenario") warnings.push("Too few sites show where the deposit thins out. The model determines where extrapolation begins.");
  if (minima === data.rows.length) warnings.push("Only lower limits are available. The volume depends on assumptions about missing thickness.");
  else if (minima && data.rows.filter(r => ["measurement", "interval"].includes(r.qualifier)).length < 8)
    warnings.push("Few sections constrain both ends of the thickness range. Recovery assumptions can strongly affect volume.");
  if (!data.lines.length) warnings.push("No supported contour at the display levels.");
  if (data.enclosed < .95 * data.stations) warnings.push("The 0.5 cm contour falls short of the 95% target. It encloses " +
    data.enclosed + " of " + data.stations + " section constraints.");
  if (data.screen === "extended-perimeter") warnings.push("Few sites support the outer contours.");
  return warnings.join(" ");
}

function reviewText(note, slug) {
  return note.replace(/\b(CIA|ULST|WKYP|PL|PM|PU|Mcap|RS|OT)\b/g, name => bedLabel(name, slug))
    .replaceAll("single-field", "whole-deposit").replaceAll("single field", "whole-deposit model")
    .replaceAll("joint sum", "combined phase estimate").replaceAll("joint volume", "combined volume")
    .replaceAll("joint estimate", "combined estimate").replaceAll("joint contour", "combined contour")
    .replaceAll("unassigned excess", "unassigned ash").replaceAll("joint residual", "unassigned ash estimate")
    .replaceAll("pooled reconstruction", "estimate for the grouped layers")
    .replaceAll("positive differences", "measurements above the initial prediction")
    .replaceAll("positive locations", "sites with unexplained thickness")
    .replaceAll("as one package", "as one layer group")
    .replaceAll("mappable package", "layer group we can map")
    .replaceAll("joint map", "combined phase map")
    .replaceAll("Joint block refits", "Tests that withheld groups of nearby sites")
    .replaceAll("directional prior", "assumed direction of spread")
    .replaceAll("A prior centred on zero drift", "Assuming no preferred drift")
    .replaceAll("pool volume", "volume of the grouped layers");
}
