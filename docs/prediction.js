"use strict";

// Projection on the WGS84 authalic sphere. The axis factors of ellipsoidal
// Lambert azimuthal equal-area cancel those of the native polar interpolator.
function polarLocation([lon0, lat0], lon, lat) {
  const rad = Math.PI / 180, e2 = 0.0066943799901413165, e = Math.sqrt(e2);
  const q = s => (1 - e2) * (s / (1 - e2 * s * s) + Math.atanh(e * s) / e);
  const beta = phi => Math.asin(q(Math.sin(phi * rad)) / q(1));
  const a = beta(lat0), b = beta(lat), d = (lon - lon0) * rad;
  const h = Math.sin((b - a) / 2)**2 + Math.cos(a) * Math.cos(b) * Math.sin(d / 2)**2;
  const angle = Math.atan2(Math.cos(b) * Math.sin(d),
    Math.cos(a) * Math.sin(b) - Math.sin(a) * Math.cos(b) * Math.cos(d));
  return [12742.014361836948 * Math.sqrt(Math.min(1, h)), (angle / (2 * Math.PI) + 1) % 1];
}

function unpackField({delta, extent, ranks}, height) {
  const width = delta.length / height;
  const z = new Float64Array(delta.length);
  for (let i = 0; i < z.length; i++) {
    z[i] = delta[i] + (i % width ? z[i - 1] : 0);
  }
  for (let i = width; i < z.length; i++) z[i] += z[i - width];
  for (let i = 1; i < ranks.length; i++) ranks[i] += ranks[i - 1];
  return {z, width, extent, ranks};
}

function fieldThickness(grid, name, model, radius, turn, ring) {
  const {radii, fields} = grid;
  if (!fields[name].z) fields[name] = unpackField(fields[name], radii.length);
  const {z, width, extent, ranks} = fields[name];
  const i = ring ?? Math.max(1, radii.findIndex(r => r >= Math.min(radius, radii.at(-1))));
  const j = Math.floor(turn * width);
  const mix = (a,b,f) => a + (b - a) * f;
  const row = k => mix(z[k * width + j], z[k * width + (j + 1) % width], turn * width - j);
  const native = mix(row(i - 1), row(i), (radius - radii[i-1]) / (radii[i] - radii[i-1])) / 2000;
  const drop = Math.log(model.anchor_cm) - native;
  if (drop <= 0) return Math.exp(native);

  // Interpolate area rank in native log thickness, then use the same
  // two-octave segments and sqrt(2) growth as terminal.segmented_drop.
  const end = ranks.length - 1, step = extent / end;
  const k = Math.max(0, Math.min(end - 1, Math.floor(end - Math.log1p(drop) / step)));
  const left = Math.expm1((end - k) * step), right = Math.expm1((end - k - 1) * step);
  const rank = mix(ranks[k], ranks[k + 1], Math.min(1, (left - drop) / (left - right)));
  let distance = (rank - ranks[end]) * model.rate / 10000;
  let thickness = model.anchor_cm;
  while (distance > Math.LN2 * 2) {
    distance = (distance - Math.LN2 * 2) / Math.SQRT2;
    thickness /= 4;
  }
  return thickness * Math.exp(-distance);
}

async function predictionGrid(event) {
  const raw = await loadLayer("fits/" + event.slug + ".bin", event.fits.prediction_digest, true);
  const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Response(stream).json();
}

// Integrate from thickest to thinnest over equal-area projection cells.
// For sums, combine thicknesses at each location before ranking the cells.
function enclosedVolume(grid, members, phase, meta) {
  const {fields, radii} = grid;
  const width = fields[members[0]].width || fields[members[0]].delta.length / radii.length;
  const values = new Float64Array(width * (radii.length - 1));
  const areas = [];
  for (let i = 1; i < radii.length; i++) {
    const radius = (radii[i] + radii[i-1]) / 2;
    areas.push(Math.PI * (radii[i] ** 2 - radii[i-1] ** 2) / width);
    for (const name of members) {
      const model = name === "Single" ? phase : phase.components[name];
      for (let j = 0; j < width; j++) {
        values[(i-1)*width+j] += fieldThickness(grid, name, model, radius, (j+.5)/width, i);
      }
    }
  }
  const order = Uint32Array.from(values.keys()).sort((a,b) => values[b] - values[a]);
  const area = new Float64Array(values.length + 1);
  const volume = new Float64Array(area.length);
  order.forEach((index, i) => {
    const a = areas[Math.floor(index / width)];
    area[i+1] = area[i] + a;
    volume[i+1] = volume[i] + a * values[index] * 1e-5;
  });
  function integrate(r) {
    const a = r*r;
    let lo = 0, hi = order.length;
    while (hi - lo > 1) {
      const mid = (lo+hi) >> 1;
      if (area[mid] <= a) lo = mid;
      else hi = mid;
    }
    return volume[lo] + (Math.min(a, area[hi]) - area[lo]) * values[order[lo]] * 1e-5;
  }
  if (!meta) return integrate;
  // Anchor midpoint quadrature to the published core. Outside, integrate
  // 2 r T(r) dr analytically across each factor-of-four thickness step.
  const core = meta.km3 - meta.tail_km3;
  const start = meta.outer_sqrt_area_km;
  const scale = core / integrate(start);
  return r => {
    if (r <= start) return integrate(r) * scale;
    let v = core, x = start, t = meta.anchor_cm, rate = meta.rate;
    while (x < r) {
      const end = Math.min(r, x + Math.log(4)/rate);
      const d = (end-x)*rate;
      v += 2e-5*t*((1+x*rate)*(-Math.expm1(-d)) - d*Math.exp(-d))/(rate*rate);
      x = end;
      t /= 4;
      rate /= Math.SQRT2;
    }
    return v;
  };
}
