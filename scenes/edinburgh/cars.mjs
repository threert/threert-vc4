// The surface of both Model Y as EdinburghRT's Vita cook gathers it, and other
// levels of what reflects most and least: out/edinburgh/cars.raw for
// cars.py.
//   node scenes/edinburgh/cars.mjs <EdinburghRT checkout>
import { writeFileSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(process.argv[2]);
// It lets three's loaders read files.
await import(`${root}/vita/cook/survey.mjs`);
const { loadCars } = await import(`${root}/walk/vehicle.ts`);
const { gather, visible } = await import(`${root}/vita/cook/car.mjs`);
const { MeshoptSimplifier } = await import(`${root}/node_modules/three/examples/jsm/libs/meshopt_simplifier.module.js`);
await MeshoptSimplifier.ready;

/** Triangles of a car's levels in place of the Vita cook's, and metres of
 *  error that a normal off by one counts as. The paint shows the street pixel by
 *  pixel here, and had 1600, 500 and 150: its panels shrank away from each other
 *  and showed the black behind them. The black trim had 3100, 1500 and 800. */
const LEVELS = { paint: [[3300, 1900, 900], 0.1], trim: [[2300, 1300, 600], 0.04] };
function reduced(mesh, index, count, w) {
  const n = mesh.points.length / 3, looks = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    looks.set(mesh.normals.subarray(3 * i, 3 * i + 3), 4 * i);
    looks[4 * i + 3] = mesh.shade[i];
  }
  return MeshoptSimplifier.simplifyWithAttributes(index, mesh.points, 3, looks, 4, [w, w, w, w * 0.7], null, count * 3, 0.1, ["ErrorAbsolute", "Permissive", "Prune"])[0];
}

const parts = [], bytes = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
for (const car of await loadCars()) {
  const list = gather(car.root), seen = visible(list);
  const faces = {};
  list.forEach((mesh, k) => { if (!mesh.hub) faces[mesh.name] = (faces[mesh.name] ?? 0) + seen[k].length / 3; });
  list.forEach((mesh, k) => {
    // Wheels and the driver behind glass stay as they are.
    if (mesh.hub || mesh.driver) return;
    const name = Buffer.alloc(16);
    name.write(mesh.name);
    const [counts, weight] = LEVELS[mesh.name] ?? [[0, 0, 0]];
    const levels = counts.map((n) => n ? reduced(mesh, seen[k], Math.round(n * seen[k].length / 3 / faces[mesh.name]), weight) : new Uint32Array());
    parts.push(name, bytes(new Uint32Array([mesh.points.length / 3, seen[k].length / 3, ...levels.map((l) => l.length / 3)])), bytes(mesh.points), bytes(mesh.normals), bytes(mesh.shade), bytes(seen[k]), ...levels.map(bytes));
  });
  parts.push(Buffer.alloc(36));
}
writeFileSync("out/edinburgh/cars.raw", Buffer.concat(parts));
