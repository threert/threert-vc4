// The street's materials in Three.js TSL, compiled to QPU programs by
// `bun scenes/edinburgh/materials.ts`. All light is linear until `display`.
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { bundle, compileMaterial, type CompiledMaterial, type Material } from "../../compiler/src/material.ts";
import { show } from "../../compiler/src/isa.ts";
import { type Layout, material as compiled, type Nodes } from "../../compiler/src/tsl.ts";

// biome-ignore lint: TSL's own types reject swizzles of untyped attributes.
const { attribute, uniform, texture, varying, vec2, vec3, vec4, float, mix, dot, cross, normalize, select, abs, max, min, screenUV, screenCoordinate, smoothstep, pow, length, positionLocal } = TSL as any;
type N = any;
const material = (m: Nodes) => compiled({ perspective: true, ...m });

/** `convert` in cook.py. */
export const street: Layout = {
  words: 5,
  attributes: {
    position: { word: 0, format: "i16", size: 3 },
    oct: { word: 1, part: 2, format: "u8n", size: 2 },
    uv: { word: 2, format: "f16", size: 2 },
    tint: { word: 3, format: "u8n", size: 3 },
    lamp: { word: 3, part: 3, format: "u8n", size: 1 },
    flux: { word: 4, format: "u8n", size: 2 },
    side: { word: 4, part: 2, format: "u8n", size: 1 },
    glow: { word: 4, part: 3, format: "u8n", size: 1 },
  },
};
const LAMP = 16, GLOW = 8;
/** Normals come from a level coarser: two bytes a texel from SDRAM are what a
 *  pixel waits for most. */
const SOFT = Number(process.env.SOFT ?? 1);
const normals = (name: string, uv: any): any => { const t = texture(map(`${name}-n`, "linear"), uv); return SOFT ? t.bias(SOFT) : t; };

const map = (name: string, encoding = "sqrt"): N => {
  const t = new THREE.Texture();
  t.name = name;
  t.userData.encoding = encoding;
  return t;
};
const colour = (name: string) => uniform(new THREE.Vector3()).setName(name);
const number = (name: string) => uniform(0).setName(name);

/** Radiance arriving from the sky, the sun and the lamps, before albedo. */
const sky = colour("sky"), sun = colour("sun"), lampColour = colour("lampColour");
const haze = colour("haze");
const attr = (name: string) => attribute(name);

/** Position from the eye, in metres, along the scene's own axes. */
const fromEye: N = positionLocal.mul(number("unit")).add(colour("offset"));

/** Unit normal from its octahedral byte pair. */
function octahedral(): N {
  const e = attr("oct").mul(2).sub(1);
  const z = float(1).sub(abs(e.x)).sub(abs(e.y));
  const under = max(z.negate(), 0);
  const fold = (v: N) => v.add(select(v.lessThan(0), under, under.negate()));
  return normalize(vec3(fold(e.x), fold(e.y), z));
}
/** The surface's frame; the normal faces the eye. */
const N = octahedral();
const facing = select(dot(N, fromEye).greaterThan(0), -1, 1);
const wall = abs(N.z).lessThan(0.7);
const along = normalize(select(wall, vec3(N.y.negate(), N.x, 0), vec3(1, 0, 0)));
const T = along.mul(float(1).sub(attr("side").mul(2)));
const up = cross(N, along);
const inFrame = (v: N): N => vec3(dot(v, T), dot(v, up), dot(v, N).mul(facing));

/** Direction to the lamps near the batch, weighted by what each gives here. */
function toLamps(): N {
  let sum: N = vec3(0, 0, 0);
  for (const n of [0, 1, 2]) {
    const lamp = uniform(new THREE.Vector4()).setName(`lamp${n}`);
    const d = lamp.xyz.sub(fromEye);
    const inverse = dot(d, d).add(0.05).inverseSqrt();
    sum = sum.add(d.mul(inverse.mul(inverse).mul(inverse).mul(lamp.w)));
  }
  return normalize(sum.add(N.mul(facing).mul(0.0001)));
}
const L = inFrame(toLamps());
/** Baked lamp irradiance, the street's circuit above a half, the arcade's below. */
const signed = attr("lamp").mul(2).sub(1.00392);
const circuit = select(signed.lessThan(0), number("arcade"), number("lamps"));
const lampLight = signed.mul(signed).mul(LAMP).mul(circuit);
const flux = attr("flux").mul(attr("flux"));
const sunLight = dot(flux, uniform(new THREE.Vector2()).setName("sunMix"));
/** three's FogExp2: exp(-(density d)^2); `fog` is density^2 log2(e). */
const clear = dot(fromEye, fromEye).mul(number("fog").negate()).exp2();

// Light uniforms carry the exposure, and each vertex the share the haze leaves,
// so a pixel multiplies its maps by these and adds `fogged`.
const tint = attr("tint").mul(attr("tint")).mul(clear);
const daylight = tint.mul(sky.add(sun.mul(sunLight)));
const lampTint = tint.mul(lampColour);
const glow = tint.mul(attr("glow").mul(attr("glow")).mul(GLOW).mul(number("signs")));
const fogged = haze.mul(float(1).sub(clear));
// Divided by its own cosine, so a flat normal gives the baked value back.
const lampVector = L.mul(lampLight.div(max(L.z, 0.3)));
/** All light on a surface without a normal map. */
const flat = daylight.add(lampTint.mul(lampVector.z.max(0))).add(glow);
const fog = (c: N): N => c.add(varying(fogged, "fogged"));

/** A filmic curve and the display's square root, fitted together within 0.02:
 *  x / sqrt(x^2 + a x + b). `Options::exposure` in edinburgh.rs has its scale. */
export const display = (c: N): N => c.mul(c.mul(c.add(0.3178)).add(0.0217).inverseSqrt());
/** The mirror image's code: sqrt(x / (1 + x)). */
const encode = (c: N): N => c.mul(c.mul(c.add(1)).add(1e-6).inverseSqrt());

const masonry = (name: string): Material => {
  const uv = attr("uv");
  const albedo = texture(map(name), uv).rgb;
  const t = normals(name, uv);
  // The normal is (1.2 t - 0.6, near 1). Its product with the lamp vector, in t:
  const v = lampVector;
  const lamp = varying(vec3(v.x.mul(1.2), v.y.mul(1.2), v.z.sub(v.x.add(v.y).mul(0.6))), "lamp");
  const lit = max(lamp.x.mul(t.x).add(lamp.y.mul(t.w)).add(lamp.z), 0);
  // The sky lights upward tilts more than downward ones.
  const open = t.w.mul(0.42).add(0.79);
  return material({ name, layout: street, clipWords: 2, color: display(fog(albedo.mul(varying(daylight.mul(2), "daylight").mul(open).add(varying(lampTint.mul(2), "lampTint").mul(lit))))) });
};

/** Railings, doors, glass, lamps: one colour, no maps. */
const plain = (name: string, finish: (c: N) => N) => material({ name, layout: street, clipWords: 2, color: finish(varying(flat.add(fogged), "flat")) });
/** One map under vertex light: lit shop fronts and rooms, and everything in
 *  the mirror. */
const simple = (name: string, picture: string, scale: number, finish: (c: N) => N): Material =>
  material({ name, layout: street, clipWords: 2, color: finish(fog(texture(map(picture), attr("uv")).rgb.mul(varying(flat.mul(scale), "light")))) });

/** World directions across and up the picture, times how far a slope of the
 *  film moves the mirror image: `rippleX`, `rippleY`. */
const ripples = varying(vec4(...["rippleX", "rippleY"].flatMap((name) => { const v = colour(name); return [dot(v, T), dot(v, up)]; })), "ripples");
const eyeInFrame = varying(inFrame(normalize(fromEye.negate())), "eyeInFrame");
/** How much of the mirror image arrives: none from the sides of the slabs, and
 *  none on the bed below near slabs, which stand in its light. */
const standing = smoothstep(0.77, 0.965, abs(N.z)).mul(clear).mul(number("mirrorGain"));
/** The same stone without any water: what `ground` is while `wet` is zero. */
const dryGround = (name: string, albedo: N, grain: string, uv: N): Material => {
  const n = normals(grain, uv).xy;
  const v = lampVector;
  const lamp = varying(vec3(v.x.mul(1.1), v.y.mul(1.1), v.z.sub(v.x.add(v.y).mul(0.55))), "lamp");
  const lit = max(lamp.x.mul(n.x).add(lamp.y.mul(n.y)).add(lamp.z), 0);
  return material({ name, layout: street, clipWords: 2, color: display(fog(albedo.mul(varying(daylight.mul(2), "daylight").add(varying(lampTint.mul(2), "lampTint").mul(lit))))) });
};
interface Paving { name: string; colour?: N; grain: string; uv: N; far?: boolean }
/** Wet paving: the stone's own colour, darkened, under a film that mirrors the
 *  street. `mirror` holds the scene seen from below the pavement. */
const ground = ({ name, colour: albedo, grain: map1, uv, far }: Paving): Material => {
  const grain = normals(map1, uv);
  const n = grain.xy.mul(2).sub(1);
  const place = varying(positionLocal.xy.mul(number("unit")).add(uniform(new THREE.Vector2()).setName("basinOrigin")).mul(vec2(1 / 160, 1 / 104)), "place");
  // As walk/pavement.ts: standing water where the paving is low. `flood` holds
  // what depends on the wetness alone.
  const level = texture(map("basin", "linear"), place).x.add(n.x.mul(0.35)).saturate();
  const deep = level.mul(0.641).add(number("flood")).saturate();
  const wet = number("wet");
  const flood = albedo ? deep.mul(deep).mul(float(3).sub(deep.mul(2))).mul(wet) : float(1);
  const tilt = n.mul(flood.mul(-0.44).add(0.55));
  const v = varying(lampVector, "lampVector");
  const light = varying(daylight, "daylight").add(varying(lampTint, "lampTint").mul(max(dot(v.xy, tilt).add(v.z), 0)));
  const body = albedo ? albedo.mul(light).mul(flood.mul(-0.86).add(2)) : light.mul(0.5);
  // The mirror image, moved along the screen by the slope of the film.
  const edge = float(1).sub(eyeInFrame.z.add(dot(eyeInFrame.xy, tilt))).saturate();
  const image = texture(map("mirror", "linear"), screenUV.add(vec2(dot(ripples.xy, tilt), dot(ripples.zw, tilt)))).rgb;
  const seen = image.mul(image);
  const radiance = seen.div(vec3(1.004).sub(seen));
  const e2 = edge.mul(edge);
  const fresnel = e2.mul(e2).mul(edge).mul(0.95).add(0.035);
  const dry = grain.z.mul(-0.55).add(0.55);
  const gloss = mix(dry, 1, flood).mul(varying(far ? standing.mul(dot(fromEye, fromEye).mul(0.004).sub(0.4).saturate()) : standing, "standing")).mul(wet);
  return material({ name, layout: street, clipWords: 2, color: display(fog(body.add(radiance.mul(fresnel.mul(gloss))))) });
};
const metres = varying(positionLocal.xy.mul(number("unit")), "metres");
const paving = (name: string): Material => ground({ name, colour: texture(map(name), attr("uv")).rgb, grain: name, uv: attr("uv") });
/** Under the setts, and in place of them from about 15 m on. */
const bed = ground({ name: "bed", colour: texture(map("bed"), attr("uv")).rgb.mul(0.5), grain: "road", uv: metres.mul(0.696), far: true });
const picture = (name: string): N => texture(map(name), attr("uv")).rgb;
const dry = [...["road", "flags", "paving"].map((name) => dryGround(`${name}.dry`, picture(name), name, attr("uv"))), dryGround("bed.dry", picture("bed").mul(0.5), "road", metres.mul(0.696))];
const water = ground({ name: "water", grain: "road", uv: metres.mul(0.3) });

/** The dome. walk/daylight.ts: clouds times a gradient, and the sun's glare. */
const dome: Layout = { words: 5, attributes: { position: { word: 0, format: "f32", size: 3 }, uv: { word: 3, format: "f32", size: 2 } } };
const heavens = (name: string, finish: (c: N) => N): Material => {
  const mu = varying(dot(positionLocal, colour("sunDirection")), "mu");
  const horizon = varying(abs(positionLocal.z).mul(-6.6).exp(), "horizon");
  const gradient = mix(colour("zenith"), colour("horizonColour"), horizon).add(colour("forward").mul(pow(mu.max(0.001), 113)));
  const cloud = texture(map("clouds"), attribute("uv")).rgb.mul(4);
  return material({ name, layout: dome, clipWords: 3, perspective: false, color: finish(cloud.mul(gradient)) });
};

const stones = ["blocks", "roof", "rubble", "plaster", "stone", "kirk"];
export const materials: Material[] = [
  plain("plain", display), ...stones.map(masonry), simple("fronts", "fronts", 1, display), simple("fabric", "fabric", 1, display),
  paving("road"), paving("flags"), paving("paving"), bed, water, ...dry, heavens("sky", display),
  plain("plain.far", encode), ...stones.map((name) => simple(`${name}.far`, name, 2, encode)),
  simple("fronts.far", "fronts", 1, encode), simple("fabric.far", "fabric", 1, encode), heavens("sky.far", encode),
];

/** One process per material: `--json` answers with the compiled programs. */
async function compileApart(names: string[]): Promise<CompiledMaterial[]> {
  const waiting = names.map((name, n) => ({ name, n })), made: CompiledMaterial[] = [];
  const worker = async () => {
    for (let job = waiting.shift(); job; job = waiting.shift()) {
      const child = Bun.spawn([process.execPath, import.meta.path, job.name, "--json"], { stdout: "pipe", stderr: "inherit" });
      made[job.n] = JSON.parse(await new Response(child.stdout).text());
    }
  };
  await Promise.all(Array.from({ length: Math.max(2, navigator.hardwareConcurrency >> 1) }, worker));
  return made;
}

if (import.meta.main) {
  const trials = Number(process.env.TRIALS ?? 300);
  const only = process.argv.slice(2).filter((a) => !a.startsWith("--"));
  const chosen = materials.filter((m) => !only.length || only.includes(m.name));
  if (process.argv.includes("--json")) {
    process.stdout.write(JSON.stringify(compileMaterial(chosen[0]!, { trials })));
  } else {
    const made = await compileApart(chosen.map((m) => m.name));
    for (const c of made) {
      console.log(`${c.name.padEnd(12)} fs ${String(c.fs.length).padStart(3)} (${c.fs.estimate}) ${c.fs.threaded ? "2 threads" : "1 thread "} ${String(c.fs.varyings.length).padStart(2)} varyings  vs ${String(c.vs.length).padStart(3)}  cs ${c.cs.length}`);
      if (process.argv.includes("--show")) console.log(c.fs.code.map((i, n) => `  ${String(n).padStart(3)} ${show(i)}`).join("\n"));
    }
    await Bun.write(new URL("../../out/edinburgh/materials.qpu", import.meta.url).pathname, bundle(made));
  }
}
