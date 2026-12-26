// The street's materials in Three.js TSL, compiled to QPU programs by
// `bun scenes/edinburgh/materials.ts`. All light is linear until `display`.
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { bundle, compileMaterial, type CompiledMaterial, type Material } from "../../compiler/src/material.ts";
import { show } from "../../compiler/src/isa.ts";
import { type Layout, material as compiled, type Nodes } from "../../compiler/src/tsl.ts";
import { models } from "./models.ts";

// biome-ignore lint: TSL's own types reject swizzles of untyped attributes.
const { attribute, uniform, texture, varying, vec2, vec3, vec4, float, mix, dot, cross, normalize, select, abs, max, min, screenUV, screenCoordinate, smoothstep, pow, length, positionLocal } = TSL as any;
type N = any;
const material = (m: Nodes) => compiled({ perspective: true, ...m });

/** `convert` in cook.py. `slant` and `rise` are the direction to the lamps in
 *  the texture's frame, over its own cosine; `extra` is an emission on plain
 *  surfaces and the share of mirror image on the ground. */
export const street: Layout = {
  words: 5,
  attributes: {
    position: { word: 0, format: "i16", size: 3 },
    slant: { word: 1, part: 2, format: "u8n", size: 2 },
    uv: { word: 2, format: "f16", size: 2 },
    tint: { word: 3, format: "u8n", size: 3 },
    lamp: { word: 3, part: 3, format: "u8n", size: 1 },
    flux: { word: 4, format: "u8n", size: 2 },
    rise: { word: 4, part: 2, format: "u8n", size: 1 },
    extra: { word: 4, part: 3, format: "u8n", size: 1 },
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
const glow = tint.mul(attr("extra").mul(attr("extra")).mul(GLOW).mul(number("signs")));
const hazed = float(1).sub(clear);
const slant = attr("slant").mul(6.8).sub(3.4), rise = attr("rise");
/** All light on a plain surface, and on a stone without its normal map. */
const flat = daylight.add(lampTint.mul(lampLight)).add(glow);
const flatStone = daylight.add(lampTint.mul(lampLight.mul(rise)));
const fog = (c: N): N => c.add(haze.mul(varying(hazed, "hazed")));

/** A filmic curve and the display's square root, fitted together within 0.02:
 *  x / sqrt(x^2 + a x + b). `Options::exposure` in edinburgh.rs has its scale. */
export const display = (c: N): N => c.mul(c.mul(c.add(0.3178)).add(0.0217).inverseSqrt());
/** The mirror image's code: the root of light up to `BRIGHT`. */
const BRIGHT = 5;
const encode = (c: N): N => c.mul(c.mul(BRIGHT).add(1e-6).inverseSqrt());

/** What moves near the eye, on the light map of effects.rs: x is the shade under
 *  it, y the light of the cars. Its materials are named `.near`. */
const near = varying(fromEye.xy.mul(number("mapScale")).add(uniform(new THREE.Vector2()).setName("mapCentre")), "near");
const moving = (): N => texture(map("moving", "linear"), near);
const beams = colour("beamLight");
const passing = (light: N, share: number, day: boolean): N => {
  const fx = moving(), left = light.mul(float(1).sub(fx.x));
  return day ? left : left.add(beams.mul(fx.y.mul(share)));
};

/** With t from 0 to 1 for a slope of -reach / 2 to reach / 2, light from the
 *  lamps is x tx + y ty + z. */
const lampPlane = (reach: number): N => varying(vec3(slant.mul(reach), rise.sub(slant.x.add(slant.y).mul(reach / 2))).mul(lampLight), "lamp");

/** What the lamps add to `light`. Materials named `.day` are for the hours when
 *  no lamp is lit, and leave that out, and the beams of the cars. */
const lampLit = (light: N, day: boolean, lit: () => N): N => (day ? light : light.add(lit()));
const hours = (name: string, day: boolean) => (day ? `${name}.day` : name);

const masonry = (name: string, day = false): Material => {
  const uv = attr("uv");
  const albedo = texture(map(name), uv).rgb;
  const t = normals(name, uv);
  // The sky lights upward tilts more than downward ones.
  const open = t.w.mul(0.42).add(0.79);
  const light = lampLit(varying(daylight.mul(2), "daylight").mul(open), day, () => {
    // The normal is (1.2 t - 0.6, near 1).
    const lamp = lampPlane(1.2);
    return varying(lampTint.mul(2), "lampTint").mul(max(lamp.x.mul(t.x).add(lamp.y.mul(t.w)).add(lamp.z), 0));
  });
  return material({ name: hours(name, day), layout: street, color: display(fog(albedo.mul(light))) });
};

/** Railings, doors, glass, lamps: one colour, no maps. */
const plain = (name: string, finish: (c: N) => N) => material({ name, layout: street, color: finish(varying(flat.add(haze.mul(hazed)), "flat")) });
/** One map under vertex light: lit shop fronts and rooms, and everything in
 *  the mirror. */
const simple = (name: string, picture: string, scale: number, finish: (c: N) => N, flat: N): Material =>
  material({ name, layout: street, color: finish(fog(texture(map(picture), attr("uv")).rgb.mul(varying(flat.mul(scale), "light")))) });

/** How far a slope of the film moves the mirror image: `rippleX`, `rippleY`.
 *  The ground's texture frame is the world's. */
const ripples = [colour("rippleX"), colour("rippleY")];
/** The mirror image is of a plane under the eye. Ground above that plane finds
 *  its reflection lower in the image: this is by how much of it, for `lowered`. */
const raised = varying(max(dot(fromEye, colour("planeNormal")).add(number("planeHeight")), 0).div(dot(fromEye, colour("ahead"))), "raised");
const lowered = uniform(new THREE.Vector2()).setName("lowered");
/** Along the ground's frame to the eye, and one less the share across it. */
const back = normalize(fromEye.negate());
const toEye = varying(vec3(back.xy, float(1).sub(back.z)), "toEye");
/** How much of the mirror image arrives: none from the sides of the slabs, and
 *  none on the bed below near slabs, which stand in its light. */
const standing = attr("extra").mul(clear).mul(number("mirrorGain")).mul(number("wet")).mul(0.95 * BRIGHT);
/** The same stone without any water: what `ground` is while `wet` is zero. */
const dryGround = (name: string, albedo: N, grain: string, uv: N, shaded: boolean, day: boolean): Material => {
  let light = lampLit(varying(daylight.mul(2), "daylight"), day, () => {
    const n = normals(grain, uv).xy;
    const lamp = lampPlane(1.1);
    return varying(lampTint.mul(2), "lampTint").mul(max(lamp.x.mul(n.x).add(lamp.y.mul(n.y)).add(lamp.z), 0));
  });
  if (shaded) light = passing(light, 1, day);
  return material({ name: hours(name, day), layout: street, color: display(fog(albedo.mul(light))) });
};
interface Paving { name: string; colour?: N; grain: string; uv: N; far?: boolean; shaded?: boolean; day?: boolean }
/** Wet paving: the stone's own colour, darkened, under a film that mirrors the
 *  street. `mirror` holds the scene seen from below the pavement. */
const ground = ({ name, colour: albedo, grain: map1, uv, far, shaded = false, day = false }: Paving): Material => {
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
  let light = lampLit(varying(daylight, "daylight"), day, () => {
    const v = varying(vec3(slant, rise).mul(lampLight), "lampVector");
    return varying(lampTint, "lampTint").mul(max(dot(v.xy, tilt).add(v.z), 0));
  });
  if (shaded) light = passing(light, 0.5, day);
  const body = albedo ? albedo.mul(light).mul(flood.mul(-0.86).add(2)) : light.mul(0.5);
  // The mirror image, moved along the screen by the slope of the film.
  const edge = min(toEye.z.sub(dot(toEye.xy, tilt)), 1);
  const image = texture(map("mirror", "linear"), screenUV.add(vec2(dot(ripples[0].xy, tilt), dot(ripples[1].xy, tilt))).add(lowered.mul(raised))).rgb;
  const e2 = edge.mul(edge);
  // Schlick's curve over 0.95, which `standing` has.
  const fresnel = e2.mul(e2).mul(edge).add(0.035 / 0.95);
  const dry = grain.z.mul(-0.55).add(0.55);
  const gloss = mix(dry, 1, flood).mul(varying(far ? standing.mul(dot(fromEye, fromEye).mul(0.004).sub(0.4).saturate()) : standing, "standing"));
  return material({ name: hours(name, day), layout: street, color: display(fog(body.add(image.mul(image).mul(fresnel.mul(gloss))))) });
};
const pavings = ["road", "flags", "paving"];
const metres = varying(positionLocal.xy.mul(number("unit")), "metres");
const paving = (name: string, shaded: boolean, day: boolean): Material =>
  ground({ name: shaded ? `${name}.near` : name, colour: texture(map(name), attr("uv")).rgb, grain: name, uv: attr("uv"), shaded, day });
/** Under the setts, and in place of them from about 15 m on. */
const bed = (day: boolean): Material => ground({ name: "bed", colour: texture(map("bed"), attr("uv")).rgb.mul(0.5), grain: "road", uv: metres.mul(0.696), far: true, day });
const water = (shaded: boolean, day: boolean): Material => ground({ name: shaded ? "water.near" : "water", grain: "road", uv: metres.mul(0.3), shaded, day });
const picture = (name: string): N => texture(map(name), attr("uv")).rgb;
const dry = (shaded: boolean, day: boolean): Material[] => {
  const name = (n: string) => `${n}.dry${shaded ? ".near" : ""}`;
  return [...pavings.map((n) => dryGround(name(n), picture(n), n, attr("uv"), shaded, day)), dryGround(name("bed"), picture("bed").mul(0.5), "road", metres.mul(0.696), shaded, day)];
};

/** The dome. walk/daylight.ts: clouds times a gradient, and the sun's glare. */
const dome: Layout = { words: 5, attributes: { position: { word: 0, format: "f32", size: 3 }, uv: { word: 3, format: "f32", size: 2 } } };
const heavens = (name: string, finish: (c: N) => N): Material => {
  const mu = varying(dot(positionLocal, colour("sunDirection")), "mu");
  const horizon = varying(abs(positionLocal.z).mul(-6.6).exp(), "horizon");
  const gradient = mix(colour("zenith"), colour("horizonColour"), horizon).add(colour("forward").mul(pow(mu.max(0.001), 113)));
  const cloud = texture(map("clouds"), attribute("uv")).rgb.mul(4);
  return material({ name, layout: dome, perspective: false, color: finish(cloud.mul(gradient)) });
};

const stones = ["blocks", "roof", "rubble", "plaster", "stone", "kirk"];
const both = [false, true];
const streets = (day: boolean): Material[] => [
  ...stones.map((name) => masonry(name, day)), ...both.flatMap((shaded) => pavings.map((name) => paving(name, shaded, day))),
  bed(day), ...both.map((shaded) => water(shaded, day)), ...both.flatMap((shaded) => dry(shaded, day)),
];
export const materials: Material[] = [
  plain("plain", display), ...streets(false), ...streets(true), simple("fronts", "fronts", 1, display, flat), simple("fabric", "fabric", 1, display, flat),
  heavens("sky", display),
  plain("plain.far", encode), ...stones.map((name) => simple(`${name}.far`, name, 2, encode, flatStone)),
  simple("fronts.far", "fronts", 1, encode, flat), simple("fabric.far", "fabric", 1, encode, flat), heavens("sky.far", encode),
  ...models(display, encode).map(material),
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
