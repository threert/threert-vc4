// What moves in the street, in Three.js TSL: the traveller and the crowd, the two
// cars, umbrellas, the light map that carries their shade, rain and flares.
// Light is linear and carries the exposure, as in materials.ts.
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import type { Layout, Nodes } from "../../compiler/src/tsl.ts";

// biome-ignore lint: TSL's own types reject swizzles of untyped attributes.
const { attribute, uniform, texture, varying, vec2, vec3, vec4, float, mix, dot, normalize, select, abs, max, min, cross } = TSL as any;
type N = any;
const colour = (name: string): N => uniform(new THREE.Vector3()).setName(name);
const four = (name: string): N => uniform(new THREE.Vector4()).setName(name);
const number = (name: string): N => uniform(0).setName(name);
const map = (name: string, encoding = "sqrt"): THREE.Texture => {
  const t = new THREE.Texture();
  t.name = name;
  t.userData.encoding = encoding;
  return t;
};
const power = (x: N, squarings: number): N => { for (let n = 0; n < squarings; n++) x = x.mul(x); return x; };
const square = (x: N): N => x.mul(x);
/** Near sRGB to linear, for colours on vertices. */
const linear = (c: N): N => c.mul(c);

// Light where a model stands, in the frame its vertices are in: `Lit` in
// src/play/light.rs. `keyAt` is a direction, or a place where its w is one.
const keyAt = four("keyAt"), keyLight = colour("keyLight"), skyLight = colour("skyLight"), groundLight = colour("groundLight"), eyeAt = colour("eyeAt");
/** What the air adds; the lights above have what it takes. */
const air = colour("air");

/** `people.bin` of people.py: blended key poses, and a stream of the rest. */
const poses = (keys: number): Layout => ({
  words: keys * 3 + 2,
  streams: [...Array(keys + 1).keys()].map((n) => n * 3),
  attributes: {
    ...Object.fromEntries(["a", "b", "c", "d"].slice(0, keys).flatMap((k, n) => [
      [`${k}At`, { word: n * 3, format: "i16" as const, size: 3 }],
      [`${k}Normal`, { word: n * 3 + 1, part: 1, format: "i16n" as const, size: 3 }],
    ])),
    uv: { word: keys * 3, format: "i16", size: 2 },
    paint: { word: keys * 3 + 1, format: "u8n", size: 3 },
    /** One on the head. */
    head: { word: keys * 3 + 1, part: 3, format: "u8n", size: 1 },
  },
});
/** The pose between the keys. `weights` also have the size of a step. */
const posed = (keys: number, what: string): N =>
  ["a", "b", "c", "d"].slice(0, keys).map((k, n) => attribute(`${k}${what}`).mul(number(`weight.${n}`))).reduce((a, b) => a.add(b));

interface Look { hero?: boolean; painted?: boolean }
function body(keys: number, { hero, painted }: Look) {
  let at = posed(keys, "At"), n = posed(keys, "Normal");
  if (hero) {
    // The head turns about its own axis, by a small angle.
    const turn = attribute("head").mul(number("headTurn"));
    at = vec3(at.x.add(at.y.mul(turn)), at.y.sub(at.x.sub(0.055).mul(turn)), at.z);
    n = vec3(n.x.add(n.y.mul(turn)), n.y.sub(n.x.mul(turn)), n.z);
  }
  n = normalize(n);
  const toEye = normalize(eyeAt.sub(at)), toKey = normalize(keyAt.xyz.sub(at.mul(keyAt.w)));
  const facing = dot(n, toEye).saturate(), rim = square(float(1).sub(facing));
  // Cloth lets some light around its edge.
  const key = keyLight.mul(dot(n, toKey).mul(0.88).add(0.12).saturate());
  // Feet stand in the shade of the body above them.
  const open = at.z.mul(0.5).saturate().mul(0.34).add(0.66);
  let light = mix(groundLight, skyLight, n.z.mul(0.5).add(0.5)).mul(open).add(key);
  if (painted) light = light.mul(linear(attribute("paint")));
  const shine = power(dot(n, normalize(toEye.add(toKey))).saturate(), 5);
  let gloss = keyLight.mul(shine).add(skyLight.mul(rim).mul(open));
  if (hero) {
    // The helmet mirrors the sky above its horizon.
    const up = n.z.mul(facing).mul(2).sub(toEye.z).mul(2.7).add(0.38).saturate();
    gloss = gloss.add(skyLight.mul(up.mul(up)).mul(1.3));
  }
  return { at, light, gloss };
}
const bodies = (display: (c: N) => N, encode: (c: N) => N): Nodes[] => [4, 2].flatMap((keys) => {
  const layout = poses(keys);
  const make = (name: string, look: Look, colour: (light: N, gloss: N) => N): Nodes => {
    const { at, light, gloss } = body(keys, look);
    return { name: `${name}.${keys}`, layout, position: at, color: colour(light, gloss) };
  };
  const uv = varying(attribute("uv").mul(1 / 8192), "uv");
  const cloth = texture(map("cloth"), uv).rgb;
  const made = [
    make("body", {}, (light, gloss) => display(cloth.mul(varying(light, "light")).add(varying(gloss.mul(0.05).add(air), "gloss")))),
    make("body.painted", { painted: true }, (light, gloss) => display(varying(light.add(gloss.mul(0.05)).add(air), "light"))),
    make("body.far", { painted: true }, (light) => encode(varying(light.add(air), "light"))),
  ];
  // What the traveller wears has metal in it; a mask says where.
  if (keys === 4) made.push(make("hero", { hero: true }, (light, gloss) => display(cloth.mul(varying(light, "light")).add(varying(gloss, "gloss").mul(texture(map("metal", "linear"), uv).x)).add(air))));
  // The silhouette on the ground, along the light: `lean` metres to the metre.
  const at = posed(keys, "At");
  made.push({
    name: `cast.${keys}`, layout, depth: false, color: vec4(number("shade"), 0, 0, 1),
    clip: vec4(dot(at.xy, number2("turnX")).add(at.z.mul(number("lean.x"))).add(number("spot.x")), dot(at.xy, number2("turnY")).add(at.z.mul(number("lean.y"))).add(number("spot.y")), 0.5, 1),
  });
  return made;
});
function number2(name: string): N { return uniform(new THREE.Vector2()).setName(name); }

/** `rigid.bin` of EdinburghRT's Vita cook. */
const rigid: Layout = {
  words: 6,
  attributes: {
    position: { word: 0, format: "i16", size: 3 },
    normal: { word: 1, part: 1, format: "i16n", size: 3 },
    /** From a wheel's hub, or from the closed umbrella to the open one. */
    delta: { word: 3, format: "i16", size: 3 },
    gloss: { word: 4, part: 2, format: "u8n", size: 1 },
    kind: { word: 4, part: 3, format: "u8n", size: 1 },
    /** Colour, and occlusion or a pane's cover. */
    tint: { word: 5, format: "u8n", size: 4 },
  },
};
const frame = (v: N): N => vec3(...[0, 1, 2].map((r) => dot(v, vec3(...[0, 1, 2].map((c) => number(`frame.${r}${c}`))))));

/** The street in clearcoat: a dark road, a band of stone, and the sky with its
 *  clouds and the sun. `r` points along the mirrored ray, z up. */
function surroundings(r: N, sun: N): N {
  // Stone lines both sides of the street, which runs along x.
  const open = r.z.sub(abs(r.y).mul(0.56)).mul(2.1).add(0.2).saturate();
  const t = open.mul(open).mul(open.mul(-2).add(3));
  // The dome lies in a disc: the zenith in the middle, the horizon at the rim.
  const cloud = texture(map("dome"), r.xy.mul(r.z.saturate().add(1).reciprocal()).mul(0.5).add(0.5)).rgb;
  const heavens = cloud.mul(mix(colour("horizonGlow"), colour("zenithGlow"), r.z.saturate()));
  return mix(colour("stoneGlow").mul(r.z.mul(0.7).add(0.55).saturate()), heavens.add(sun), t);
}
function shell(glass: boolean, near: boolean): { at: N; paint: N; coat: N; metal: N; n: N; toEye: N; cover: N } {
  const delta = attribute("delta").mul(1 / 8192), local = attribute("position").mul(1 / 8192);
  // Roll about the axle, then steer the front pair about its upright. The roll
  // has one off its cosine, so that what is no wheel stays.
  const [cos, sin] = [number("roll.x"), number("roll.y")], [steerCos, steerSin] = [number("steer.x"), number("steer.y")];
  const rolled = vec2(delta.x.mul(cos).add(delta.z.mul(sin)), delta.z.mul(cos).sub(delta.x.mul(sin)));
  const front = select(local.x.lessThan(0), 0, 1), spoke = vec2(delta.x.add(rolled.x), delta.y).mul(front);
  const at = vec3(
    local.x.add(rolled.x).add(spoke.x.mul(steerCos)).sub(spoke.y.mul(steerSin)),
    local.y.add(spoke.y.mul(steerCos)).add(spoke.x.mul(steerSin)),
    local.z.add(rolled.y),
  );
  const n = frame(attribute("normal")), place = frame(at);
  const toEye = eyeAt.sub(place), toKey = normalize(keyAt.xyz.sub(place.mul(keyAt.w)));
  const kind = attribute("kind"), tint = attribute("tint"), gloss = attribute("gloss");
  const base = linear(tint.xyz);
  const is = (code: number): N => float(1).sub(abs(kind.sub(code)).mul(10)).saturate();
  const metal = select(kind.sub(0.3).lessThan(0), kind.mul(4).saturate(), 0);
  const glow = vec3(1, 1.05, 1.15).mul(is(0.8).mul(9).add(is(0.4).mul(1.3))).mul(number("beams")).add(vec3(1, 0.012, 0.008).mul(is(0.6)).mul(number("brakes")));
  const open = glass ? float(1) : tint.w;
  const key = keyLight.mul(dot(n, toKey).saturate());
  // The ground's own shade lies under a car.
  const light = mix(groundLight, skyLight, n.z.mul(0.5).add(0.5)).mul(open).add(key);
  const under = place.z.mul(2).saturate().mul(0.5).add(0.5);
  const paint = light.mul(base).mul(float(1).sub(metal.mul(0.7))).mul(under).add(glow.mul(number("glowing"))).add(air);
  return { at, paint, coat: gloss.mul(open), metal: base.mul(metal.mul(0.8)).mul(open), n, toEye, cover: near ? tint.w : tint.w };
}
/** Clearcoat over paint, with the street in it, pixel by pixel. */
function car(name: string, glass: boolean, display: (c: N) => N): Nodes {
  const s = shell(glass, true);
  const n = normalize(varying(s.n, "n")), v = normalize(varying(s.toEye, "toEye"));
  const facing = abs(dot(n, v)), edge = float(1).sub(facing), e2 = edge.mul(edge);
  const fresnel = e2.mul(e2).mul(edge).mul(0.9);
  const r = n.mul(dot(n, v).mul(2)).sub(v);
  const coat = varying(s.coat, "coat");
  // The sun, or the lamp nearby, in the coat.
  const sun = keyLight.mul(power(dot(r, colour("keyFrom")).saturate(), 7).mul(18));
  const image = surroundings(r, sun).mul(number("keep"));
  const paint = varying(s.paint, "paint");
  if (glass) {
    const cover = varying(s.cover, "cover").add(fresnel).add(0.05).saturate();
    const share = fresnel.add(0.05);
    return { name, layout: rigid, position: s.at, blend: "premultiplied", color: vec4(display(paint.add(image.mul(share)).mul(cover.reciprocal())).mul(cover), cover) };
  }
  return { name, layout: rigid, position: s.at, color: display(paint.add(image.mul(varying(s.metal, "metal").add(coat.mul(fresnel.add(coat.mul(0.055))))))) };
}
/** A car without the image in its coat: far away, and in the wet street. */
function matt(name: string, finish: (c: N) => N): Nodes {
  const s = shell(false, false);
  const up = normalize(s.n).z.mul(0.5).add(0.5);
  return { name, layout: rigid, position: s.at, color: finish(varying(s.paint.add(skyLight.mul(s.coat.mul(up).mul(0.09))).add(skyLight.mul(s.metal)), "paint")) };
}
/** Umbrella cloth: lit from both sides, and a little light comes through. */
function canopy(name: string, finish: (c: N) => N): Nodes {
  const at = attribute("position").mul(1 / 8192).add(attribute("delta").mul(number("spread")).mul(1 / 8192));
  const n = frame(attribute("normal")), place = frame(at);
  const toEye = normalize(eyeAt.sub(place)), toKey = normalize(keyAt.xyz.sub(place.mul(keyAt.w)));
  const cloth = attribute("kind").mul(10).sub(9).saturate();
  const base = linear(attribute("tint").xyz).mul(mix(vec3(1), colour("clothColour"), cloth));
  const side = select(dot(n, toEye).lessThan(0), -1, 1), toward = dot(n, toKey).mul(side);
  const light = mix(groundLight, skyLight, n.z.mul(side).mul(0.5).add(0.5)).add(keyLight.mul(toward.saturate().add(toward.negate().saturate().mul(cloth).mul(0.35))));
  const shine = power(dot(n, normalize(toEye.add(toKey))).mul(side).saturate(), 4).mul(attribute("gloss"));
  return { name, layout: rigid, position: at, color: finish(varying(base.mul(light).add(keyLight.mul(shine).mul(0.12)).add(air), "light")) };
}

/** Sprites the CPU places from the eye: rain, flares, and shade on the ground. */
export const sprites: Layout = {
  words: 5,
  attributes: {
    position: { word: 0, format: "f32", size: 3 },
    corner: { word: 3, format: "i16n", size: 2 },
    tint: { word: 4, format: "u8n", size: 4 },
  },
};
const streaks: Layout = { words: 4, attributes: { position: { word: 0, format: "f32", size: 3 }, tint: { word: 3, format: "u8n", size: 4 } } };
function effects(): Nodes[] {
  const p = varying(attribute("corner"), "corner"), tint = varying(attribute("tint"), "tint");
  const round = float(1).sub(dot(p, p)).saturate(), soft = round.mul(round);
  return [
    { name: "flare", layout: sprites, blend: "add", color: vec4(tint.xyz, tint.w.mul(soft)) },
    // Into the light map: x and y of the ground are the picture's.
    { name: "patch", layout: sprites, depth: false, samples: 1, blend: "alpha", clip: vec4(attribute("position").xy, 0.5, 1), color: vec4(tint.xyz, tint.w.mul(soft)) },
    // The HUD of src/ui, in clip space over everything.
    { name: "hud", layout: sprites, depth: false, blend: "alpha", clip: vec4(attribute("position").xy, 0, 1), color: tint.mul(texture(map("hud", "linear"), p)) },
    // ThreeRT's statistics, a picture of its own.
    { name: "panel", layout: sprites, depth: false, blend: "premultiplied", clip: vec4(attribute("position").xy, 0, 1), color: texture(map("panel", "linear"), p) },
    { name: "rain", layout: streaks, shape: "lines", blend: "add", color: vec4(colour("rainColour"), tint.w) },
  ];
}

const all = (display: (c: N) => N, encode: (c: N) => N): Nodes[] => [
  ...bodies(display, encode),
  car("car", false, display), car("glass", true, display), matt("car.far", encode),
  canopy("canopy", display), canopy("canopy.far", encode), ...effects(),
];
/** What blends reads each sample of a pixel. The view has four or one. */
export const models = (display: (c: N) => N, encode: (c: N) => N): Nodes[] =>
  all(display, encode).flatMap((m) => (m.blend && !m.samples ? [m, { ...m, name: `${m.name}.one`, samples: 1 as const }] : [m]));
void [min, max, cross];
