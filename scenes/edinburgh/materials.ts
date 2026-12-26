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
const tint = attr("tint").mul(attr("tint"));
/** three's FogExp2: exp(-(density d)^2); \`fog\` is density^2 log2(e). */
const clear = dot(fromEye, fromEye).mul(number("fog").negate()).exp2();

const smooth = varying(tint.mul(sky.add(sun.mul(sunLight))), "smooth");
// Divided by its own cosine, so a flat normal gives the baked value back.
const lampVector = varying(vec4(L.mul(lampLight.div(max(L.z, 0.3))), 0).xyz, "lampVector");
const lampTint = varying(tint.mul(lampColour), "lampTint");
const fogged = varying(vec4(haze.mul(float(1).sub(clear)), clear), "fogged");
const glow = varying(tint.mul(attr("glow").mul(attr("glow")).mul(GLOW).mul(number("signs"))), "glow");

/** Exposure, a filmic curve and the display's square root in one step per
 *  channel: sqrt(n / d) = n / sqrt(n d). */
export function display(c: N): N {
  const x = c.mul(number("exposure"));
  const n = x.mul(x.mul(2.35).add(0.06));
  const d = x.mul(x.mul(2.35).add(0.92)).add(0.17);
  return n.mul(n.mul(d).add(1e-6).inverseSqrt());
}
/** The mirror image's code: sqrt(x / (1 + x)), without exposure. */
const encode = (c: N): N => c.mul(c.mul(c.add(1)).add(1e-6).inverseSqrt());
const fog = (c: N): N => c.mul(fogged.w).add(fogged.xyz);
/** x and y of a normal map; z stays near one for these gentle maps. */
const bump = (name: string, uv: N, strength: number): N => texture(map(name, "linear"), uv).xw.mul(2).sub(1).mul(strength);

const masonry = (name: string, strength: number, scale = 2): Material => {
  const uv = attr("uv");
  const albedo = texture(map(name), uv).rgb;
  const n = bump(`${name}-n`, uv, strength);
  const lit = max(dot(lampVector.xy, n).add(lampVector.z), 0);
  // The sky lights upward tilts more than downward ones.
  const open = n.y.mul(0.35).add(1);
  return material({ name, layout: street, clipWords: 2, color: display(fog(albedo.mul(scale).mul(smooth.mul(open).add(lampTint.mul(lit))))) });
};

/** Railings, doors, glass, lamps: one colour, no maps. */
const plain = material({ name: "plain", layout: street, clipWords: 2, color: display(fog(smooth.add(lampTint.mul(lampVector.z.max(0))).add(glow))) });
/** Lit shop fronts and rooms. */
const lit = (name: string): Material => {
  const picture = texture(map(name), attr("uv")).rgb;
  return material({ name, layout: street, clipWords: 2, color: display(fog(picture.mul(smooth.add(lampTint.mul(lampVector.z.max(0))).add(glow)))) });
};

/** Wet paving: the stone's own colour, darkened, under a film that mirrors
 *  the street. `mirror` holds the scene seen from below the pavement. */
/** World directions across and up the picture, times how far a slope of the
 *  film moves the mirror image: \`rippleX\`, \`rippleY\`. */
const ripples = varying(vec4(...["rippleX", "rippleY"].flatMap((name) => { const v = colour(name); return [dot(v, T), dot(v, up)]; })), "ripples");
const eyeInFrame = varying(inFrame(fromEye.negate()), "eyeInFrame");
interface Paving { name: string; colour?: N; grain: string; uv: N; far?: boolean }
const ground = ({ name, colour, grain: map1, uv, far }: Paving): Material => {
  const grain = texture(map(`${map1}-n`, "linear"), uv);
  const n = grain.xy.mul(2).sub(1);
  const rough = grain.z;
  const wet = number("wet");
  const place = varying(positionLocal.xy.mul(number("unit")).add(uniform(new THREE.Vector2()).setName("basinOrigin")).mul(vec2(1 / 160, 1 / 104)), "place");
  // As walk/pavement.ts: standing water where the paving is low.
  const level = texture(map("basin", "linear"), place).x.add(n.x.mul(0.35)).saturate();
  const flood = colour ? smoothstep(0.185, 1.23, wet.mul(0.79).add(level.mul(0.67))).mul(wet) : float(1);
  const calm = float(1).sub(flood.mul(0.8));
  const tilt = n.mul(calm).mul(0.55);
  const lampShare = max(dot(lampVector.xy, tilt).add(lampVector.z), 0);
  const light = smooth.add(lampTint.mul(lampShare));
  const body = colour ? colour.mul(float(1).sub(flood.mul(0.43))).mul(light) : light.mul(0.5);
  // The mirror image, moved along the screen by the slope of the film.
  const inverse = eyeInFrame.dot(eyeInFrame).inverseSqrt();
  const cosine = eyeInFrame.z.add(dot(eyeInFrame.xy, tilt)).mul(inverse).saturate();
  const shift = vec2(dot(ripples.xy, tilt), dot(ripples.zw, tilt));
  const image = texture(map("mirror", "linear"), screenUV.add(shift)).rgb;
  const seen = image.mul(image);
  const radiance = seen.div(vec3(1.004).sub(seen));
  const edge = float(1).sub(cosine);
  const e2 = edge.mul(edge);
  const fresnel = e2.mul(e2).mul(edge).mul(0.95).add(0.035);
  const film = mix(float(1).sub(rough).mul(0.55), 1, flood).mul(wet);
  // Seen through the joints of near slabs, the bed is in their shadow.
  const gloss = far ? film.mul(inverse.mul(-14).add(1.6).saturate()) : film;
  return material({ name, layout: street, clipWords: 2, color: display(fog(body.add(radiance.mul(fresnel.mul(gloss)).mul(number("mirrorGain"))))) });
};
const metres = varying(positionLocal.xy.mul(number("unit")), "metres");
const paving = (name: string): Material => ground({ name, colour: texture(map(name), attr("uv")).rgb.mul(2), grain: name, uv: attr("uv") });
/** Under the setts, and in place of them from about 15 m on. */
const bed = ground({ name: "bed", colour: texture(map("bed"), attr("uv")).rgb, grain: "road", uv: metres.mul(0.696), far: true });
const water = ground({ name: "water", grain: "road", uv: metres.mul(0.3) });

/** In the mirror image: vertex light only. */
const far = (name: string): Material => material({
  name: `${name}.far`, layout: street, clipWords: 2,
  color: encode(fog(texture(map(name), attr("uv")).rgb.mul(2).mul(smooth.add(lampTint.mul(lampVector.z.max(0)))))),
});
const farPlain = material({ name: "plain.far", layout: street, clipWords: 2, color: encode(fog(smooth.add(lampTint.mul(lampVector.z.max(0))).add(glow))) });
const farLit = (name: string): Material => material({
  name: `${name}.far`, layout: street, clipWords: 2,
  color: encode(fog(texture(map(name), attr("uv")).rgb.mul(smooth.add(lampTint.mul(lampVector.z.max(0))).add(glow)))),
});

/** The dome. walk/daylight.ts: clouds times a gradient, and the sun's glare. */
const dome: Layout = { words: 5, attributes: { position: { word: 0, format: "f32", size: 3 }, uv: { word: 3, format: "f32", size: 2 } } };
const heavens = (name: string, finish: (c: N) => N): Material => {
  const mu = varying(dot(positionLocal, colour("sunDirection")), "mu");
  const horizon = varying(abs(positionLocal.z).mul(-6.6).exp(), "horizon");
  const gradient = mix(colour("zenith"), colour("horizonColour"), horizon).add(colour("forward").mul(pow(mu.max(0.001), 113)));
  const cloud = texture(map("clouds"), attribute("uv")).rgb.mul(4);
  return material({ name, layout: dome, clipWords: 3, perspective: false, color: finish(cloud.mul(gradient)) });
};

export const materials: Material[] = [
  plain, masonry("blocks", 0.6), masonry("roof", 0.6), masonry("rubble", 0.6), masonry("plaster", 0.6), masonry("stone", 0.6), masonry("kirk", 0.6),
  lit("fronts"), lit("fabric"), paving("road"), paving("flags"), paving("paving"), bed, water,
  ...["blocks", "roof", "rubble", "plaster", "stone", "kirk"].map(far), ...["fronts", "fabric"].map(farLit), farPlain, heavens("sky", display), heavens("sky.far", encode),
];

if (import.meta.main) {
  const trials = Number(process.env.TRIALS ?? 300);
  const only = process.argv.slice(2).filter((a) => !a.startsWith("--"));
  const made: CompiledMaterial[] = [];
  for (const m of materials.filter((m) => !only.length || only.includes(m.name))) {
    const start = performance.now();
    const c = compileMaterial(m, { trials });
    made.push(c);
    console.log(`${m.name.padEnd(12)} fs ${String(c.fs.length).padStart(3)} (${c.fs.estimate}) ${c.fs.threaded ? "2 threads" : "1 thread "} ${String(c.fs.varyings.length).padStart(2)} varyings  vs ${String(c.vs.length).padStart(3)}  cs ${c.cs.length}  ${((performance.now() - start) / 1000).toFixed(1)} s`);
    if (process.argv.includes("--show")) console.log(c.fs.code.map((i, n) => `  ${String(n).padStart(3)} ${show(i)}`).join("\n"));
  }
  await Bun.write(new URL("../../out/edinburgh/materials.qpu", import.meta.url).pathname, bundle(made));
}
