// Materials as scenes have them, for what the back ends have to agree on: light by its causes in the vertices, maps, normals from
// a map, fog, a picture of what is mirrored, two poses, panes, and what is cut out.
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { type Layout, material as compiled, type Nodes } from "../src/tsl.ts";

const { attribute, uniform, texture, varying, vec2, vec3, vec4, mix, dot, normalize, select, abs, max, min, smoothstep, pow, positionLocal, Discard, Fn } = TSL as any;
const colour = (name: string) => uniform(new THREE.Vector3()).setName(name), pair = (name: string) => uniform(new THREE.Vector2()).setName(name), number = (name: string) => uniform(0).setName(name);
const map = (name: string, encoding = "sqrt") => { const t = new THREE.Texture(); t.name = name; t.userData.encoding = encoding; return t; };
const material = (m: Nodes) => compiled({ perspective: true, ...m });

const wall: Layout = {
  words: 5,
  attributes: {
    position: { word: 0, format: "i16", size: 3 }, slant: { word: 1, part: 2, format: "u8n", size: 2 }, uv: { word: 2, format: "f16", size: 2 },
    tint: { word: 3, format: "u8n", size: 3 }, lamp: { word: 3, part: 3, format: "u8n", size: 1 }, flux: { word: 4, format: "u8n", size: 2 }, extra: { word: 4, part: 2, format: "u8n", size: 2 },
  },
};
const fromEye = positionLocal.mul(number("unit")).add(colour("offset")), distance2 = dot(fromEye, fromEye);
const clear = varying(distance2.mul(number("fog")).negate().exp2(), "clear");
/** Up to the screen: fog, a curve like a film's, and the root that a panel undoes. */
const shown = (light: any) => { const x = mix(colour("haze"), light, clear).mul(number("exposure")); return x.mul(x.add(0.02)).div(x.mul(x.mul(0.9).add(0.6)).add(0.1)).saturate().sqrt(); };
const flux = attribute("flux").mul(attribute("flux")), lamp = attribute("lamp").mul(2).sub(1);
const falls = varying(colour("sky").mul(flux.x).add(colour("sun").mul(flux.y)).add(colour("lampColour").mul(lamp.mul(lamp).mul(select(lamp.lessThan(0), number("arcade"), number("lamps"))))), "falls");
const at = varying(attribute("uv").mul(number("mapScale")), "at"), tint = varying(attribute("tint").mul(attribute("tint")), "tint");
const picture = (name: string) => { const t = texture(map(name), at).rgb; return t.mul(t); };

const stone = picture("stone").mul(tint);
const slope = varying(vec3(attribute("slant").mul(2).sub(1), attribute("extra").x), "slope"), bump = texture(map("stone-n", "linear"), at).bias(1).xy.mul(2).sub(1);
const ripple = texture(map("ripples", "linear"), at.mul(3)).xy.sub(0.5).mul(pair("ripple")), wetness = smoothstep(0.2, 0.7, texture(map("pools", "linear"), at.mul(0.25)).x.add(number("wet")).sub(0.5));
const mirrored = texture(map("mirror"), vec2(number("screen.invX"), number("screen.invY")).mul(200).add(ripple).add(pair("lowered"))).rgb;

const small: Layout = { words: 6, attributes: { position: { word: 0, format: "i16", size: 3 }, normal: { word: 2, format: "u8n", size: 3 }, tint: { word: 2, part: 3, format: "u8n", size: 1 }, position1: { word: 3, format: "i16", size: 3 }, normal1: { word: 5, format: "u8n", size: 3 } } };
const weight = uniform(new THREE.Vector2()).setName("weight"), spread = number("spread");
const facing = normalize(mix(attribute("normal"), attribute("normal1"), spread).mul(2).sub(1)), eye = normalize(vec3(0, 1, 0).sub(positionLocal.mul(number("unit"))));

export const materials = [
  material({ name: "plain", layout: wall, color: shown(tint.mul(falls)) }),
  material({ name: "stone", layout: wall, color: shown(stone.mul(falls)) }),
  material({ name: "relief", layout: wall, color: shown(stone.mul(falls).mul(max(slope.z.add(dot(bump, slope.xy)), 0.1).mul(1.4))) }),
  material({ name: "wet", layout: wall, color: shown(mix(stone.mul(falls), mirrored.mul(mirrored).mul(0.6), wetness.mul(pow(max(slope.z, 0.01), 5)).mul(0.9).add(0.05))) }),
  material({ name: "glows", layout: wall, color: shown(tint.mul(falls).add(tint.mul(attribute("extra").y).mul(number("glowing")).mul(8))) }),
  material({ name: "cut", layout: wall, color: Fn(() => { const t = texture(map("leaves"), at); Discard(t.a.lessThan(0.4)); return shown(t.rgb.mul(t.rgb).mul(falls)); })() }),
  material({ name: "pane", layout: wall, color: vec4(shown(mirrored.mul(0.3)), min(varying(attribute("extra").x, "open").add(0.2), 1)), blend: "alpha" }),
  material({ name: "figure", layout: small, position: positionLocal.mul(weight.x).add(attribute("position1").mul(weight.y)).mul(8192), color: shown(varying(mix(colour("ground"), colour("sky"), facing.y.mul(0.5).add(0.5)).mul(attribute("tint")).add(colour("sun").mul(max(dot(facing, colour("sunDirection")), 0))).add(pow(abs(dot(facing, eye)).oneMinus(), 4).mul(0.2)), "lit")) }),
];
