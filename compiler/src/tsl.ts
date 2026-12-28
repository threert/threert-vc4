// Three.js TSL to scalar expressions. The input is the live node graph that
// `three/tsl` calls build; no GLSL or WGSL is made on the way. Vectors become
// arrays of scalars, `If` becomes selects and `Fn` runs inline.
//
// The vertex stage computes what the fragment stage reads: an attribute, a
// `varying()` or a built-in like `normalWorld` in a fragment expression turns
// into one varying per component that the compiled program really uses.
import type * as THREE from "three/webgpu";
import * as OWN from "three/tsl";
import { Graph, lift, plant, together, type Node, type Portable, type Sfu } from "./hir.ts";
import type { Cond } from "./isa.ts";
import type { Material } from "./material.ts";

// biome-ignore lint: three's node classes are not typed for this use.
type Any = any;
type Vec = Node[];

/** How a vertex attribute is stored: which word, and how to unpack it. */
export interface Attribute {
  /** 32-bit word of the vertex where it starts. */
  word: number;
  format: "f32" | "f16" | "i16" | "i16n" | "u8n" | "u8";
  /** The first component's part of its word: a half or a byte. */
  part?: number;
  size: number;
  /** Uniforms the stored value is multiplied by, and then added to. */
  scale?: string;
  offset?: string;
}
export interface Layout {
  words: number;
  /** The first word of each buffer, when the words come from several. */
  streams?: number[];
  attributes: Record<string, Attribute>;
}

let TSL: Any = OWN;
const named = (): Map<Any, string> => new Map(
  Object.entries({
    positionLocal: TSL.positionLocal, positionGeometry: TSL.positionGeometry, positionWorld: TSL.positionWorld, positionView: TSL.positionView,
    normalLocal: TSL.normalLocal, normalGeometry: TSL.normalGeometry, normalWorld: TSL.normalWorld, normalView: TSL.normalView, cameraPosition: TSL.cameraPosition,
    positionWorldDirection: TSL.positionWorldDirection, screenUV: TSL.screenUV, screenCoordinate: TSL.screenCoordinate, positionViewDirection: TSL.positionViewDirection,
    normalWorldGeometry: TSL.normalWorldGeometry, transformedNormalWorld: TSL.transformedNormalWorld, tangentLocal: TSL.tangentLocal, frontFacing: TSL.frontFacing,
    normalViewGeometry: TSL.normalViewGeometry, faceDirection: TSL.faceDirection, instanceIndex: TSL.instanceIndex, cameraViewMatrix: TSL.cameraViewMatrix,
    cameraWorldMatrix: TSL.cameraWorldMatrix, cameraProjectionMatrix: TSL.cameraProjectionMatrix, modelWorldMatrix: TSL.modelWorldMatrix, modelNormalMatrix: TSL.modelNormalMatrix,
    modelViewMatrix: TSL.modelViewMatrix, mediumpModelViewMatrix: TSL.mediumpModelViewMatrix, tangentWorld: TSL.tangentWorld, bitangentWorld: TSL.bitangentWorld,
    screenSize: TSL.screenSize, viewportUV: TSL.viewportUV, viewportSize: TSL.viewportSize,
  }).filter(([, n]) => n).map(([name, n]) => [n.id, name] as [Any, string]),
);
let BUILTINS = named();
/** Takes `three/tsl` from another copy of three: the one that made the nodes to
 *  come. Built-in nodes and the stack of a running `Fn` belong to a copy. */
export function adopt(tsl: object): void {
  if (tsl === TSL) return;
  TSL = tsl;
  BUILTINS = named();
}
const COMPONENT: Record<string, number> = { x: 0, y: 1, z: 2, w: 3, r: 0, g: 1, b: 2, a: 3, s: 0, t: 1, p: 2, q: 3 };
/** `cameraPosition` and its kin may be proxies; the nodes behind them have numbers. */
const builtin = (node: Any): string | undefined => BUILTINS.get(node.id);
const ALIAS: Record<string, string> = { viewportUV: "screenUV", viewportSize: "screenSize", normalWorldGeometry: "normalWorld", transformedNormalWorld: "normalWorld", normalViewGeometry: "normalView", mediumpModelViewMatrix: "modelViewMatrix" };

interface Varying { key: string; size: number; compute: (t: Tracer) => Vec }

/** What the nodes of an app's material read from outside. The names count in the
 *  order in which the graphs read them, so a build and the device agree. */
export class Binding {
  /** The first number of each uniform, and what it holds now. */
  private readonly uniforms = new Map<unknown, { at: number; read: () => number[] }>();
  /** The texture nodes, and whether a texture holds tangent-space normals. */
  readonly textures: { node: { value: THREE.Texture }; normal: boolean }[] = [];
  /** Nodes that refresh a uniform's value: `time`, references. */
  readonly updates = new Set<Any>();
  count = 0;
  /** `object` and `material` as three's node builder has them. */
  constructor(readonly material: Any, readonly object: Any = {}) {}
  uniform(node: unknown, read: () => number[]): string[] {
    let known = this.uniforms.get(node);
    const size = read().length;
    if (!known) {
      this.uniforms.set(node, (known = { at: this.count, read }));
      this.count += size;
    }
    return Array.from({ length: size }, (_, n) => `node.${known!.at + n}`);
  }
  texture(node: { value: THREE.Texture }, normal = false): string {
    let at = this.textures.findIndex((t) => t.node.value === node.value && t.normal === normal);
    if (at < 0) at = this.textures.push({ node, normal }) - 1;
    return `node.map${at}`;
  }
  /** What the uniforms are now, in the order of their numbers. */
  values(into: Float32Array): void {
    for (const { at, read } of this.uniforms.values()) into.set(read(), at);
  }
}

/** What both stages of one material share. */
export class Link {
  readonly varyings = new Map<string, Varying>();
  readonly samplers = new Map<string, THREE.Texture>();
  /** The uniform nodes by the name the runtime sets them under. */
  readonly uniforms = new Map<string, Any>();
  /** `property()` nodes by their name. */
  properties: Record<string, (t: Tracer) => Vec> = {};
  /** Varyings of an app's graph in the order it reads them. */
  private readonly own = new Map<Any, string>();
  /** Whether the app moves instances after their matrix has placed them. */
  instanced = false;
  constructor(readonly layout: Layout, readonly binding?: Binding) {}
  uniform(node: Any): string[] {
    if (this.binding) {
      if (node.getUpdateType?.() !== "none") this.binding.updates.add(node);
      return this.binding.uniform(node, () => constant(node.value));
    }
    const size = constant(node.value).length;
    const name: string = node.name || `u${node.uuid ?? node.id}`;
    this.uniforms.set(name, node);
    return size === 1 ? [name] : Array.from({ length: size }, (_, i) => `${name}.${"xyzw"[i]}`);
  }
  varying(node: Any): string {
    if (!this.binding) return node.name || `v${node.uuid ?? node.id}`;
    let name = this.own.get(node);
    if (!name) this.own.set(node, (name = `node${this.own.size}`));
    return name;
  }
}

export class Tracer {
  /** Values of `toVar()` variables. */
  private vars = new Map<Any, Vec>();
  private memo = new Map<Any, Vec>();
  /** The test of `Discard`: the pixel stays where this value is not negative. */
  keep?: Node;
  private guard?: Node;
  /** One while a loop with `Break` or `Continue` goes on, else zero. */
  private running?: { loop: Node; turn: Node };
  constructor(readonly g: Graph, readonly stage: "vertex" | "fragment", readonly link: Link) {}

  one(n: unknown): Node { return this.trace(n)[0]!; }

  trace(input: unknown): Vec {
    if (typeof input === "number") return [this.g.f(input)];
    if (typeof input === "boolean") return [this.g.f(input ? 1 : 0)];
    const node = input as Any;
    if (!node || typeof node !== "object") throw new Error(`TSL: ${String(input)} is not a node`);
    // Results stay valid until a variable changes, so variables are not kept.
    const known = this.memo.get(node);
    if (known) return known;
    const again = this.shared?.get(node);
    if (again && !this.moving) return again;
    const { value, pure } = this.lower(node);
    if (this.g.native && value.length > 1) this.g.vectors.push(value);
    if (pure) this.memo.set(node, value);
    if (this.moving && this.shared && builtin(node) === undefined) this.shared.set(node, value);
    return value;
  }
  /** Lowers `positionNode`. three gives a node one value in a stage, so what a
   *  varying has in common with it keeps the place from before the move. */
  move(node: Any): void {
    this.shared = new Map();
    this.moving = true;
    this.moved = this.trace(node).slice(0, 3);
    this.moving = false;
    this.memo.clear();
  }
  private shared?: Map<Any, Vec>;
  private moving = false;

  private lower(node: Any): { value: Vec; pure: boolean } {
    const kind: string = node.type ?? node.constructor?.name ?? "";
    const { g } = this;
    const pure = (value: Vec) => ({ value, pure: true });
    const open = (value: Vec) => ({ value, pure: false });
    const name = builtin(node);
    if (name) return pure(this.builtin(name));

    if (node.isSplitNode) { const from = this.trace(node.node); return open([...node.components].map((c: string) => from[Math.min(COMPONENT[c]!, from.length - 1)]!)); }
    if (node.isConstNode || kind === "ConstNode") return pure(constant(node.value).map((v) => g.f(v)));
    if (!node.isNode) return pure(constant(node).map((v) => g.f(v)));
    if (node.isTextureNode) return pure(this.texture(node));
    if (node.isUniformNode) {
      return pure(this.link.uniform(node).map((key) => g.uniform(key)));
    }
    if (node.isPropertyNode && this.link.properties[node.name]) return pure(this.link.properties[node.name]!(this));
    if (this.link.binding) {
      const value = this.outside(node, kind, this.link.binding);
      if (value) return open(value);
    }
    if (kind === "AttributeNode" || kind === "VertexColorNode" || kind === "BufferAttributeNode") {
      const key = kind === "VertexColorNode" ? "color" : (node._attributeName ?? node.getAttributeName?.());
      return pure(this.attribute(key));
    }
    // Where in a point the pixel is, 0 to 1 across and down.
    if (kind === "PointUVNode") return pure([g.varying("point.x"), g.varying("point.y")]);
    if (node.isVaryingNode) {
      if (this.stage === "vertex") return open(this.trace(node.node));
      return pure(this.varying(this.link.varying(node), (t) => t.trace(node.node)));
    }
    if (node.isSubBuildNode || kind === "SubBuildNode") return open(this.trace(node.node));
    if (node.isVarNode) {
      const at = this.vars.get(node);
      if (at) return open(at);
      const value = this.trace(node.node);
      this.vars.set(node, value);
      return open(value);
    }
    if (kind === "AssignNode") { this.assign(node.targetNode, this.trace(node.sourceNode)); return open([g.f(0)]); }
    if (kind === "JoinNode") return open(node.nodes.flatMap((n: Any) => this.trace(n)).slice(0, size(node.nodeType) ?? 4));
    if (kind === "ConvertNode") {
      const value = convert(this.trace(node.node), node.convertTo);
      return open(/^u?int$/.test(node.convertTo) ? value.map((n) => this.trunc(n)) : value);
    }
    if (kind === "SetNode") {
      const value = [...this.trace(node.sourceNode)], from = this.trace(node.targetNode);
      [...node.components].forEach((c: string, i) => { value[COMPONENT[c]!] = from[Math.min(i, from.length - 1)]!; });
      return open(value);
    }
    if (kind === "RotateNode") {
      const [p, angle] = [this.trace(node.positionNode), this.one(node.rotationNode)];
      if (p.length !== 2) throw new Error("TSL: rotate() of a vec3 is not translated");
      const [c, s] = [this.sin(angle, 0.25), this.sin(angle)];
      return open([g.add(g.mul(p[0]!, c), g.mul(p[1]!, s)), g.sub(g.mul(p[1]!, c), g.mul(p[0]!, s))]);
    }
    if (kind === "LoopNode") { this.loop(node.params); return open([g.f(0)]); }
    if (node.isOperatorNode) return open(this.operator(node));
    if (node.isMathNode && node.method === "transformDirection") {
      const v = this.trace(node.aNode).slice(0, 3), made = this.applied(node.bNode, v);
      if (!made) throw new Error("TSL: transformDirection() by a matrix of this kind");
      return open(this.normalize(made.slice(0, 3)));
    }
    if (node.isMathNode) return open(this.math(node.method, [node.aNode, node.bNode, node.cNode].filter((n) => n !== null && n !== undefined).map((n) => this.trace(n))));
    if (kind === "ConditionalNode") return open(this.conditional(node));
    if (kind === "StackNode") return open(this.stack(node.nodes, node.outputNode));
    if (kind === "BypassNode") { this.trace(node.callNode); return open(this.trace(node.outputNode)); }
    if (node.isShaderCallNodeInternal) return open(this.call(node.shaderNode.jsFunc, node.rawInputs ?? []));
    if (kind === "ExpressionNode") {
      const word = String(node.snippet);
      if (word.startsWith("discard")) { this.discard(); return open([g.f(0)]); }
      if ((word === "break" || word === "continue") && this.running) {
        const on = g.sub(g.f(1), this.guard ?? g.f(1));
        if (word === "break") this.running.loop = g.mul(this.running.loop, on);
        this.running.turn = g.mul(this.running.turn, on);
        return open([g.f(0)]);
      }
      throw new Error(`TSL: ${word}`);
    }
    if (node.node) return open(this.trace(node.node));
    throw new Error(`TSL: no translation for ${kind}${node.name ? ` ${node.name}` : ""}`);
  }

  private varying(key: string, compute: (t: Tracer) => Vec): Vec {
    let v = this.link.varyings.get(key);
    if (!v) {
      const size = compute(new Tracer(new Graph(), "vertex", this.link)).length;
      this.link.varyings.set(key, (v = { key, size, compute }));
    }
    return Array.from({ length: v.size }, (_, i) => this.g.varying(`${key}.${i}`));
  }

  private attribute(key: string): Vec {
    if (this.stage === "fragment") return this.varying(`a:${key}`, (t) => t.attribute(key));
    const { g } = this;
    const a = this.link.layout.attributes[key];
    if (!a) throw new Error(`TSL: the geometry has no attribute ${key}`);
    const placed = (value: Node, i: number): Node => {
      const c = "xyzw"[i];
      if (a.scale) value = g.mul(value, g.uniform(`${a.scale}.${c}`));
      return a.offset ? g.add(value, g.uniform(`${a.offset}.${c}`)) : value;
    };
    if (g.native) return Array.from({ length: a.size }, (_, i) => placed(g.attribute(`${key}.${i}`), i));
    return Array.from({ length: a.size }, (_, i) => placed(((): Node => {
      const at = (a.part ?? 0) + i;
      const word = (per: number) => g.attribute(`w${a.word + Math.floor(at / per)}`);
      switch (a.format) {
        case "f32": return word(1);
        case "f16": return g.unpack(word(2), at % 2 ? "16b" : "16a");
        case "i16": return g.itof(g.unpack(word(2), at % 2 ? "16b" : "16a"));
        case "i16n": return g.mul(g.itof(g.unpack(word(2), at % 2 ? "16b" : "16a")), g.f(1 / 32767));
        case "u8n": return g.unpack(word(4), `8${"abcd"[at % 4]}`);
        case "u8": return g.itof(g.unpack(word(4), `8${"abcd"[at % 4]}`));
      }
    })(), i));
  }

  private matrix(key: string, rows: number, v: Vec, w: number): Vec {
    const { g } = this;
    return Array.from({ length: rows }, (_, r) => {
      const sum = [0, 1, 2].map((c) => g.mul(v[c]!, g.uniform(`${key}.${r}${c}`))).reduce((a, b) => g.add(a, b));
      return w ? g.add(sum, g.uniform(`${key}.${r}3`)) : sum;
    });
  }
  /** Clip coordinates of a local position. */
  clip(position: Vec): Vec { return this.matrix(this.instanced ? "objectClip" : "clip", 4, position, 1); }
  /** The nodes of an app's results in this graph. */
  planted(own: Own, output?: Any): (at: number) => Node {
    this.plants ??= plant(this.g, own[this.stage], (op, key) => {
      const [name, part] = [key.slice(0, key.lastIndexOf(".")), Number(key.slice(key.lastIndexOf(".") + 1))];
      if (op === "uniform" && name === "output") return this.trace(output)[part] ?? this.g.f(1);
      if (op !== "varying" || name === "point") return undefined;
      if (name.startsWith("a:")) return this.attribute(name.slice(2))[part];
      const places = own.varyings[name];
      return this.varying(name, places ? (t) => places.map(t.planted(own)) : (t) => t.builtin(name))[part];
    });
    return this.plants;
  }
  private plants?: (at: number) => Node;

  /** A direction or a position in the space of `key`'s rows; its transpose. */
  private turned(key: string, v: Vec): Vec {
    const { g } = this;
    return [0, 1, 2].map((c) => [0, 1, 2].map((r) => g.mul(v[r]!, g.uniform(`${key}.${r}${c}`))).reduce((a, b) => g.add(a, b)));
  }
  /** One where the triangle shows the side the material counts as its front,
   *  minus one where it shows the other. */
  private side(): Node {
    const { g } = this, side = this.link.binding?.material.side;
    // three's BackSide is 1; only DoubleSide, which is 2, needs the register.
    if (this.stage === "vertex" || side === 0) return g.f(1);
    if (side === 1) return g.f(-1);
    return g.add(g.mul(g.itof(g.leaf("rev")), g.uniform("facing.scale")), g.uniform("facing.offset"));
  }
  private builtin(name: string): Vec {
    const { g } = this, app = this.link.binding;
    name = ALIAS[name] ?? name;
    switch (name) {
      case "cameraPosition": return ["x", "y", "z"].map((c) => g.uniform(`camera.${c}`));
      case "faceDirection": return [this.side()];
      case "frontFacing": return [g.select(this.side(), "ns", g.f(0), g.f(1))];
      case "instanceIndex": return [g.uniform("instanceIndex")];
      case "screenSize": return [g.uniform("screen.width"), g.uniform("screen.height")];
    }
    if (name === "screenUV" || name === "screenCoordinate") {
      if (this.stage === "vertex") throw new Error("TSL: screen coordinates in the vertex stage");
      // The pixel's integer position plus its centre.
      const pixel = [g.leaf("x"), g.leaf("y")].map((n) => (g.native ? n : g.add(g.itof(n), g.f(0.5))));
      if (!app) return name === "screenUV" ? pixel.map((p, i) => g.mul(p, g.uniform(`screen.inv${"XY"[i]}`))) : pixel;
      // The picture may lie on its side in the target.
      const at = ["u", "v"].map((c) => g.add(g.add(g.mul(pixel[0]!, g.uniform(`screen.${c}x`)), g.mul(pixel[1]!, g.uniform(`screen.${c}y`))), g.uniform(`screen.${c}`)));
      return name === "screenUV" ? at : at.map((v, i) => g.mul(v, g.uniform(`screen.${["width", "height"][i]}`)));
    }
    if (this.stage === "fragment") {
      const facing = (v: Vec): Vec => { const side = this.side(); return v.map((c) => g.mul(c, side)); };
      switch (name) {
        case "normalWorld": { const n = this.normalize(this.varying("normalWorld", (t) => t.builtin("normalWorld"))); return app ? facing(n) : n; }
        case "normalView": return this.matrix("view", 3, this.builtin("normalWorld"), 0);
        case "tangentWorld": case "bitangentWorld": return this.normalize(this.varying(name, (t) => t.builtin(name)));
        case "positionWorldDirection": return app ? this.normalize(this.varying("direction", (t) => t.builtin("direction"))) : this.normalize(this.varying("positionWorldDirection", (t) => t.builtin("toPixel")));
        case "positionViewDirection": return this.normalize(this.varying("positionView", (t) => t.builtin("positionView")).map((c) => g.neg(c)));
      }
      return this.varying(name, (t) => t.builtin(name));
    }
    switch (name) {
      case "positionLocal": return this.position();
      case "positionGeometry": return this.attribute("position");
      case "positionWorld": return this.placed(this.position(), 1);
      case "positionView": { const p = this.builtin("positionWorld"); return this.matrix("view", 3, p, 1); }
      case "positionViewDirection": return this.normalize(this.builtin("positionView").map((c) => g.neg(c)));
      case "normalGeometry": return this.attribute("normal");
      case "normalLocal": return this.instanced ? this.matrix("instanceNormal", 3, this.attribute("normal"), 0) : this.attribute("normal");
      case "normalWorld": return this.matrix("normal", 3, this.attribute("normal"), 0);
      case "normalView": return this.normalize(this.matrix("view", 3, this.builtin("normalWorld"), 0));
      case "tangentWorld": return this.placed(this.tangent().slice(0, 3), 0);
      case "bitangentWorld": {
        const n = this.builtin("normalWorld"), t = this.builtin("tangentWorld"), hand = this.tangent()[3]!;
        return [0, 1, 2].map((i) => g.mul(g.sub(g.mul(n[(i + 1) % 3]!, t[(i + 2) % 3]!), g.mul(n[(i + 2) % 3]!, t[(i + 1) % 3]!)), hand));
      }
      case "toPixel": { const p = this.builtin("positionWorld"), c = this.builtin("cameraPosition"); return p.map((x, i) => g.sub(x, c[i]!)); }
      case "direction": return this.placed(this.position(), 0);
      case "positionWorldDirection": return this.normalize(this.builtin(app ? "direction" : "toPixel"));
      case "tangentLocal": return this.attribute("tangent");
    }
    throw new Error(`TSL: ${name} is not translated`);
  }
  private tangent(): Vec { return this.attribute("tangent").map((c) => this.g.sub(this.g.mul(c, this.g.f(2)), this.g.f(1))); }
  /** The local position after the material's `positionNode`. An instance's own
   *  matrix comes before it, as in three. */
  position(): Vec { return this.moved ?? (this.instanced ? this.matrix("instance", 3, this.attribute("position"), 1) : this.attribute("position")); }
  /** Local to world coordinates. */
  private placed(v: Vec, w: number): Vec { return this.matrix(this.instanced ? "object" : "world", 3, v, w); }
  moved?: Vec;
  /** Whether instances are placed before `positionNode`; else `world` and `clip`
   *  hold the instance's matrix. */
  private get instanced(): boolean { return !!this.link.instanced; }

  /** Nodes that three resolves with its builder: what belongs to the material,
   *  the object and the camera. */
  private outside(node: Any, kind: string, app: Binding): Vec | undefined {
    const { g } = this;
    if (/ReferenceNode$|ReferenceBaseNode$|UserDataNode/.test(kind)) {
      node.updateReference({ material: app.material, object: app.object });
      node.updateValue();
      if (Array.isArray(node.getValueFromReference())) throw new Error(`TSL: the array ${node.property}`);
      app.updates.add(node);
      return this.trace(node.node);
    }
    if (kind === "MaterialNode") return this.trace(node.setup(this.builder()));
    if (kind === "Object3DNode" || kind === "ModelNode") {
      app.updates.add(node);
      node.object3d ??= app.object;
      return app.uniform(node, () => (node.uniformNode.value ? constant(node.uniformNode.value) : [0, 0, 0])).map((key) => g.uniform(key));
    }
    if (kind === "NormalMapNode") return this.matrix("view", 3, this.bent(node), 0);
    if (kind === "ArrayElementNode") {
      const at = g.value(this.one(node.indexNode)), list = node.node;
      if (at === undefined || !Array.isArray(list.array)) throw new Error("TSL: an element at an index that varies");
      return app.uniform(`${list.id}:${at}`, () => constant(list.array[at])).map((key) => g.uniform(key));
    }
  }
  /** As much of three's NodeBuilder as its `Fn`s and `MaterialNode` read. */
  private builder(): Any {
    const { material, object } = this.link.binding ?? { material: {}, object: {} };
    return {
      material, object, geometry: object?.geometry ?? { hasAttribute: () => true }, camera: { isPerspectiveCamera: true }, shaderStage: this.stage, context: { material },
      isFlatShading: () => false, isOpaque: () => !material.transparent, getSharedContext: () => ({}),
    };
  }
  /** The world-space normal of a node that gives one in view space. */
  normal(node: Any): Vec {
    if (node.type === "NormalMapNode") return this.bent(node);
    if (node.type === "ConvertNode" && node.node.type === "NormalMapNode") return this.bent(node.node);
    return this.turned("view", this.trace(node));
  }
  /** The normal under a tangent-space map: `slopes` in the texture, x / z and
   *  y / z over 4 and a half. */
  private bent(node: Any): Vec {
    const { g } = this;
    const texel = node.node;
    if (!texel.isTextureNode || node.normalMapType !== 0) throw new Error("TSL: normalMap() of something other than a tangent-space texture");
    const raw = this.texture(texel, true), scale = node.scaleNode ? this.trace(node.scaleNode) : [g.f(1)];
    const slope = [raw[0]!, raw[3]!].map((c, i) => g.mul(g.sub(g.mul(c, g.f(4)), g.f(2)), scale[Math.min(i, scale.length - 1)]!));
    const [n, t, b] = [this.builtin("normalWorld"), this.builtin("tangentWorld"), this.builtin("bitangentWorld")];
    return this.normalize(n.map((c, i) => g.add(g.add(c, g.mul(t[i]!, slope[0]!)), g.mul(b[i]!, slope[1]!))));
  }

  /** What a matrix does to a column vector, or `row`: a row vector to it. */
  private applied(node: Any, v: Vec, row = false): Vec | undefined {
    const { g } = this;
    if (node.isConvertNode || node.type === "ConvertNode") return /^mat/.test(node.convertTo) ? this.applied(node.node, v, row) : undefined;
    if (node.isVarNode) return this.applied(node.node, v, row);
    if (node.isShaderCallNodeInternal && builtin(node) === undefined) return undefined;
    const whole = (rows: number, columns: number, at: (r: number, c: number) => Node): Vec => {
      const [outer, inner] = row ? [columns, rows] : [rows, columns];
      return Array.from({ length: outer }, (_, o) => Array.from({ length: Math.min(inner, v.length) }, (_, i) => g.mul(v[i]!, row ? at(i, o) : at(o, i))).reduce((a, b) => g.add(a, b)));
    };
    const name = ALIAS[builtin(node) ?? ""] ?? builtin(node);
    const known = { cameraViewMatrix: "view", modelWorldMatrix: this.instanced ? "object" : "world", modelNormalMatrix: "normal" }[name ?? ""];
    if (known) {
      const size = name === "modelNormalMatrix" ? 3 : 4;
      return whole(size, size, (r, c) => (r === 3 ? g.f(c === 3 ? 1 : 0) : g.uniform(`${known}.${r}${c}`)));
    }
    // The camera has no scale: the inverse is the transpose, and the eye.
    if (name === "cameraWorldMatrix" && !row) return [0, 1, 2].map((c) => { const turned = this.turned("view", v)[c]!; return v[3] ? g.add(turned, g.mul(v[3], g.uniform(`camera.${"xyz"[c]}`))) : turned; }).concat(v[3] ? [v[3]] : []);
    if (name === "modelViewMatrix" && !row) return this.applied({ id: -1, isOperatorNode: true, op: "*", aNode: TSL.cameraViewMatrix, bNode: TSL.modelWorldMatrix }, v);
    if (node.isOperatorNode && node.op === "*") {
      const inner = this.applied(row ? node.aNode : node.bNode, v, row);
      return inner && this.applied(row ? node.bNode : node.aNode, inner, row);
    }
    if (node.isMathNode && node.method === "transpose") return this.applied(node.aNode, v, !row);
    if (node.isUniformNode && node.value?.elements) {
      const { elements } = node.value, size = elements.length === 16 ? 4 : elements.length === 9 ? 3 : 2;
      const keys = this.link.uniform(node);
      return whole(size, size, (r, c) => g.uniform(keys[c * size + r]!));
    }
    if (node.type === "JoinNode" && /^mat/.test(node.nodeType)) {
      const size = Number(node.nodeType[3]), all: Vec = node.nodes.flatMap((n: Any) => this.trace(n));
      return whole(size, size, (r, c) => all[c * size + r]!);
    }
  }

  /** A loop runs as many times as its constant bounds say, one after another. */
  private loop(params: Any[]): void {
    const { g } = this, body = params.at(-1), outer = this.running;
    const value = (x: Any): number | undefined => (typeof x === "number" ? x : x?.isNode ? g.value(this.one(x)) : undefined);
    const bounds = params.slice(0, -1).map((p, n) => {
      const own = p?.isNode || typeof p === "number" ? { end: p } : p;
      const [from, to] = [own.start === undefined ? 0 : value(own.start), value(own.end)];
      if (from === undefined || to === undefined) throw new Error("TSL: a loop whose bounds are not constants");
      const down = from > to || /^>/.test(own.condition ?? ""), by = (value(own.update) ?? 1) * (down ? -1 : 1), closed = /=/.test(own.condition ?? (from > to ? ">=" : "<"));
      if (own.update !== undefined && value(own.update) === undefined) throw new Error("TSL: a loop with a step that is not a constant");
      const steps: number[] = [];
      for (let at = from; (down ? at > to : at < to) || (closed && at === to); at += by) if (steps.push(at) > 256) throw new Error("TSL: a loop of more than 256 turns");
      return { name: own.name ?? "ijklmnop"[n]!, steps };
    });
    if (!bounds.length) throw new Error("TSL: a loop without an end");
    this.running = { loop: g.f(1), turn: g.f(1) };
    const turn = (depth: number, at: Record<string, Any>): void => {
      if (depth < bounds.length) return bounds[depth]!.steps.forEach((step) => turn(depth + 1, { ...at, [bounds[depth]!.name]: TSL.float(step) }));
      this.running!.turn = this.running!.loop;
      this.call((inputs) => body(inputs), at);
    };
    turn(0, {});
    this.running = outer;
  }
  private trunc(a: Node): Node { const x = this.g.value(a); return x !== undefined ? this.g.f(Math.trunc(x)) : this.g.itof(this.g.ftoi(a)); }

  private texture(node: Any, normal = false): Vec {
    const { g } = this, app = this.link.binding;
    if (this.stage === "vertex") throw new Error("TSL: texture reads in the vertex stage");
    const map: THREE.Texture = node.value;
    if (app && (!(map as Any)?.isTexture || (map as Any).isCubeTexture || (map as Any).isRenderTargetTexture || !(map.image as Any)?.data)) throw new Error("TSL: a texture without pixels in memory");
    const key = app ? app.texture(node.getBase?.() ?? node, normal) : map.name || `t${map.uuid}`;
    if (!app) this.link.samplers.set(key, map);
    let at = node.uvNode ? this.trace(node.uvNode) : this.attribute("uv");
    if (app && !node.uvNode && !(map.repeat.x === 1 && map.repeat.y === 1 && map.offset.x === 0 && map.offset.y === 0)) {
      const place = app.uniform(map, () => [node.value.repeat.x, node.value.repeat.y, node.value.offset.x, node.value.offset.y]).map((k) => g.uniform(k));
      at = at.map((c, i) => g.add(g.mul(c, place[i]!), place[i + 2]!));
    }
    if (node.compareNode) return [g.unpack(g.before(key, at[0]!, at[1]!, this.one(node.compareNode)), "8a")];
    const texel = g.tex(key, at[0]!, at[1]!, node.biasNode ? this.one(node.biasNode) : node.levelNode ? this.one(node.levelNode) : undefined, !!node.levelNode);
    const raw = ["8a", "8b", "8c", "8d"].map((part) => g.unpack(texel, part));
    // How the colours are stored: `sqrt` squares them, one multiply each.
    const encoding = map.userData.encoding ?? (map.colorSpace === "srgb" ? (app ? "sqrt" : "srgb") : "linear");
    if (encoding === "linear") return raw;
    return raw.map((c, i) => {
      if (i === 3) return c;
      if (encoding === "sqrt") return g.mul(c, c);
      // c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878)
      return g.mul(c, g.add(g.mul(c, g.add(g.mul(c, g.f(0.305306011)), g.f(0.682171111))), g.f(0.012522878)));
    });
  }

  private assign(target: Any, value: Vec): void {
    if (target.isSplitNode) {
      const whole = target.node;
      const now = [...this.trace(whole)];
      [...target.components].forEach((c: string, i) => { now[COMPONENT[c]!] = value[Math.min(i, value.length - 1)]!; });
      return this.assign(whole, now);
    }
    if (!target.isVarNode) throw new Error(`TSL: an assignment to ${target.constructor.name}`);
    const { g } = this, old = this.trace(target), on = this.running?.turn;
    const next = old.map((_, i) => value[Math.min(i, value.length - 1)]!);
    // After a `Break` the variables keep what they had.
    this.vars.set(target, !on || g.value(on) === 1 ? next : next.map((n, i) => g.select(g.sub(on, g.f(0.5)), "ns", old[i]!, n)));
    this.memo.clear();
  }

  private stack(nodes: Any[], output: Any): Vec {
    for (const n of nodes) this.trace(n);
    return output ? this.trace(output) : [this.g.f(0)];
  }
  private call(f: (...inputs: Any[]) => Any, inputs: Any): Vec {
    const stack = (TSL as Any).stack();
    const outer = (TSL as Any).getCurrentStack();
    (TSL as Any).setCurrentStack(stack);
    let result: Any;
    try {
      // Fn passes its arguments as an array or an object of nodes, then the builder.
      const plain = inputs.length === 1 && !inputs[0]?.isNode && inputs[0] && Object.getPrototypeOf(inputs[0]) === Object.prototype ? inputs[0] : inputs;
      const args = Array.isArray(plain) ? plain.map(asNode) : Object.fromEntries(Object.entries(plain).map(([k, v]) => [k, asNode(v)]));
      const none = Array.isArray(args) && !args.length && f.length < 2;
      result = f(...(none ? [this.builder()] : [args, this.builder()]));
    } finally {
      (TSL as Any).setCurrentStack(outer);
    }
    const last = result ?? stack.outputNode;
    let value: Vec | undefined;
    // What a function returns may be a statement of its own as well.
    for (const n of stack.nodes) { const made = this.trace(n); if (n === last && !n.isVarNode) value = made; }
    return value ?? (last === undefined || last === null ? [this.g.f(0)] : this.trace(last));
  }

  /** A comparison as the sign or zero of one value. */
  private test(node: Any): { value: Node; cond: Cond } {
    const { g } = this;
    if (node.isOperatorNode) {
      const sides = () => [this.one(node.aNode), this.one(node.bNode)] as const;
      switch (node.op) {
        case "<": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "ns" }; }
        case ">": { const [a, b] = sides(); return { value: g.sub(b, a), cond: "ns" }; }
        case ">=": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "nc" }; }
        case "<=": { const [a, b] = sides(); return { value: g.sub(b, a), cond: "nc" }; }
        case "==": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "zs" }; }
        case "!=": { const [a, b] = sides(); return { value: g.sub(a, b), cond: "zc" }; }
      }
    }
    return { value: this.one(node), cond: "zc" };
  }
  private conditional(node: Any): Vec {
    const { g } = this;
    const { value: test, cond } = this.test(node.condNode);
    const pick = (a: Vec, b: Vec): Vec => Array.from({ length: Math.max(a.length, b.length) }, (_, i) => g.select(test, cond, a[Math.min(i, a.length - 1)]!, b[Math.min(i, b.length - 1)]!));
    const run = (branch: Any): Vec => {
      if (!branch) return [g.f(0)];
      const f = branch.jsFunc ?? branch.shaderNode?.jsFunc;
      return f && !branch.isShaderCallNodeInternal ? this.call(f, []) : this.trace(branch);
    };
    const before = new Map(this.vars), guard = this.guard;
    // One where the branch runs, zero elsewhere.
    const here = g.select(test, cond, g.f(1), g.f(0));
    this.guard = guard ? g.mul(guard, here) : here;
    const a = run(node.ifNode);
    const taken = this.vars;
    this.vars = new Map(before);
    this.memo.clear();
    this.guard = undefined;
    let b: Vec = [g.f(0)];
    if (node.elseNode) {
      const other = g.sub(g.f(1), here);
      this.guard = guard ? g.mul(guard, other) : other;
      b = run(node.elseNode);
    }
    this.guard = guard;
    for (const [key, value] of taken) {
      const other = this.vars.get(key);
      if (!other) { if (!before.has(key)) this.vars.set(key, value); continue; }
      if (value !== other) this.vars.set(key, pick(value, other));
    }
    this.memo.clear();
    return node.elseNode ? pick(a, b) : a;
  }
  private discard(): void {
    const { g } = this;
    // Negative where the guard is one.
    const gone = this.guard ?? g.f(1);
    this.stay(g.sub(g.f(0.5), this.running ? g.mul(gone, this.running.turn) : gone));
  }
  /** The pixel stays where `value` is not negative. */
  stay(value: Node): void { this.keep = this.keep ? this.g.min(this.keep, value) : value; }
  /** The pixel stays where the node is true. */
  only(node: Any): void { this.stay(this.g.sub(this.one(node), this.g.f(0.5))); }

  private zip(f: (...x: Node[]) => Node, ...v: Vec[]): Vec {
    const n = Math.max(...v.map((x) => x.length));
    // A shorter vector goes on with (0, 0, 0, 1), as three converts it.
    return Array.from({ length: n }, (_, i) => f(...v.map((x) => x[x.length === 1 ? 0 : i] ?? this.g.f(i === 3 ? 1 : 0))));
  }
  dot(a: Vec, b: Vec): Node { return this.zip((x, y) => this.g.mul(x, y), a, b).reduce((x, y) => this.g.add(x, y)); }
  normalize(a: Vec): Vec { const inv = this.g.sfu("recipsqrt", this.dot(a, a)); return a.map((x) => this.g.mul(x, inv)); }
  sqrt(a: Node): Node { const x = this.g.value(a); return x !== undefined ? this.g.f(Math.sqrt(x)) : this.g.mul(a, this.g.sfu("recipsqrt", this.g.max(a, this.g.f(1e-12)))); }
  /** sin from a parabola and its correction, within 0.001. */
  sin(a: Node, turn = 0): Node {
    const { g } = this;
    // In turns: x in -0.5..0.5 is a - round(a).
    const x = g.sub(g.fract(g.add(g.mul(a, g.f(1 / (2 * Math.PI))), g.f(0.5 + turn))), g.f(0.5));
    const p = g.sub(g.mul(x, g.f(8)), g.mul(g.mul(x, g.abs(x)), g.f(16)));
    return g.add(g.mul(p, g.f(0.775)), g.mul(g.mul(p, g.abs(p)), g.f(0.225)));
  }

  private operator(node: Any): Vec {
    const { g } = this;
    if (node.op === "*" && this.link.binding) {
      const isMatrix = (n: Any): boolean => /matrix$/i.test(builtin(n) ?? "") || /^mat/.test(n.nodeType ?? n.convertTo ?? "") || (n.isVarNode && isMatrix(n.node)) || (n.isUniformNode && !!n.value?.elements) || (n.isOperatorNode && n.op === "*" && isMatrix(n.aNode) && isMatrix(n.bNode)) || (n.isMathNode && n.method === "transpose");
      const [a, b] = [isMatrix(node.aNode), isMatrix(node.bNode)];
      if (a && b) throw new Error("TSL: a product of matrices apart from a vector");
      if (a || b) {
        const v = this.trace(a ? node.bNode : node.aNode), whole = a ? node.aNode : node.bNode;
        const made = this.applied(whole, v, b);
        if (!made) throw new Error("TSL: a matrix of this kind");
        return made;
      }
    }
    if (["<", ">", "<=", ">=", "==", "!="].includes(node.op)) {
      const { value, cond } = this.test(node);
      return [g.select(value, cond, g.f(1), g.f(0))];
    }
    if (node.op === "!") return this.trace(node.aNode).map((x) => g.select(x, "zs", g.f(1), g.f(0)));
    const a = this.trace(node.aNode), b = this.trace(node.bNode);
    switch (node.op) {
      case "+": return this.zip((x, y) => g.add(x, y), a, b);
      case "-": return this.zip((x, y) => g.sub(x, y), a, b);
      case "*": return this.zip((x, y) => g.mul(x, y), a, b);
      case "/": {
        const inv = b.map((y) => g.sfu("recip", y));
        return this.zip((x, y) => g.mul(x, y), a, inv);
      }
      case "%": return this.zip((x, y) => g.mul(y, g.fract(g.mul(x, g.sfu("recip", y)))), a, b);
      case "^^": return this.zip((x, y) => g.abs(g.sub(x, y)), a, b);
      case "&&": return this.zip((x, y) => g.mul(x, y), a, b);
      case "||": return this.zip((x, y) => g.max(x, y), a, b);
    }
    throw new Error(`TSL: operator ${node.op}`);
  }

  private math(method: string, args: Vec[]): Vec {
    const { g } = this;
    const [a, b, c] = args as [Vec, Vec, Vec];
    const each = (f: (x: Node) => Node) => a.map(f);
    const sfu = (op: Sfu) => each((x) => g.sfu(op, x));
    switch (method) {
      case "negate": return each((x) => g.neg(x));
      case "abs": return each((x) => g.abs(x));
      case "floor": return each((x) => g.floor(x));
      case "ceil": return each((x) => g.neg(g.floor(g.neg(x))));
      case "round": return each((x) => g.floor(g.add(x, g.f(0.5))));
      case "fract": return each((x) => g.fract(x));
      case "sign": return each((x) => g.select(x, "ns", g.f(-1), g.select(x, "zs", g.f(0), g.f(1))));
      case "sqrt": return each((x) => this.sqrt(x));
      case "inverseSqrt": case "inversesqrt": return sfu("recipsqrt");
      case "reciprocal": return sfu("recip");
      case "exp2": return sfu("exp");
      case "log2": return sfu("log");
      case "exp": return each((x) => g.sfu("exp", g.mul(x, g.f(Math.LOG2E))));
      case "log": return each((x) => g.mul(g.sfu("log", x), g.f(Math.LN2)));
      case "sin": return each((x) => this.sin(x));
      case "cos": return each((x) => this.sin(x, 0.25));
      case "oneMinus": return each((x) => g.sub(g.f(1), x));
      case "saturate": return each((x) => g.sat(x));
      case "min": return args.reduce((x, y) => this.zip((p, q) => g.min(p, q), x, y));
      case "max": return args.reduce((x, y) => this.zip((p, q) => g.max(p, q), x, y));
      case "clamp": return this.zip((x, lo, hi) => g.min(g.max(x, lo), hi), a, b, c);
      case "step": return this.zip((edge, x) => g.select(g.sub(x, edge), "ns", g.f(0), g.f(1)), a, b);
      case "mix": return this.zip((x, y, t) => g.add(x, g.mul(g.sub(y, x), t)), a, b, c);
      case "smoothstep": return this.zip((lo, hi, x) => {
        const t = g.sat(g.mul(g.sub(x, lo), g.sfu("recip", g.sub(hi, lo))));
        return g.mul(g.mul(t, t), g.sub(g.f(3), g.mul(t, g.f(2))));
      }, a, b, c);
      case "pow": return this.zip((x, y) => this.pow(x, y), a, b);
      case "dot": return [this.dot(a, b)];
      case "cross": return [0, 1, 2].map((i) => g.sub(g.mul(a[(i + 1) % 3]!, b[(i + 2) % 3]!), g.mul(a[(i + 2) % 3]!, b[(i + 1) % 3]!)));
      case "normalize": return this.normalize(a);
      case "length": return [this.sqrt(this.dot(a, a))];
      case "distance": { const d = this.zip((x, y) => g.sub(x, y), a, b); return [this.sqrt(this.dot(d, d))]; }
      case "difference": return this.zip((x, y) => g.abs(g.sub(x, y)), a, b);
      case "trunc": return each((x) => this.trunc(x));
      case "radians": return each((x) => g.mul(x, g.f(Math.PI / 180)));
      case "degrees": return each((x) => g.mul(x, g.f(180 / Math.PI)));
      case "tan": return each((x) => g.mul(this.sin(x), g.sfu("recip", this.sin(x, 0.25))));
      case "tanh": return each((x) => { const e = g.sfu("exp", g.mul(g.min(g.max(x, g.f(-8)), g.f(8)), g.f(2 * Math.LOG2E))); return g.mul(g.sub(e, g.f(1)), g.sfu("recip", g.add(e, g.f(1)))); });
      case "asin": return each((x) => g.sub(g.f(Math.PI / 2), this.acos(x)));
      case "acos": return each((x) => this.acos(x));
      case "atan": return b ? this.zip((y, x) => this.atan(y, x), a, b) : each((y) => this.atan(y));
      case "any": return [a.map((x) => g.abs(x)).reduce((x, y) => g.max(x, y))];
      case "all": return [a.reduce((x, y) => g.mul(x, y))];
      case "refract": {
        const eta = c[0]!, d = this.dot(a, b), k = g.sub(g.f(1), g.mul(g.mul(eta, eta), g.sub(g.f(1), g.mul(d, d))));
        const s = g.add(g.mul(eta, d), this.sqrt(g.max(k, g.f(0))));
        return a.map((x, i) => g.select(k, "ns", g.f(0), g.sub(g.mul(eta, x), g.mul(s, b[i]!))));
      }
      case "faceforward": { const d = this.dot(b, c); return a.map((x) => g.select(d, "ns", x, g.neg(x))); }
      case "reflect": { const k = g.mul(this.dot(a, b), g.f(2)); return a.map((x, i) => g.sub(x, g.mul(k, b[i]!))); }
    }
    throw new Error(`TSL: ${method}() is not translated`);
  }
  /** Within 0.0002: a cubic times a root, for the positive half. */
  private acos(a: Node): Node {
    const { g } = this, x = g.min(g.abs(a), g.f(1));
    const p = g.add(g.mul(g.add(g.mul(g.add(g.mul(x, g.f(-0.0187293)), g.f(0.074261)), x), g.f(-0.2121144)), x), g.f(1.5707288));
    const half = g.mul(p, this.sqrt(g.sub(g.f(1), x)));
    return g.select(a, "ns", g.sub(g.f(Math.PI), half), half);
  }
  /** Within 0.0002, by the octant. */
  private atan(y: Node, x?: Node): Node {
    const { g } = this, one = x ?? g.f(1), [ay, ax] = [g.abs(y), g.abs(one)];
    const t = g.mul(g.min(ay, ax), g.sfu("recip", g.max(g.max(ay, ax), g.f(1e-20)))), s = g.mul(t, t);
    const p = g.mul(t, [0.0208351, -0.085133, 0.180141, -0.3302995, 0.999866].map((v) => g.f(v)).reduce((sum, v) => g.add(g.mul(sum, s), v)));
    const steep = g.select(g.sub(ax, ay), "ns", g.sub(g.f(Math.PI / 2), p), p), wide = x ? g.select(x, "ns", g.sub(g.f(Math.PI), steep), steep) : steep;
    return g.select(y, "ns", g.neg(wide), wide);
  }
  private pow(x: Node, y: Node): Node {
    const { g } = this;
    const n = g.value(y);
    if (n !== undefined && Number.isInteger(n) && n > 0 && n <= 16) {
      // By squaring, which is exact and needs no SFU.
      let power = x, out: Node | undefined;
      for (let left = n; left; left >>= 1) { if (left & 1) out = out ? g.mul(out, power) : power; if (left > 1) power = g.mul(power, power); }
      return out!;
    }
    if (n === 0.5) return this.sqrt(x);
    return g.sfu("exp", g.mul(g.sfu("log", g.max(x, g.f(1e-10))), y));
  }
}

const asNode = (v: Any) => (v && v.isNode ? v : (TSL as Any).nodeObject(v));
const size = (type?: string | null): number | undefined => (type ? { float: 1, vec2: 2, vec3: 3, vec4: 4, color: 3 }[type] : undefined);
function convert(v: Vec, to: string): Vec {
  const n = size(String(to).split("|")[0]);
  if (!n || n === v.length) return v;
  return v.length === 1 ? Array(n).fill(v[0]) : v.slice(0, n);
}
export function constant(v: Any): number[] {
  if (typeof v === "number") return [v];
  if (typeof v === "boolean") return [v ? 1 : 0];
  if (v?.isColor) return [v.r, v.g, v.b];
  if (v?.elements) return v.elements;
  if (v && "x" in v) return ["x", "y", "z", "w"].filter((k) => k in v).map((k) => v[k]);
  if (Array.isArray(v)) return v;
  if (ArrayBuffer.isView(v)) return [...(v as unknown as number[])];
  throw new Error(`TSL: a constant of type ${v?.constructor?.name}`);
}

/** What the nodes of an app's material compute, apart from any graph. The
 *  runtime hands it to the build, which puts it into the program that has the
 *  lights, the fog and the rest of a draw. */
export interface Own {
  fragment: Portable;
  /** Where each result is in `fragment`: color, opacity, normal, output... */
  results: Record<string, number[]>;
  vertex: Portable;
  position?: number[];
  varyings: Record<string, number[]>;
  instanced: boolean;
}
/** The results an app's material may bring: its `<name>Node`s. */
export const RESULTS = ["color", "opacity", "alphaTest", "roughness", "metalness", "ao", "emissive", "normal", "fragment", "output"];
/** Lowers the nodes of `material`, as `object` wears it. */
export function own(material: Any, object: Any, layout: Layout): { own: Own; binding: Binding } {
  const binding = new Binding(material, object), link = new Link(layout, binding);
  const { positionNode, maskNode } = material;
  const made: Own = { fragment: [], results: {}, vertex: [], varyings: {}, instanced: !!object.isInstancedMesh && !!positionNode };
  link.instanced = made.instanced;
  link.properties.Output = (t) => [0, 1, 2, 3].map((n) => t.g.uniform(`output.${n}`));
  for (const name of ["vertexNode", "depthNode", "geometryNode", "backdropNode", "mrtNode", "envNode"]) if (material[name]) throw new Error(`TSL: ${name}`);

  const stage = (kind: "vertex" | "fragment") => new Tracer(new Graph(), kind, link);
  const v = stage("vertex"), vertices = new Map<Node, number>();
  if (positionNode) {
    v.move(positionNode);
    made.position = lift(v.moved!, made.vertex, vertices);
  }

  const f = stage("fragment"), pixels = new Map<Node, number>();
  if (maskNode) f.only(maskNode);
  for (const name of RESULTS) {
    const node = material[`${name}Node`];
    if (node) made.results[name] = lift(name === "normal" ? f.normal(node) : f.trace(node), made.fragment, pixels);
  }
  if (f.keep) made.results.keep = lift([f.keep], made.fragment, pixels);
  for (const { key, compute } of link.varyings.values()) if (/^node\d+$/.test(key)) made.varyings[key] = lift(compute(v), made.vertex, vertices);
  return { own: made, binding };
}
/** A name for what an app's nodes compute: equal ones share a program. */
export function digest(own: Own): string {
  let h = 0x811c9dc5;
  for (const c of JSON.stringify(own)) h = Math.imul(h ^ c.charCodeAt(0), 0x01000193) >>> 0;
  return h.toString(16).padStart(8, "0");
}

export interface Nodes {
  name: string;
  layout: Layout;
  /** Results of an app's nodes: `property(type, "node.color")` reads one. */
  own?: Own;
  /** What `output` stands for in them. */
  output?: Any;
  /** Local position; the geometry's by default. */
  position?: Any;
  /** Clip coordinates, instead of the camera's transform of the position. */
  clip?: Any;
  /** The camera has perspective: the depth comes from w, which is more exact.
   *  Uniforms `depthA`, `depthB`: z/w scaled to 0..1 is depthA + depthB / w. */
  perspective?: boolean;
  /** The colour written to the frame buffer: vec3, or vec4 with coverage. */
  color: Any;
  depth?: boolean;
  /** How the colour joins the picture: `alpha` as three's NormalBlending, times
   *  its fourth component over the rest; `add` as AdditiveBlending;
   *  `premultiplied` takes the colour as it is. */
  blend?: "alpha" | "add" | "premultiplied";
  /** Samples of a pixel of the target; blended colours need to know. */
  samples?: 1 | 4;
  shape?: Material["shape"];
  /** Pixels across, for points. */
  pointSize?: Any;
}

/** A material whose stages are TSL expressions. */
export function material(m: Nodes): Material & { link: Link } {
  const link = new Link(m.layout), { own } = m;
  if (own) {
    link.instanced = own.instanced;
    for (const [name, places] of Object.entries(own.results)) link.properties[`node.${name}`] = (t) => places.map(t.planted(own, m.output));
  }
  return {
    name: m.name,
    link,
    attributes: Array.from({ length: m.layout.words }, (_, n) => `w${n}`),
    streams: m.layout.streams,
    shape: m.shape,
    fragment(g) {
      const t = new Tracer(g, "fragment", link);
      const color = t.trace(m.color);
      while (color.length < 3) color.push(color[0]!);
      if (own?.results.keep) t.stay(t.planted(own, m.output)(own.results.keep[0]!));
      const rest = { depth: m.depth, keep: t.keep ? { test: t.keep, cond: "nc" as const } : undefined };
      if (!m.blend) return { color: (color[3] || g.native ? undefined : together(g, color)) ?? g.pack8([color[0], color[1], color[2], color[3]]), ...rest };
      const alpha = color[3] ?? g.f(1), left = g.sub(g.f(1), alpha);
      const rgb = color.slice(0, 3).map((c) => (m.blend === "premultiplied" ? c : g.mul(m.blend === "alpha" ? g.sat(c) : c, alpha)));
      return { color: g.pack8(rgb), ...rest, blend: { samples: m.samples ?? 4, keep: m.blend === "add" ? undefined : g.pack8([left, left, left, left]) } };
    },
    vertex(g) {
      const t = new Tracer(g, "vertex", link);
      if (m.position) t.moved = t.trace(m.position);
      if (own?.position) t.moved = own.position.map(t.planted(own));
      const clip = (m.clip ? t.trace(m.clip) : t.clip(t.position())) as [Node, Node, Node, Node];
      const varyings: Record<string, Node> = {};
      for (const v of link.varyings.values()) v.compute(t).forEach((n, i) => { varyings[`${v.key}.${i}`] = n; });
      return { clip, varyings, perspective: m.perspective && !m.clip, pointSize: m.pointSize === undefined ? undefined : t.one(m.pointSize), position: t.moved };
    },
  };
}
