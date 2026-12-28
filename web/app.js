// HydroSim 3D view. Reads ground.bin and state.bin from the C solver, draws
// them with WebGL2, and sends commands back. All the physics is in the solver;
// only ripples, foam texture, light, trees and rain streaks are decoration.
"use strict";
const $ = id => document.getElementById(id);
const canvas = $("view");
const gl = canvas.getContext("webgl2", { antialias: true });
if (!gl) { $("status").textContent = "This browser has no WebGL2."; throw new Error("WebGL2 missing"); }
const LINEAR32 = gl.getExtension("OES_texture_float_linear");
const SCENES = ["street", "dam", "river", "flat", "lake"];
const SUN = norm([-0.55, 0.62, -0.42]);

let N = 0, gen = -1, scene = 0, mode = 0, paused = false, simTime = 0;
let bed, topH, mat, foam, depth, velU, velV;
let texA, texB, tA = 0, tB = 0, frameGap = 100, ground, light, material;
let rain = 0.0002, pour = 0.8, hmax = 1, vmax = 1;
let cam = { yaw: 0.5, pitch: 0.42, dist: 190, x: 128, y: 0, z: 128 };

// ---- small maths ---------------------------------------------------------
function norm(a) { const l = Math.hypot(...a); return a.map(v => v / l); }
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const hash = (a, b) => { const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return s - Math.floor(s); };
function camera() {
  const c = Math.cos(cam.pitch), dir = [Math.sin(cam.yaw) * c, Math.sin(cam.pitch), Math.cos(cam.yaw) * c];
  const eye = [cam.x + dir[0] * cam.dist, cam.y + dir[1] * cam.dist, cam.z + dir[2] * cam.dist];
  const right = norm(cross([0, 1, 0], dir)), up = cross(dir, right);
  const f = 1 / Math.tan(0.42), asp = canvas.width / canvas.height, n = 1, r = 3000;
  const v = [right[0], up[0], dir[0], 0, right[1], up[1], dir[1], 0, right[2], up[2], dir[2], 0,
    -dot(right, eye), -dot(up, eye), -dot(dir, eye), 1];
  const p = [f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (r + n) / (n - r), -1, 0, 0, 2 * r * n / (n - r), 0];
  const m = new Float32Array(16);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++)
    for (let k = 0; k < 4; k++) m[i * 4 + j] += p[k * 4 + j] * v[i * 4 + k];
  return { eye, right, up, dir, m, f, asp };
}

// ---- shaders -------------------------------------------------------------
const COMMON = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform mat4 uM; uniform vec3 uEye, uSun; uniform float uN, uT, uK, uRain; uniform int uMode, uScene;
uniform vec2 uRange;
uniform sampler2D uA, uB, uGround, uLight, uMat, uNoise, uMirror;
vec3 sky(vec3 d) {
  float y = max(d.y, 0.0);
  vec3 c = mix(vec3(.62,.70,.76), vec3(.20,.36,.58), pow(y, .55));
  float cl = texture(uNoise, d.xz / (y + .25) * .11 + uT * .0006).b;
  c = mix(c, vec3(.80,.83,.85), smoothstep(.42, .72, cl) * smoothstep(.0, .25, y) * .85);
  float s = max(dot(d, uSun), 0.0);
  c = mix(c, c * vec3(.62,.66,.70), clamp(uRain * 500., 0., .6));
  return c + vec3(1.,.82,.58) * (pow(s, 24.) * .16);
}
vec3 finish(vec3 c, vec3 p) {
  float d = distance(p, uEye);
  c = mix(c, vec3(.60,.68,.74), 1. - exp(-pow(d / 1100., 2.)));
  c *= .74; c = (c * (2.51 * c + .03)) / (c * (2.43 * c + .59) + .14);
  return pow(c, vec3(1. / 2.2));
}
`;
const GRID_VS = `
in vec2 aP; out vec3 vP; uniform int uWater;
vec2 uv(vec2 p) { return clamp(p, .5, uN - .5) / uN; }
void main() {
  float y = uWater == 1 ? mix(texture(uA, uv(aP)).x, texture(uB, uv(aP)).x, uK) : texture(uGround, uv(aP)).x;
  vP = vec3(aP.x, y, aP.y); gl_Position = uM * vec4(vP, 1.);
}`;
const GROUND_FS = `
in vec3 vP; out vec4 o;
vec2 uv(vec2 p) { return clamp(p, .5, uN - .5) / uN; }
void main() {
  vec2 p = vP.xz, q = uv(p); float e = 1. / uN;
  vec4 m = texture(uMat, q);
  vec3 g = texture(uNoise, p * .02).rgb, f = texture(uNoise, p * .17).rgb;
  vec3 n = normalize(vec3(texture(uGround, q - vec2(e, 0)).x - texture(uGround, q + vec2(e, 0)).x, 2.,
                          texture(uGround, q - vec2(0, e)).x - texture(uGround, q + vec2(0, e)).x));
  n = normalize(n + vec3(f.r - .5, 0., f.g - .5) * .35);
  float grass = clamp(1. - dot(m, vec4(1)), 0., 1.);
  vec3 c = mix(vec3(.10,.17,.045), vec3(.21,.25,.09), g.b) * (.65 + .7 * f.b) * grass;
  vec3 road = vec3(.105,.11,.115) * (.75 + .5 * f.b) * (.85 + .3 * g.b);
  if (uScene == 0) {
    float s = uN / 256.; vec2 w = p / s;
    float cx = abs(w.x - 128.), cz = abs(w.y - 130.), wear = .65 + .35 * f.b;
    float line = (1. - smoothstep(.14, .24, cx)) * step(.5, fract(w.y / 8.)) * step(16., cz)
               + (1. - smoothstep(.14, .24, cz)) * step(.5, fract(w.x / 8.)) * step(19., cx);
    float zebra = step(.5, fract(w.x / 1.8)) * step(cx, 11.5) * step(11.5, cz) * step(cz, 14.5)
                + step(.5, fract(w.y / 1.8)) * step(cz, 8.8) * step(14.5, cx) * step(cx, 17.5);
    road = mix(road, vec3(.62,.61,.56), clamp(line + zebra, 0., 1.) * wear);
  }
  c += road * m.r;
  vec2 slab = abs(fract(p / 2.5) - .5);
  c += vec3(.36,.35,.33) * (.8 + .35 * f.b) * (1. - .35 * smoothstep(.47, .49, max(slab.x, slab.y))) * m.g;
  c += mix(vec3(.20,.15,.10), vec3(.33,.28,.21), f.b) * (.7 + .5 * g.b) * m.b;
  c += vec3(.035) * (.4 + 1.6 * step(.5, fract(p.y * 2.))) * m.a;
  vec4 a = mix(texture(uA, q), texture(uB, q), uK);
  float wet = max(smoothstep(-.05, .02, a.x - vP.y), clamp(uRain * 900., 0., .6));
  c *= mix(1., .55, wet);
  vec2 l = texture(uLight, q).rg;
  float sun = max(dot(n, uSun), 0.) * l.r;
  vec3 col = c * (vec3(1.65,1.45,1.18) * sun + vec3(.50,.58,.68) * l.g * (.6 + .4 * n.y));
  vec3 V = normalize(uEye - vP);
  float fr = .02 + .5 * pow(1. - max(V.y, 0.), 5.);
  col += sky(reflect(-V, normalize(n + vec3(0, 3, 0)))) * fr * wet * l.g * .7;
  o = vec4(finish(col, vP), 1.);
}`;
const WATER_FS = `
in vec3 vP; out vec4 o; uniform vec2 uRes;
vec2 uv(vec2 p) { return clamp(p, .5, uN - .5) / uN; }
vec4 st(vec2 q) { return mix(texture(uA, q), texture(uB, q), uK); }
vec3 ripple(vec2 p, vec2 v, float ph) { return texture(uNoise, p - v * ph).rgb; }
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.99, 78.23))) * 43758.5); }
vec2 drops(vec2 p) {                            // rings from rain drops
  vec2 c = floor(p), f = fract(p) - .5; float h = hash(c), t = fract(uT * .9 + h);
  f -= (vec2(hash(c + 7.), hash(c + 3.)) - .5) * .5;
  float d = length(f), r = (d - t * .45) * 28.;
  return f / (d + .01) * sin(r) * exp(-r * r * .25) * (1. - t);
}
vec3 ramp(float t) {
  t = clamp(t, 0., 1.);
  vec3 a = mix(vec3(.12,.16,.42), vec3(.05,.50,.62), smoothstep(0., .35, t));
  a = mix(a, vec3(.55,.75,.30), smoothstep(.35, .65, t));
  return mix(a, vec3(.95,.55,.12), smoothstep(.65, 1., t));
}
void main() {
  vec2 p = vP.xz, q = uv(p); float e = 1. / uN;
  vec4 a = st(q);
  float d = a.x - texture(uGround, q).x;
  if (d < .003 || p.x < 0. || p.x > uN) discard;      // no water beside the map
  if (p.y < 0. || p.y > uN) { if (d < (uScene == 0 ? .06 : .6)) discard; a.w = 0.; }
  vec2 v = a.yz; float sp = length(v);
  float dx = st(q - vec2(e, 0)).x - st(q + vec2(e, 0)).x, dz = st(q - vec2(0, e)).x - st(q + vec2(0, e)).x;
  vec2 slope = vec2(dx, dz) * .5;
  // two layers of ripples carried by the current, cross-faded so they never stretch
  float t = uT * .5, p0 = fract(t), p1 = fract(t + .5), w = abs(2. * p0 - 1.);
  vec2 fl = v * 1.6;
  vec3 r = mix(ripple(p * .055, fl * .055, p0), ripple(p * .055 + .37, fl * .055, p1), w)
         + mix(ripple(p * .19, fl * .19, p0), ripple(p * .19 + .71, fl * .19, p1), w) - 1.;
  float far = 1. / (1. + distance(vP, uEye) * .004);
  float amp = ((uScene == 0 ? .14 : .06) + .30 * clamp(sp * .45, 0., 1.)) * smoothstep(0., .12, d) * far;
  vec2 det = r.rg * amp;
  if (uRain > 0.) det += (drops(p * 1.3) + drops(p * 2.1 + 9.)) * .12 * clamp(uRain * 3000., 0., 1.) * far;
  vec3 n = normalize(vec3(slope.x + det.x, 1., slope.y + det.y));
  vec3 V = normalize(uEye - vP);
  vec2 l = texture(uLight, q).rg;
  if (uMode > 0) {
    float x = uMode == 1 ? d / uRange.x : uMode == 2 ? sp / uRange.y : uMode == 3 ? d / uRange.x : a.w;
    vec3 c = ramp(x) * (.55 + .6 * max(dot(n, uSun), 0.));
    o = vec4(finish(c, vP), .93 * smoothstep(.003, .03, d)); return;
  }
  float fr = .02 + .98 * pow(1. - max(dot(n, V), 0.), 5.);
  fr = min(fr, uScene == 0 ? .5 : .85);          // muddy, choppy water mirrors less
  vec3 R = reflect(-V, n); R.y = abs(R.y);
  vec4 mir = texture(uMirror, gl_FragCoord.xy / uRes + n.xz * vec2(.10, .16));
  vec3 refl = mix(sky(R), mir.rgb, mir.a);
  float spec = pow(max(dot(n, normalize(V + uSun)), 0.), 420.) * 3. * l.r * (1. - .9 * clamp(uRain * 6000., 0., 1.));  // no glare in rain
  // muddy flood water: light is lost with depth along the line of sight
  float path = d / max(V.y, .25);
  vec3 clear = exp(-path * (uScene == 0 ? vec3(3.2,3.6,4.6) : vec3(.95,.70,.80)));
  vec3 body = (uScene == 0 ? vec3(.23,.185,.12) : vec3(.075,.14,.125)) * (.45 + .75 * l.r * max(dot(n, uSun), 0.)) * l.g;
  float T = dot(clear, vec3(.333));
  // foam: made in the page from breaking and colliding water, textured here
  float tex = mix(ripple(p * .12, fl * .12, p0).b, ripple(p * .12 + .5, fl * .12, p1).b, w) * .6
            + mix(ripple(p * .41, fl * .41, p0).b, ripple(p * .41 + .2, fl * .41, p1).b, w) * .4;
  float fo = clamp(a.w, 0., 1.);
  fo = smoothstep(.80 - .45 * fo, 1.02 - .40 * fo, tex) * smoothstep(0., .15, fo);
  vec3 foamC = vec3(.80,.80,.77) * (.45 + .65 * l.r) * l.g;
  vec3 c = body * (1. - clear) * (1. - fr) + refl * fr + vec3(1.,.88,.7) * spec;
  float alpha = 1. - (1. - fr) * T;
  c /= max(alpha, .02);
  alpha *= smoothstep(.003, .035, d);
  c = mix(c, foamC, fo * .85); alpha = mix(alpha, 1., fo * .85);
  o = vec4(finish(c, vP), alpha);
}`;
// Buildings, dam, blocks and trees. aK: 0 wall, 1 roof, 2 bark, 3 leaves, 4 concrete
const SOLID_VS = `
in vec3 aP, aNn; in vec4 aI; out vec3 vP, vN; out vec4 vI; uniform int uFlip;
void main() {
  vP = aP; vN = aNn; vI = aI; vec3 w = aP;
  if (uFlip == 1) w.y = 2. * aI.y - w.y;        // mirror image for reflections
  gl_Position = uM * vec4(w, 1.);
}`;
const SOLID_FS = `
in vec3 vP, vN; in vec4 vI; out vec4 o; uniform int uFlip;
void main() {
  int k = int(vI.x + .5); float h = vP.y - vI.y, id = vI.z, top = vI.w;
  vec3 n = normalize(vN), c; float gloss = 0.;
  vec3 V = normalize(uEye - vP);
  float along = abs(n.x) > .5 ? vP.z : vP.x;
  float f = texture(uNoise, vec2(along, h) * .09).b, g = texture(uNoise, vec2(along, h) * .013 + id).b;
  if (k == 0) {
    vec3 brick = mix(vec3(.34,.17,.12), vec3(.46,.38,.29), fract(id * 7.3));
    brick = mix(brick, vec3(.50,.49,.46), step(.66, fract(id * 3.7)));
    c = brick * (.75 + .3 * f + .25 * g);
    float fh = 3.2, fw = 3.4; vec2 cell = vec2(along / fw, h / fh), w = fract(cell);
    float win = step(.24, w.x) * step(w.x, .76) * step(.30, w.y) * step(w.y, .80) * step(h, top - .9) * step(.0, h);
    float frame = step(.20, w.x) * step(w.x, .80) * step(.25, w.y) * step(w.y, .84) * step(h, top - .9) - win;
    c = mix(c, vec3(.62,.61,.58), frame * .8);
    float bar = 1. - step(.02, abs(w.x - .5));
    if (win > .5 && bar < .5) { c = vec3(.025,.035,.045); gloss = .55; }
    c *= .6 + .4 * smoothstep(0., 2.5, h);
    c = mix(c, vec3(.42), step(top - .45, h) * .8);
  } else if (k == 1) c = vec3(.19,.19,.20) * (.85 + .3 * texture(uNoise, vP.xz * .15).b);
  else if (k == 2) c = vec3(.13,.09,.06);
  else if (k == 3) { float t = texture(uNoise, vP.xz * .21 + vP.y * .13).b;
    c = mix(vec3(.045,.10,.022), vec3(.17,.23,.06), t) * (.75 + .5 * id); n = normalize(n + (t - .5) * 1.2); }
  else c = vec3(.44,.43,.40) * (.65 + .35 * f + .25 * g) * (.9 + .1 * step(.03, fract(h / 2.)));
  float sun = max(dot(n, uSun), 0.);
  vec3 col = c * (vec3(1.65,1.45,1.18) * sun + mix(vec3(.24,.24,.22), vec3(.52,.60,.70), n.y * .5 + .5));
  if (gloss > 0.) { vec3 R = reflect(-V, n); col += sky(R) * (.12 + gloss * pow(1. - max(dot(n, V), 0.), 3.)); }
  o = uFlip == 1 ? vec4(col, 1.) : vec4(finish(col, vP), 1.);
  if (uFlip == 1 && h < 0.) discard;
}`;
const SKY_VS = `
in vec2 aP; out vec3 vD; uniform vec3 uR, uU, uD; uniform vec2 uF;
void main() { vD = uR * aP.x * uF.x + uU * aP.y * uF.y - uD; gl_Position = vec4(aP, .9999, 1.); }`;
const SKY_FS = `
in vec3 vD; out vec4 o;
void main() { vec3 d = normalize(vD);
  vec3 c = mix(vec3(.60,.68,.74), sky(d), smoothstep(-.02, .16, d.y));
  o = vec4(finish(c, uEye), 1.); }`;
const RAIN_VS = `
in vec4 aP; out float vA;
void main() {
  vec3 b = vec3(90., 60., 90.), c = uEye;
  vec3 p = aP.xyz * b; p.y -= uT * (38. + 10. * fract(aP.x * 91.)); p.x += uT * 5.;
  p = mod(p - c, b) - b * .5 + c;
  p += vec3(-.13, 1., 0.) * aP.w * 1.1;
  vA = smoothstep(2., 12., distance(p, c)) * step(fract(aP.z * 57.), uRain * 800. + .15);
  gl_Position = uM * vec4(p, 1.);
}`;
const RAIN_FS = `in float vA; out vec4 o; void main() { o = vec4(.85,.90,.95, .20 * vA); }`;

function program(vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, COMMON + src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  ["aP", "aNn", "aI"].forEach((a, i) => gl.bindAttribLocation(p, i, a));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const k = gl.getActiveUniform(p, i).name; u[k] = gl.getUniformLocation(p, k); }
  return { p, u };
}
const P = { ground: program(GRID_VS, GROUND_FS), water: program(GRID_VS, WATER_FS),
  solid: program(SOLID_VS, SOLID_FS), sky: program(SKY_VS, SKY_FS), rain: program(RAIN_VS, RAIN_FS) };

// ---- textures and meshes -------------------------------------------------
function texture(w, h, internal, format, type, data, wrap = gl.CLAMP_TO_EDGE, mip = false, old = null) {
  const t = old || gl.createTexture();
  gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
  if (mip) gl.generateMipmap(gl.TEXTURE_2D);
  return t;
}
const floatTex = (n, data, old) =>
  texture(n, n, LINEAR32 ? gl.RGBA32F : gl.RGBA16F, gl.RGBA, gl.FLOAT, data, gl.CLAMP_TO_EDGE, false, old);

// Tiling noise: r, g = slope of the noise (ripples), b = the noise itself
const noiseTex = (() => {
  const S = 256, h = new Float32Array(S * S), px = new Uint8Array(S * S * 4);
  for (let f = 8, a = 0.5, o = 0; o < 5; f *= 2, a *= 0.55, o++)
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const u = x * f / S, v = y * f / S, i = Math.floor(u), j = Math.floor(v);
      const s = t => t * t * (3 - 2 * t), a1 = s(u - i), b1 = s(v - j);
      const g = (p, q) => hash((p % f) + o * 17, (q % f) + o * 31);
      h[y * S + x] += a * ((g(i, j) * (1 - a1) + g(i + 1, j) * a1) * (1 - b1) + (g(i, j + 1) * (1 - a1) + g(i + 1, j + 1) * a1) * b1);
    }
  let lo = 9, hi = -9; for (const v of h) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const at = (x, y) => (h[((y + S) % S) * S + (x + S) % S] - lo) / (hi - lo);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const o = (y * S + x) * 4;
    px[o] = clamp(128 + (at(x - 1, y) - at(x + 1, y)) * 700, 0, 255);
    px[o + 1] = clamp(128 + (at(x, y - 1) - at(x, y + 1)) * 700, 0, 255);
    px[o + 2] = at(x, y) * 255; px[o + 3] = 255;
  }
  return texture(S, S, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, px, gl.REPEAT, true);
})();

function mesh(arrays, index) {
  const vao = gl.createVertexArray(), bufs = [];
  gl.bindVertexArray(vao);
  arrays.forEach(([data, n], i) => {
    const b = gl.createBuffer(); bufs.push(b);
    gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 0, 0);
  });
  if (index) { const b = gl.createBuffer(); bufs.push(b);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW); }
  gl.bindVertexArray(null);
  return { vao, bufs, count: index ? index.length : arrays[0][0].length / arrays[0][1] };
}
function freeMesh(m) { if (m) { gl.deleteVertexArray(m.vao); m.bufs.forEach(b => gl.deleteBuffer(b)); } }

let grid, solids;
const quad = mesh([[[-1, -1, 1, -1, -1, 1, 1, 1], 2]]);
const rainMesh = (() => { const a = [];
  for (let i = 0; i < 5000; i++) { const p = [Math.random(), Math.random(), Math.random()]; a.push(...p, 0, ...p, 1); }
  return mesh([[a, 4]]); })();

function makeGrid() {                 // one vertex per cell, plus a wide border
  const line = [], ext = [2, 5, 10, 20, 40, 80, 160, 320, 640, 1300, 2600];
  for (let i = ext.length - 1; i >= 0; i--) line.push(-ext[i]);
  for (let i = 0; i < N; i++) line.push(i + 0.5);
  ext.forEach(e => line.push(N + e));
  const L = line.length, v = new Float32Array(L * L * 2), ix = new Uint32Array((L - 1) * (L - 1) * 6);
  for (let i = 0, k = 0; i < L; i++) for (let j = 0; j < L; j++) { v[k++] = line[j]; v[k++] = line[i]; }
  for (let i = 0, k = 0; i < L - 1; i++) for (let j = 0; j < L - 1; j++) {
    const a = i * L + j; ix.set([a, a + L, a + 1, a + 1, a + L, a + L + 1], k); k += 6; }
  freeMesh(grid); grid = mesh([[v, 2]], ix);
}

function makeSolids() {
  const pos = [], nor = [], inf = [];
  const tri = (a, b, c, n, i) => { pos.push(...a, ...b, ...c); nor.push(...n, ...n, ...n); inf.push(...i, ...i, ...i); };
  const rect = (a, b, c, d, n, i) => { tri(a, b, c, n, i); tri(a, c, d, n, i); };
  // group touching cells, so a whole building shares one base, roof line and colour
  const label = new Int32Array(N * N).fill(-1), info = [];
  for (let s = 0; s < N * N; s++) {
    if (!(topH[s] > 0) || label[s] >= 0) continue;
    const stack = [s], id = info.length; let base = 1e9, roof = -1e9, n = 0; label[s] = id;
    while (stack.length) {
      const c = stack.pop(), x = c % N, y = (c / N) | 0; n++;
      base = Math.min(base, bed[c]); roof = Math.max(roof, bed[c] + topH[c]);
      for (const [q, ok] of [[c - 1, x > 0], [c + 1, x < N - 1], [c - N, y > 0], [c + N, y < N - 1]])
        if (ok && topH[q] > 0 && label[q] < 0 && Math.abs(topH[q] + bed[q] - topH[c] - bed[c]) < 3) { label[q] = id; stack.push(q); }
    }
    const x = s % N, y = (s / N) | 0;
    info.push({ base, roof, id: hash(x, y), concrete: n < 40 || (SCENES[scene] === "dam" && y > N * .3 && y < N * .36) });
  }
  const roofAt = (x, y) => (x < 0 || y < 0 || x >= N || y >= N || !(topH[y * N + x] > 0)) ? -1e9 : info[label[y * N + x]].roof;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const c = y * N + x; if (label[c] < 0) continue;
    const b = info[label[c]], r = b.roof, lo = b.base - 1, H = r - b.base;
    const w = [b.concrete ? 4 : 0, b.base, b.id, H], t = [b.concrete ? 4 : 1, b.base, b.id, H];
    rect([x, r, y], [x, r, y + 1], [x + 1, r, y + 1], [x + 1, r, y], [0, 1, 0], t);
    if (roofAt(x - 1, y) < r) rect([x, lo, y], [x, lo, y + 1], [x, r, y + 1], [x, r, y], [-1, 0, 0], w);
    if (roofAt(x + 1, y) < r) rect([x + 1, lo, y], [x + 1, r, y], [x + 1, r, y + 1], [x + 1, lo, y + 1], [1, 0, 0], w);
    if (roofAt(x, y - 1) < r) rect([x, lo, y], [x, r, y], [x + 1, r, y], [x + 1, lo, y], [0, 0, -1], w);
    if (roofAt(x, y + 1) < r) rect([x, lo, y + 1], [x + 1, lo, y + 1], [x + 1, r, y + 1], [x, r, y + 1], [0, 0, 1], w);
  }
  // trees on grass (scenery only: water passes through them)
  const ball = (cx, cy, cz, r, base, id) => {
    const at = (a, b) => { const n = [Math.sin(b) * Math.cos(a), Math.cos(b), Math.sin(b) * Math.sin(a)];
      const k = r * (0.82 + 0.36 * hash(Math.round(a * 9) % 57 + cx, Math.round(b * 9) + cz));
      return [[cx + n[0] * k, cy + n[1] * k * .85, cz + n[2] * k], n]; };
    const A = 9, B = 6, i = [3, base, id, 0];
    const put = p => { pos.push(...p[0]); nor.push(...p[1]); inf.push(...i); };
    for (let u = 0; u < A; u++) for (let v = 0; v < B; v++) {
      const a0 = (u % A) * 2 * Math.PI / A, a1 = ((u + 1) % A) * 2 * Math.PI / A, b0 = v * Math.PI / B, b1 = (v + 1) * Math.PI / B;
      const p = at(a0, b0), q = at(a1, b0), s = at(a1, b1), t = at(a0, b1);
      [p, q, s, p, s, t].forEach(put);
    }
  };
  const step = SCENES[scene] === "street" ? 9 : 11, chance = SCENES[scene] === "street" ? .8 : .5, R = 120;
  if (scene < 3) for (let gy = -R; gy < N + R; gy += step) for (let gx = -R; gx < N + R; gx += step) {
    if (hash(gx, gy) > chance) continue;
    const x = gx + hash(gx + 1, gy) * step * .8, y = gy + hash(gx, gy + 1) * step * .8;
    const cx = clamp(Math.floor(x), 0, N - 1), cy = clamp(Math.floor(y), 0, N - 1);
    let free = true;
    for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
      const c = clamp(cy + dy, 0, N - 1) * N + clamp(cx + dx, 0, N - 1);
      if (mat[c] !== 0 || topH[c] > 0) free = false;
    }
    if (!free) continue;
    const b = bed[cy * N + cx], s = .75 + .7 * hash(gx + 5, gy), id = hash(gx, gy + 9), k = [2, b, id, 0], h = 3 * s, w = .22 * s;
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const a = [x + (dx - dz) * w, b - .5, y + (dz + dx) * w], c = [x + (dx + dz) * w, b - .5, y + (dz - dx) * w];
      rect(a, c, [c[0], b + h, c[2]], [a[0], b + h, a[2]], [dx, 0, dz], k);
    }
    ball(x, b + h + 1.1 * s, y, 2.2 * s, b, id);
    ball(x + 1.1 * s, b + h + .3 * s, y + .6 * s, 1.5 * s, b, id);
    ball(x - .9 * s, b + h + .5 * s, y - .8 * s, 1.6 * s, b, id);
  }
  freeMesh(solids); solids = pos.length ? mesh([[pos, 3], [nor, 3], [inf, 4]]) : null;
}

function makeGroundTextures() {
  const g = new Float32Array(N * N * 4), m = new Uint8Array(N * N * 4);
  for (let c = 0; c < N * N; c++) { g[c * 4] = bed[c]; if (mat[c] > 0) m[c * 4 + mat[c] - 1] = 255; }
  ground = floatTex(N, g, ground);
  material = texture(N, N, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, m, gl.CLAMP_TO_EDGE, false, material);
  // sun shadows and corner darkening from the buildings, at twice the grid size
  const S = N * 2, sh = new Float32Array(S * S), ao = new Float32Array(S * S), px = new Uint8Array(S * S * 2);
  const hgt = (x, y) => { const i = Math.floor(x), j = Math.floor(y);
    if (i < 0 || j < 0 || i >= N || j >= N) return -99; const c = j * N + i; return bed[c] + (topH[c] > 0 ? topH[c] : 0); };
  let peak = 0; for (let c = 0; c < N * N; c++) peak = Math.max(peak, bed[c] + topH[c]);
  const hl = Math.hypot(SUN[0], SUN[2]), sx = SUN[0] / hl, sz = SUN[2] / hl, rise = SUN[1] / hl;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const X = (x + .5) / 2, Y = (y + .5) / 2, h0 = bed[(Y | 0) * N + (X | 0)] + .1; let lit = 1;
    for (let t = .7; h0 + t * rise < peak; t += .7) if (hgt(X + sx * t, Y + sz * t) > h0 + t * rise) { lit = 0; break; }
    let near = 0;
    for (let a = 0; a < 8; a++) for (const r of [1.2, 3, 6])
      if (hgt(X + Math.cos(a * .785) * r, Y + Math.sin(a * .785) * r) > h0 + 1) near++;
    sh[y * S + x] = lit; ao[y * S + x] = 1 - near / 24 * .8;
  }
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {     // soften the edges
    let a = 0, b = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const c = clamp(y + j, 0, S - 1) * S + clamp(x + i, 0, S - 1); a += sh[c]; b += ao[c]; }
    px[(y * S + x) * 2] = a / 9 * 255; px[(y * S + x) * 2 + 1] = b / 9 * 255;
  }
  light = texture(S, S, gl.RG8, gl.RG, gl.UNSIGNED_BYTE, px, gl.CLAMP_TO_EDGE, false, light);
}

// ---- data from the solver ------------------------------------------------
async function floats(name) {
  const r = await fetch("/" + name, { cache: "no-store" });
  if (!r.ok) throw new Error(name);
  return new Float32Array(await r.arrayBuffer());
}

const VIEWS = { street: [0.05, 0.16, 52, 0.50, 0.49], dam: [0.45, 0.42, 185, 0.5, 0.48], river: [0.6, 0.45, 175, .5, .5] };
async function loadGround() {
  const f = await floats("ground.bin"), n = f[0], fresh = n !== N || f[3] !== scene || gen < 0;
  const grew = n !== N;
  N = n; scene = f[3]; gen = f[2];
  bed = new Float32Array(N * N); topH = new Float32Array(N * N); mat = new Uint8Array(N * N);
  for (let c = 0; c < N * N; c++) { bed[c] = f[4 + c * 3]; topH[c] = f[5 + c * 3]; mat[c] = f[6 + c * 3]; }
  if (grew) { makeGrid(); depth = velU = velV = null; }
  if (fresh) {
    foam = new Float32Array(N * N); tA = tB = 0;
    const [yaw, pitch, dist, x, z] = VIEWS[SCENES[scene]] || VIEWS.river;
    cam = { yaw, pitch, dist: dist * N / 256, x: x * N, z: z * N, y: bed[(N >> 1) * N + (N >> 1)] };
  }
  makeGroundTextures(); makeSolids();
  document.querySelectorAll("#scenes button").forEach(b => b.classList.toggle("on", b.dataset.v === SCENES[scene]));
  $("gate").hidden = SCENES[scene] !== "dam";
}

function takeState(f) {
  const n2 = N * N, h = new Float32Array(n2), u = new Float32Array(n2), v = new Float32Array(n2), out = new Float32Array(n2 * 4);
  const dt = clamp(f[1] - simTime, 0, 1); simTime = f[1];
  let hm = 0, vm = 0;
  for (let c = 0; c < n2; c++) {
    h[c] = f[4 + c * 4]; u[c] = f[5 + c * 4]; v[c] = f[6 + c * 4];
    if (h[c] > .02) { hm = Math.max(hm, h[c]); vm = Math.max(vm, Math.hypot(u[c], v[c])); }
  }
  hmax = hmax * .9 + Math.max(hm, .05) * .1; vmax = vmax * .9 + Math.max(vm, .1) * .1;
  const WET = .004, old = foam, next = new Float32Array(n2);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const c = y * N + x, o = c * 4;
    if (h[c] > WET) {
      out[o] = bed[c] + h[c]; out[o + 1] = u[c]; out[o + 2] = v[c];
      // foam drifts with the current, fades, and forms where water collides or breaks
      const bx = clamp(x - u[c] * dt, 0, N - 1.01), by = clamp(y - v[c] * dt, 0, N - 1.01), i = bx | 0, j = by | 0, p = bx - i, q = by - j, k = j * N + i;
      let fo = (old[k] * (1 - p) + old[k + 1] * p) * (1 - q) + (old[k + N] * (1 - p) + old[k + N + 1] * p) * q;
      const xl = x > 0 && h[c - 1] > WET ? c - 1 : c, xr = x < N - 1 && h[c + 1] > WET ? c + 1 : c;
      const yu = y > 0 && h[c - N] > WET ? c - N : c, yd = y < N - 1 && h[c + N] > WET ? c + N : c;
      const squeeze = Math.max(0, u[xl] - u[xr] + v[yu] - v[yd]);
      const steep = Math.hypot(bed[xl] + h[xl] - bed[xr] - h[xr], bed[yu] + h[yu] - bed[yd] - h[yd]);
      const spin = Math.abs(v[xr] - v[xl] - u[yd] + u[yu]);
      const sp = Math.hypot(u[c], v[c]), fast = Math.max(0, sp / Math.sqrt(9.81 * h[c]) - 1.8) * Math.min(1, h[c] * 4);
      const make = Math.max(0, squeeze - .5) * .7 + Math.max(0, steep - .25) * sp * .25 + Math.max(0, spin - 1.2) * .15 + fast * .08;
      next[c] = Math.min(1, fo * Math.exp(-dt * .7) + make * dt * Math.min(1, h[c] * 10));
      out[o + 3] = mode === 4 ? f[7 + o] : next[c];
    } else {
      // dry or solid: continue the surface of the wet neighbours, so the
      // waterline is where the surface cuts the ground
      let e = 0, k = 0;
      for (let j = Math.max(0, y - 1); j <= Math.min(N - 1, y + 1); j++)
        for (let i = Math.max(0, x - 1); i <= Math.min(N - 1, x + 1); i++) {
          const q = j * N + i, w = f[4 + q * 4]; if (w > WET) { e += bed[q] + w; k++; } }
      out[o] = k ? e / k : bed[c] - .08;
      if (h[c] >= 0) out[o] = Math.min(out[o], bed[c] - .01);
    }
  }
  foam = next; depth = h; velU = u; velV = v;
  const now = performance.now();
  [texA, texB] = [texB, texA];
  texB = floatTex(N, out, texB);
  if (!tB || !texA) texA = floatTex(N, out, texA);
  if (tB) frameGap = frameGap * .8 + clamp(now - tB, 30, 500) * .2;
  tA = tB; tB = now;
}

let lastSeen = 0, lastStamp = -1;
async function pollState() {
  try {
    const f = await floats("state.bin");
    if (f.length !== 4 + f[0] * f[0] * 4) throw new Error("size");
    if (f[2] !== gen || f[0] !== N) await loadGround();
    if (f[2] === gen && f[0] === N && (f[1] !== simTime || !tB || paused)) takeState(f);
  } catch (e) { if (!(e instanceof TypeError) && !/bin|size/.test(e.message)) console.error(e); }
  setTimeout(pollState, 40);
}
async function pollLog() {
  try {
    const r = await fetch("/solver.log", { cache: "no-store" });
    if (r.ok) {
      const t = (await r.text()).trimEnd().split("\n"), el = $("log");
      const end = el.scrollTop + el.clientHeight > el.scrollHeight - 60;
      el.textContent = t.slice(-150).join("\n"); if (end) el.scrollTop = el.scrollHeight;
      const off = /^stopped/.test(t[t.length - 1]);
      $("status").textContent = off ? "Solver stopped. Start it with ./run.sh"
        : `${paused ? "Paused at" : "Time"} ${simTime.toFixed(1)} s, deepest ${hmax.toFixed(2)} m, fastest ${vmax.toFixed(1)} m/s`;
    }
  } catch { $("status").textContent = "No connection. Start HydroSim with ./run.sh"; }
  setTimeout(pollLog, 700);
}
const send = t => fetch("/cmd", { method: "POST", body: t + "\n" }).catch(() => {});

// ---- drawing -------------------------------------------------------------
const mirror = { fb: gl.createFramebuffer(), depth: gl.createRenderbuffer(), tex: null, w: 0, h: 0 };
function resize() {
  const r = Math.min(devicePixelRatio || 1, 1.5), w = Math.max(1, Math.round(innerWidth * r)), h = Math.max(1, Math.round(innerHeight * r));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const mw = Math.max(1, w >> 1), mh = Math.max(1, h >> 1);
  if (mirror.w === mw && mirror.h === mh) return;
  mirror.w = mw; mirror.h = mh;
  mirror.tex = texture(mw, mh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null, gl.CLAMP_TO_EDGE, false, mirror.tex);
  gl.bindRenderbuffer(gl.RENDERBUFFER, mirror.depth);
  gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, mw, mh);
  gl.bindFramebuffer(gl.FRAMEBUFFER, mirror.fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, mirror.tex, 0);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, mirror.depth);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}
function use(pr, c, time) {
  const u = pr.u; gl.useProgram(pr.p);
  gl.uniformMatrix4fv(u.uM ?? null, false, c.m);
  gl.uniform3fv(u.uEye ?? null, c.eye); gl.uniform3fv(u.uSun ?? null, SUN);
  gl.uniform1f(u.uN ?? null, N); gl.uniform1f(u.uT ?? null, time); gl.uniform1f(u.uRain ?? null, rain);
  gl.uniform1f(u.uK ?? null, clamp((performance.now() - tB) / frameGap, 0, 1));
  gl.uniform1i(u.uMode ?? null, mode); gl.uniform1i(u.uScene ?? null, scene);
  gl.uniform2f(u.uRange ?? null, hmax, vmax); gl.uniform2f(u.uRes ?? null, canvas.width, canvas.height);
  ["uA", "uB", "uGround", "uLight", "uMat", "uNoise", "uMirror"].forEach((n, i) => gl.uniform1i(u[n] ?? null, i));
  return u;
}
function bindTextures(withMirror) {
  [texA, texB, ground, light, material, noiseTex, withMirror ? mirror.tex : null].forEach((t, i) => {
    gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
}
function draw() {
  resize();
  if (!N || !tB) return;
  const c = camera(), time = (performance.now() / 1000) % 3600;
  gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
  // 1. mirrored buildings, used as reflections in the water
  bindTextures(false);
  gl.bindFramebuffer(gl.FRAMEBUFFER, mirror.fb); gl.viewport(0, 0, mirror.w, mirror.h);
  gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (solids) { const u = use(P.solid, c, time); gl.uniform1i(u.uFlip, 1); gl.bindVertexArray(solids.vao); gl.drawArrays(gl.TRIANGLES, 0, solids.count); }
  // 2. the scene
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); bindTextures(true);
  let u = use(P.sky, c, time);
  gl.uniform3fv(u.uR, c.right); gl.uniform3fv(u.uU, c.up); gl.uniform3fv(u.uD, c.dir); gl.uniform2f(u.uF, c.asp / c.f, 1 / c.f);
  gl.depthMask(false); gl.bindVertexArray(quad.vao); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.depthMask(true);
  u = use(P.ground, c, time); gl.uniform1i(u.uWater, 0); gl.bindVertexArray(grid.vao); gl.drawElements(gl.TRIANGLES, grid.count, gl.UNSIGNED_INT, 0);
  if (solids) { u = use(P.solid, c, time); gl.uniform1i(u.uFlip, 0); gl.bindVertexArray(solids.vao); gl.drawArrays(gl.TRIANGLES, 0, solids.count); }
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  u = use(P.water, c, time); gl.uniform1i(u.uWater, 1); gl.bindVertexArray(grid.vao); gl.drawElements(gl.TRIANGLES, grid.count, gl.UNSIGNED_INT, 0);
  if (rain > 0) { use(P.rain, c, time); gl.depthMask(false); gl.bindVertexArray(rainMesh.vao); gl.drawArrays(gl.LINES, 0, rainMesh.count); gl.depthMask(true); }
}
function loop() { draw(); requestAnimationFrame(loop); }

// ---- mouse, buttons, sliders ---------------------------------------------
function pick(ev) {                   // first ground or water cell under the mouse
  const c = camera(), r = canvas.getBoundingClientRect();
  const sx = ((ev.clientX - r.left) / r.width * 2 - 1) * c.asp / c.f, sy = (1 - (ev.clientY - r.top) / r.height * 2) / c.f;
  const d = norm([0, 1, 2].map(i => c.right[i] * sx + c.up[i] * sy - c.dir[i]));
  for (let t = 1; t < 1500; t += .4) {
    const x = Math.floor(c.eye[0] + d[0] * t), y = c.eye[1] + d[1] * t, z = Math.floor(c.eye[2] + d[2] * t);
    if (x < 0 || z < 0 || x >= N || z >= N) continue;
    const k = z * N + x; if (y < bed[k] + Math.max(topH[k], depth ? depth[k] : 0, 0)) return [x, z];
  }
  return null;
}
let drag = null, lastPour = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("pointerdown", e => {
  if (!N) return;
  canvas.setPointerCapture(e.pointerId);
  drag = { turn: e.button === 2 || e.shiftKey, button: e.button, x: e.clientX, y: e.clientY, moved: 0 };
  if (e.button === 1) { e.preventDefault(); const p = pick(e); if (p) send(`unblock ${p[0]} ${p[1]}`); drag = null; }
  else if (!drag.turn) pourAt(e);
});
canvas.addEventListener("pointermove", e => {
  if (!drag) return;
  if (!drag.turn) return pourAt(e);
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.moved += Math.abs(dx) + Math.abs(dy); drag.x = e.clientX; drag.y = e.clientY;
  cam.yaw -= dx * .006; cam.pitch = clamp(cam.pitch + dy * .005, .08, 1.5);
});
canvas.addEventListener("pointerup", e => {
  if (drag && drag.button === 2 && drag.moved < 5) { const p = pick(e); if (p) send(`block ${p[0]} ${p[1]}`); }
  drag = null;
});
canvas.addEventListener("wheel", e => { e.preventDefault(); cam.dist = clamp(cam.dist * Math.exp(e.deltaY * .001), 15, 700); }, { passive: false });
function pourAt(e) {
  const now = performance.now(); if (now - lastPour < 60) return; lastPour = now;
  const p = pick(e); if (p) send(`add ${p[0]} ${p[1]} ${pour}`);
}
$("scenes").onclick = e => { if (e.target.dataset.v) send("scene " + e.target.dataset.v); };
$("modes").onclick = e => { if (!e.target.dataset.v) return; mode = +e.target.dataset.v;
  document.querySelectorAll("#modes button").forEach(b => b.classList.toggle("on", b === e.target)); };
$("pause").onclick = () => { paused = !paused; send(paused ? "pause" : "resume"); $("pause").textContent = paused ? "Resume" : "Pause"; };
$("reset").onclick = () => send("reset");
$("gate").onclick = () => send("gate");
$("quit").onclick = () => send("quit");
const UNIT = { rain: v => (v * 3.6e6).toFixed(0) + " mm/h", inflow: v => v.toFixed(1) + " ×", visc: v => v.toFixed(2), speed: v => v.toFixed(2) + " ×", pour: v => v.toFixed(1) + " m" };
document.querySelectorAll("#sliders input").forEach(s => {
  const show = () => { s.nextElementSibling.textContent = UNIT[s.dataset.c](+s.value); };
  show();
  s.oninput = () => { show(); const v = +s.value;
    if (s.dataset.c === "rain") rain = v;
    if (s.dataset.c === "pour") pour = v; else send(`${s.dataset.c} ${v}`); };
});
pollState(); pollLog(); loop();
