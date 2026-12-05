// Gate, Ensemble, Feathering, Hintergrund-Blur und Compositing als WebGL2-Shader.
// Entspricht segmenter.py, compositing.py und pipeline._strong_blur der Python-App.
//
// Konvention: In allen Texturen und Zwischenpuffern ist Speicherzeile 0 die obere Bildzeile
// (wie bei NumPy). Erst beim Zeichnen auf den Bildschirm wird gespiegelt bzw. gekippt.

import { PY, cvSigma } from "./config.js";

export const VIEWS = { result: 0, depth: 1, mask: 2, alpha: 3 };

const VS = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

// segmenter.combine_masks, depth_to_mask, gate_by_depth
const FS_MASK = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_seg, u_rvm, u_depth;
uniform float u_wOwn, u_wRvm, u_threshold, u_softness;
out vec4 o;
void main() {
  float seg = texture(u_seg, v_uv).r;
  float rvm = texture(u_rvm, v_uv).r;
  float depth = texture(u_depth, v_uv).r;
  float person = (u_wOwn * seg + u_wRvm * rvm) / max(u_wOwn + u_wRvm, 1e-6);
  float near = 1.0 / (1.0 + exp(-(depth - u_threshold) / u_softness));
  o = vec4(person * near, person, near, 1.0);
}`;

// Ein Durchgang eines separierbaren Gauß-Filters (cv2.GaussianBlur = horizontal + vertikal).
const FS_BLUR = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_step;
uniform float u_sigma;
uniform int u_radius;
out vec4 o;
void main() {
  vec4 acc = vec4(0.0);
  float wsum = 0.0;
  for (int i = -u_radius; i <= u_radius; i++) {
    float w = exp(-0.5 * float(i * i) / (u_sigma * u_sigma));
    acc += w * texture(u_tex, v_uv + float(i) * u_step);
    wsum += w;
  }
  o = acc / wsum;
}`;

// Verkleinern über die Mipmap-Stufen des Kamerabilds.
const FS_DOWN = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_lod;
out vec4 o;
void main() { o = textureLod(u_tex, v_uv, u_lod); }`;

// compositing.composite und die Ansichten der App (h = Tiefe, m = Maske) plus Alpha.
// u_bgMode 1: statt des unscharfen Hintergrunds ein Bild (füllt wie object-fit: cover, wird nicht
// gespiegelt, damit Schrift darin lesbar bleibt).
const FS_OUT = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_frame, u_bg, u_alpha, u_depth, u_seg, u_bgImage;
uniform int u_view, u_bgMode;
uniform bool u_mirror;
uniform vec2 u_bgScale;
out vec4 o;

// INFERNO-Farbskala (matplotlib bzw. cv2.COLORMAP_INFERNO), Polynom-Näherung
vec3 inferno(float t) {
  const vec3 c0 = vec3(0.0002189403691192265, 0.001651004631001012, -0.01948089843709184);
  const vec3 c1 = vec3(0.1065134194856116, 0.5639564367884091, 3.932712388889277);
  const vec3 c2 = vec3(11.60249308247187, -3.972853965665698, -15.9423941062914);
  const vec3 c3 = vec3(-41.70399613139459, 17.43639888205313, 44.35414519872813);
  const vec3 c4 = vec3(77.162935699427, -33.40235894210092, -81.80730925738993);
  const vec3 c5 = vec3(-71.31942824499214, 32.62606426397723, 73.20951985803202);
  const vec3 c6 = vec3(25.13112622477341, -12.24266895238567, -23.07032500287172);
  return c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
}

void main() {
  vec2 uv = vec2(u_mirror ? 1.0 - v_uv.x : v_uv.x, 1.0 - v_uv.y);
  vec2 screen = vec2(v_uv.x, 1.0 - v_uv.y);
  vec3 frame = textureLod(u_frame, uv, 0.0).rgb;
  float alpha = texture(u_alpha, uv).r;
  vec3 col;
  if (u_view == 0) {
    vec3 back = u_bgMode == 1
      ? texture(u_bgImage, (screen - 0.5) * u_bgScale + 0.5).rgb
      : texture(u_bg, uv).rgb;
    col = alpha * frame + (1.0 - alpha) * back;
  } else if (u_view == 1) {
    col = clamp(inferno(clamp(texture(u_depth, uv).r, 0.0, 1.0)), 0.0, 1.0);
  } else if (u_view == 2) {
    float m = 0.6 * texture(u_seg, uv).r;
    col = frame * (1.0 - m) + vec3(40.0, 205.0, 95.0) / 255.0 * m;
  } else {
    col = vec3(alpha);
  }
  o = vec4(col, 1.0);
}`;

function compile(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error("Shader-Fehler: " + gl.getShaderInfoLog(sh));
  }
  return sh;
}

function program(gl, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, VS));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(p, 0, "a_pos");
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error("Shader-Fehler: " + gl.getProgramInfoLog(p));
  }
  const uniforms = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const name = gl.getActiveUniform(p, i).name;
    uniforms[name] = gl.getUniformLocation(p, name);
  }
  return { p, u: uniforms };
}

export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error("WebGL2 fehlt");
    this.gl = gl;
    this.canvas = canvas;
    this.progMask = program(gl, FS_MASK);
    this.progBlur = program(gl, FS_BLUR);
    this.progDown = program(gl, FS_DOWN);
    this.progOut = program(gl, FS_OUT);

    // Ein Dreieck, das den ganzen Bildschirm abdeckt
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    this.frameTex = this._tex(true);
    // Bis die ersten Ergebnisse da sind: keine Person, aber alles "nah". So bleibt die Person
    // scharf, sobald Matting und Segmentierung da sind, auch wenn die Tiefe noch rechnet.
    this.segTex = this._tex();
    this.rvmTex = this._tex();
    this.depthTex = this._tex();
    this.uploadMask(this.segTex, new Uint8Array([0]), 1, 1);
    this.uploadMask(this.rvmTex, new Uint8Array([0]), 1, 1);
    this.uploadMask(this.depthTex, new Uint8Array([255]), 1, 1);
    // Hintergrundbild (statt Unschärfe), mit Mipmaps, weil große Fotos stark verkleinert werden
    this.bgImageTex = this._tex(true);
    this.uploadBackground(new ImageData(new Uint8ClampedArray([16, 19, 24, 255]), 1, 1));
    this.width = 0;
    this.height = 0;
  }

  /** Hintergrundbild setzen (Canvas, ImageBitmap, ImageData, Bild). */
  uploadBackground(source) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.bgImageTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.generateMipmap(gl.TEXTURE_2D);
    this.bgAspect = source.width / source.height;
  }

  _tex(mipmaps = false) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  _target(w, h, format) {
    const gl = this.gl;
    const tex = this._tex();
    const internal = format === "r" ? gl.R8 : gl.RGBA8;
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format === "r" ? gl.RED : gl.RGBA, gl.UNSIGNED_BYTE, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo, w, h };
  }

  _dispose(t) {
    if (!t) return;
    this.gl.deleteTexture(t.tex);
    this.gl.deleteFramebuffer(t.fbo);
  }

  /** Zwischenpuffer für eine Arbeitsauflösung w × h anlegen. */
  resize(w, h) {
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;
    for (const t of [this.maskA, this.maskB, this.maskC, this.bgA, this.bgB]) this._dispose(t);
    this.maskA = this._target(w, h, "rgba"); // Person × Nah, Person, Nah
    this.maskB = this._target(w, h, "rgba");
    this.maskC = this._target(w, h, "rgba"); // Alpha nach dem Feathering
    // Hintergrund: wie die App um Faktor 8 bezogen auf 1280 × 720 verkleinern, also immer
    // auf 1/8 der Python-Auflösung (bei 16:9: 160 × 90 Pixel).
    this.bgScale = (PY.blurDownscale * Math.max(w, h)) / PY.refLongSide;
    const bw = Math.max(1, Math.round(w / this.bgScale));
    const bh = Math.max(1, Math.round(h / this.bgScale));
    this.bgA = this._target(bw, bh, "rgba");
    this.bgB = this._target(bw, bh, "rgba");
  }

  uploadFrame(source) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.frameTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.generateMipmap(gl.TEXTURE_2D);
  }

  uploadMask(tex, data, w, h) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, data);
  }

  _bind(prog, textures) {
    const gl = this.gl;
    gl.useProgram(prog.p);
    let unit = 0;
    for (const [name, tex] of Object.entries(textures)) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1i(prog.u[name], unit++);
    }
  }

  _draw(target) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null);
    gl.viewport(0, 0, target ? target.w : this.width, target ? target.h : this.height);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _blur(src, tmp, dst, ksize, scale) {
    // cv2.GaussianBlur(ksize): Sigma und Radius gelten in Pixeln der Python-Auflösung und
    // werden mit `scale` auf diese Puffergröße umgerechnet.
    const gl = this.gl;
    const radius = Math.min(32, Math.round(((ksize - 1) / 2) * scale));
    const sigma = cvSigma(ksize) * scale;
    this._bind(this.progBlur, { u_tex: src.tex });
    gl.uniform1f(this.progBlur.u.u_sigma, Math.max(sigma, 1e-3));
    gl.uniform1i(this.progBlur.u.u_radius, ksize > 1 ? radius : 0);
    gl.uniform2f(this.progBlur.u.u_step, 1 / src.w, 0);
    this._draw(tmp);
    this._bind(this.progBlur, { u_tex: tmp.tex });
    gl.uniform2f(this.progBlur.u.u_step, 0, 1 / src.h);
    this._draw(dst);
  }

  /**
   * Ein Bild berechnen und anzeigen.
   * p: { wRvm, threshold, feather (px bei 720p), blurKernel, view, mirror, bgMode (0 Unschärfe, 1 Bild) }
   */
  render(p) {
    const gl = this.gl;
    if (!this.width) return;

    // 1. Ensemble, Nah-Gate, Gating
    this._bind(this.progMask, { u_seg: this.segTex, u_rvm: this.rvmTex, u_depth: this.depthTex });
    gl.uniform1f(this.progMask.u.u_wOwn, 1 - p.wRvm);
    gl.uniform1f(this.progMask.u.u_wRvm, p.wRvm);
    gl.uniform1f(this.progMask.u.u_threshold, p.threshold);
    gl.uniform1f(this.progMask.u.u_softness, PY.depthSoftness);
    this._draw(this.maskA);

    // 2. Feathering: compositing.feather_mask, Kernel = feather auf ungerade gerundet
    const featherK = Math.max(Math.round(p.feather), 1) | 1;
    this._blur(this.maskA, this.maskB, this.maskC, featherK, Math.max(this.width, this.height) / PY.refLongSide);

    // 3. Hintergrund: verkleinern, Gauß mit kernel_size, beim Compositing bilinear vergrößern
    //    (mit Hintergrundbild nicht nötig)
    const bgMode = p.bgMode ?? 0;
    if (bgMode === 0) {
      this._bind(this.progDown, { u_tex: this.frameTex });
      gl.uniform1f(this.progDown.u.u_lod, Math.log2(this.bgScale));
      this._draw(this.bgA);
      this._blur(this.bgA, this.bgB, this.bgA, p.blurKernel, 1);
    }

    // 4. Compositing bzw. gewählte Ansicht
    this._bind(this.progOut, {
      u_frame: this.frameTex,
      u_bg: this.bgA.tex,
      u_alpha: this.maskC.tex,
      u_depth: this.depthTex,
      u_seg: this.segTex,
      u_bgImage: this.bgImageTex,
    });
    gl.uniform1i(this.progOut.u.u_view, p.view);
    gl.uniform1i(this.progOut.u.u_mirror, p.mirror ? 1 : 0);
    gl.uniform1i(this.progOut.u.u_bgMode, bgMode);
    // Bild füllt die Fläche wie object-fit: cover (Überstand wird mittig abgeschnitten)
    const canvasAspect = this.width / this.height;
    const scale = this.bgAspect > canvasAspect ? [canvasAspect / this.bgAspect, 1] : [1, this.bgAspect / canvasAspect];
    gl.uniform2f(this.progOut.u.u_bgScale, ...scale);
    this._draw(null);
  }
}
