"use strict";

// Thin, zero-dependency WebGL2 GPU rendering backend for blood-gltf-viewer.
// Parses BSVN v1/v2 (geometry/morphs/materials/samplers/textures) and BIBL v1 (SH9 + GGX cubemap)
// for GPU upload only; all parsing, decompression, IBL baking, animation, skinning,
// and node visibility math stay in pure Blood (`gltf_web_viewer.wasm`).

(function () {
  const BSVN_MAGIC = 0x4E565342; // "BSVN" LE
  const BSVN_VERSION_V1 = 1;
  const BSVN_VERSION = 2;
  const BIBL_MAGIC = 0x4C424942; // "BIBL" LE
  const BIBL_VERSION = 1;
  const BIBL_HEADER_BYTES = 16 + 27 * 4; // 124
  const MAX_PACK_ITEMS = 10000000;
  const MAX_IBL_FACE_SIZE = 512;
  const MAX_IBL_MIPS = 16;
  const JOINT_TEX_MATS_PER_ROW = 64;
  const JOINT_TEX_WIDTH = JOINT_TEX_MATS_PER_ROW * 4; // 256 RGBA32F texels/row
  const MORPH_TEX_WIDTH = 1024;
  const MAX_MORPH_TARGETS = 32;

  const GL_REPEAT = 10497;
  const GL_CLAMP_TO_EDGE = 33071;
  const GL_MIRRORED_REPEAT = 33648;

  const VERT_SRC = `#version 300 es
precision highp float;
precision highp int;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in vec4 a_tan;
layout(location = 3) in vec2 a_uv0;
layout(location = 4) in vec2 a_uv1;
layout(location = 5) in vec4 a_col;
layout(location = 6) in uvec4 a_joints;
layout(location = 7) in vec4 a_weights;

uniform mat4 u_vp;
uniform mat4 u_model;
uniform int u_isSkinned;
uniform int u_jointOffset;
uniform int u_jointCount;
uniform highp sampler2D u_jointTex;
uniform int u_morphCount;
uniform int u_morphVertCount;
uniform int u_morphHasNrm;
uniform int u_morphHasTan;
uniform float u_morphWeights[${MAX_MORPH_TARGETS}];
uniform highp sampler2D u_morphTex;

out vec3 v_worldPos;
out vec3 v_normal;
out vec4 v_tangent;
out vec2 v_uv0;
out vec2 v_uv1;
out vec4 v_color;

mat3 inverseTranspose3(mat3 m) {
  float a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
  float a10 = m[1][0], a11 = m[1][1], a12 = m[1][2];
  float a20 = m[2][0], a21 = m[2][1], a22 = m[2][2];

  float b01 = a22 * a11 - a12 * a21;
  float b11 = -a22 * a10 + a12 * a20;
  float b21 = a21 * a10 - a11 * a20;

  float det = a00 * b01 + a01 * b11 + a02 * b21;
  if (abs(det) < 1.0e-12 || isnan(det) || isinf(det)) {
    return m;
  }
  float invDet = 1.0 / det;
  // Transpose of inverse(m) = cofactor(m) / det
  return mat3(
    b01 * invDet,
    b11 * invDet,
    b21 * invDet,
    (-a22 * a01 + a02 * a21) * invDet,
    ( a22 * a00 - a02 * a20) * invDet,
    (-a21 * a00 + a01 * a20) * invDet,
    ( a12 * a01 - a02 * a11) * invDet,
    (-a12 * a00 + a02 * a10) * invDet,
    ( a11 * a00 - a01 * a10) * invDet
  );
}

mat4 fetchJointMat(uint j) {
  int idx = u_jointOffset + int(j);
  int x = (idx & ${JOINT_TEX_MATS_PER_ROW - 1}) * 4;
  int y = idx >> 6;
  return mat4(
    texelFetch(u_jointTex, ivec2(x + 0, y), 0),
    texelFetch(u_jointTex, ivec2(x + 1, y), 0),
    texelFetch(u_jointTex, ivec2(x + 2, y), 0),
    texelFetch(u_jointTex, ivec2(x + 3, y), 0)
  );
}

mat4 computeSkinMatrix(uvec4 joints, vec4 weights) {
  float validW = 0.0;
  uint jcount = uint(max(u_jointCount, 0));
  for (int k = 0; k < 4; ++k) {
    float wk = weights[k];
    if (!isnan(wk) && !isinf(wk) && wk > 0.0 && joints[k] < jcount) {
      validW += wk;
    }
  }
  if (!(validW > 1.0e-6)) {
    return mat4(1.0);
  }
  float invW = 1.0 / validW;
  mat4 sm = mat4(0.0);
  for (int k = 0; k < 4; ++k) {
    float wk = weights[k];
    if (!isnan(wk) && !isinf(wk) && wk > 0.0 && joints[k] < jcount) {
      sm += fetchJointMat(joints[k]) * (wk * invW);
    }
  }
  return sm;
}

vec3 fetchMorphDelta(int slot, int vid) {
  int idx = slot + vid;
  int x = idx & ${MORPH_TEX_WIDTH - 1};
  int y = idx >> 10;
  return texelFetch(u_morphTex, ivec2(x, y), 0).xyz;
}

void main() {
  vec3 localPos = a_pos;
  vec3 localNrm = a_nrm;
  vec3 localTan = a_tan.xyz;
  if (u_morphCount > 0 && u_morphVertCount > 0 && gl_VertexID < u_morphVertCount) {
    int slotStride = 1 + u_morphHasNrm + u_morphHasTan;
    for (int ti = 0; ti < ${MAX_MORPH_TARGETS}; ++ti) {
      if (ti >= u_morphCount) break;
      float w = u_morphWeights[ti];
      if (w == 0.0 || isnan(w) || isinf(w)) continue;
      int baseSlot = ti * slotStride * u_morphVertCount;
      localPos += fetchMorphDelta(baseSlot, gl_VertexID) * w;
      int nextOff = u_morphVertCount;
      if (u_morphHasNrm != 0) {
        localNrm += fetchMorphDelta(baseSlot + nextOff, gl_VertexID) * w;
        nextOff += u_morphVertCount;
      }
      if (u_morphHasTan != 0) {
        localTan += fetchMorphDelta(baseSlot + nextOff, gl_VertexID) * w;
      }
    }
  }
  vec4 wp4;
  vec3 wn;
  vec3 wt;
  if (u_isSkinned != 0 && u_jointCount > 0) {
    mat4 sm = computeSkinMatrix(a_joints, a_weights);
    wp4 = sm * vec4(localPos, 1.0);
    mat3 sm3 = mat3(sm);
    wn = inverseTranspose3(sm3) * localNrm;
    wt = sm3 * localTan;
  } else {
    wp4 = u_model * vec4(localPos, 1.0);
    mat3 m3 = mat3(u_model);
    wn = inverseTranspose3(m3) * localNrm;
    wt = m3 * localTan;
  }
  v_worldPos = wp4.xyz;
  v_normal = wn;
  v_tangent = vec4(wt, a_tan.w);
  v_uv0 = a_uv0;
  v_uv1 = a_uv1;
  v_color = a_col;
  gl_Position = u_vp * wp4;
}
`;

  const FRAG_SRC = `#version 300 es
precision highp float;
precision highp int;

in vec3 v_worldPos;
in vec3 v_normal;
in vec4 v_tangent;
in vec2 v_uv0;
in vec2 v_uv1;
in vec4 v_color;

uniform vec3 u_eye;
uniform int u_unlitMode;
uniform vec3 u_keyLightDir;
uniform float u_ambientStrength;

uniform vec4 u_baseColorFactor;
uniform float u_metallicFactor;
uniform float u_roughnessFactor;
uniform vec3 u_emissiveFactor;
uniform int u_alphaMode;
uniform float u_alphaCutoff;
uniform int u_matUnlit;
uniform int u_hasTangent;
uniform int u_flipWinding;

uniform sampler2D u_bcTex;
uniform int u_hasBcTex;
uniform int u_bcTexCoord;
uniform mat3 u_bcTransform;

uniform sampler2D u_mrTex;
uniform int u_hasMrTex;
uniform int u_mrTexCoord;
uniform mat3 u_mrTransform;

uniform sampler2D u_nrmTex;
uniform int u_hasNrmTex;
uniform int u_nrmTexCoord;
uniform mat3 u_nrmTransform;
uniform float u_nrmScale;

uniform sampler2D u_occTex;
uniform int u_hasOccTex;
uniform int u_occTexCoord;
uniform mat3 u_occTransform;
uniform float u_occStrength;

uniform sampler2D u_emTex;
uniform int u_hasEmTex;
uniform int u_emTexCoord;
uniform mat3 u_emTransform;

uniform int u_hasIbl;
uniform int u_studioLightsWithIbl;
uniform float u_iblIntensity;
uniform int u_iblMipCount;
uniform vec3 u_sh9[9];
uniform samplerCube u_iblCube;
uniform int u_linearOut;

out vec4 fragColor;

const float PI = 3.14159265358979323846;
const float INV_PI = 0.31830988618379067154;

vec3 safeClamp01(vec3 cIn) {
  vec3 r = clamp(cIn, 0.0, 1.0);
  r.x = isnan(cIn.x) ? 0.0 : (isinf(cIn.x) ? (cIn.x > 0.0 ? 1.0 : 0.0) : r.x);
  r.y = isnan(cIn.y) ? 0.0 : (isinf(cIn.y) ? (cIn.y > 0.0 ? 1.0 : 0.0) : r.y);
  r.z = isnan(cIn.z) ? 0.0 : (isinf(cIn.z) ? (cIn.z > 0.0 ? 1.0 : 0.0) : r.z);
  return r;
}

vec3 srgbToLinear(vec3 cIn) {
  vec3 c = safeClamp01(cIn);
  vec3 lo = c / 12.92;
  vec3 hi = pow(max((c + 0.055) / 1.055, vec3(1.0e-6)), vec3(2.4));
  return mix(hi, lo, step(c, vec3(0.04045)));
}

vec3 linearToSrgb(vec3 cIn) {
  vec3 c = safeClamp01(cIn);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, vec3(1.0e-6)), vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, step(c, vec3(0.0031308)));
}

vec3 outputColor(vec3 linearC) {
  vec3 safeC = safeClamp01(linearC);
  return u_linearOut != 0 ? safeC : linearToSrgb(safeC);
}

vec3 acesTonemap(vec3 xIn) {
  vec3 x = clamp(xIn, 0.0, 65504.0);
  vec3 num = x * (2.51 * x + 0.03);
  vec3 den = x * (2.43 * x + 0.59) + 0.14;
  vec3 res = clamp(num / den, 0.0, 1.0);
  // Guard NaN/Inf
  res.x = (isnan(xIn.x) || xIn.x <= 0.0) ? 0.0 : (isinf(xIn.x) ? 1.0 : res.x);
  res.y = (isnan(xIn.y) || xIn.y <= 0.0) ? 0.0 : (isinf(xIn.y) ? 1.0 : res.y);
  res.z = (isnan(xIn.z) || xIn.z <= 0.0) ? 0.0 : (isinf(xIn.z) ? 1.0 : res.z);
  return res;
}

vec2 resolveUv(int texCoord, mat3 xform) {
  vec2 raw = (texCoord == 1) ? v_uv1 : v_uv0;
  return (xform * vec3(raw, 1.0)).xy;
}

vec3 evalSh9(vec3 nIn) {
  float nl = length(nIn);
  vec3 n = (nl > 1.0e-6 && !isnan(nl) && !isinf(nl)) ? (nIn / nl) : vec3(0.0, 1.0, 0.0);
  vec3 c = u_sh9[0]
         + u_sh9[1] * n.y
         + u_sh9[2] * n.z
         + u_sh9[3] * n.x
         + u_sh9[4] * (n.x * n.y)
         + u_sh9[5] * (n.y * n.z)
         + u_sh9[6] * (3.0 * n.z * n.z - 1.0)
         + u_sh9[7] * (n.x * n.z)
         + u_sh9[8] * (n.x * n.x - n.y * n.y);
  return max(c, vec3(0.0));
}

vec3 envBrdfApprox(vec3 f0, float roughness, float nDotV) {
  float r = clamp(roughness, 0.0, 1.0);
  float nv = clamp(nDotV, 0.0, 1.0);
  vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  vec4 c1 = vec4( 1.0,  0.0425,  1.04, -0.04);
  vec4 rv = r * c0 + c1;
  float a004 = min(rv.x * rv.x, exp2(-9.28 * nv)) * rv.x + rv.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + rv.zw;
  return max(f0 * ab.x + ab.y, vec3(0.0));
}

void main() {
  // Compute screen-space derivatives BEFORE any discard (uniform branch only)
  // so cotangent frame gradients stay well-defined across 2x2 helper quads.
  vec2 nrmUv = vec2(0.0);
  vec3 dpdx = vec3(0.0);
  vec3 dpdy = vec3(0.0);
  vec2 duvdx = vec2(0.0);
  vec2 duvdy = vec2(0.0);
  if (u_hasNrmTex != 0) {
    nrmUv = resolveUv(u_nrmTexCoord, u_nrmTransform);
    if (u_hasTangent == 0) {
      dpdx = dFdx(v_worldPos);
      dpdy = dFdy(v_worldPos);
      duvdx = dFdx(nrmUv);
      duvdy = dFdy(nrmUv);
    }
  }

  vec3 baseColor = u_baseColorFactor.rgb * v_color.rgb;
  float alpha = u_baseColorFactor.a * v_color.a;
  if (u_hasBcTex != 0) {
    vec4 s = texture(u_bcTex, resolveUv(u_bcTexCoord, u_bcTransform));
    baseColor *= srgbToLinear(s.rgb);
    alpha *= s.a;
  }

  if (u_alphaMode == 1) {
    if (isnan(alpha) || alpha < u_alphaCutoff) discard;
    alpha = 1.0;
  } else if (u_alphaMode == 0) {
    alpha = 1.0;
  } else {
    if (isnan(alpha) || alpha <= 0.002) discard;
  }

  if (u_unlitMode != 0 || u_matUnlit != 0) {
    float safeA = isnan(alpha) ? 0.0 : clamp(alpha, 0.0, 1.0);
    fragColor = vec4(outputColor(baseColor), safeA);
    return;
  }

  float nl = length(v_normal);
  vec3 n = (nl > 1.0e-6 && !isnan(nl) && !isinf(nl)) ? (v_normal / nl) : vec3(0.0, 1.0, 0.0);
  if (!gl_FrontFacing) n = -n;

  if (u_hasNrmTex != 0) {
    vec3 ns = texture(u_nrmTex, nrmUv).rgb;
    vec3 tn = vec3((ns.x * 2.0 - 1.0) * u_nrmScale, (ns.y * 2.0 - 1.0) * u_nrmScale, ns.z * 2.0 - 1.0);
    vec3 tVec = vec3(0.0);
    float signH = 1.0;
    if (u_hasTangent != 0) {
      vec3 ortho = v_tangent.xyz - n * dot(n, v_tangent.xyz);
      float tl = length(ortho);
      if (tl > 1.0e-6) {
        tVec = ortho / tl;
      }
      signH = (v_tangent.w < 0.0) ? -1.0 : 1.0;
      if (u_flipWinding != 0) signH = -signH;
    } else {
      float det = duvdx.x * duvdy.y - duvdx.y * duvdy.x;
      if (abs(det) > 1.0e-10) {
        float invDet = 1.0 / det;
        vec3 rawT = dpdx * (duvdy.y * invDet) - dpdy * (duvdx.y * invDet);
        vec3 rawB = dpdy * (duvdx.x * invDet) - dpdx * (duvdy.x * invDet);
        vec3 ortho = rawT - n * dot(n, rawT);
        float tl = length(ortho);
        if (tl > 1.0e-6) {
          tVec = ortho / tl;
          if (dot(cross(n, tVec), rawB) < 0.0) {
            signH = -1.0;
          }
        }
      }
    }
    if (dot(tVec, tVec) > 0.5) {
      vec3 bVec = cross(n, tVec) * signH;
      float bl = length(bVec);
      if (bl > 1.0e-6) {
        bVec /= bl;
        vec3 mapped = tVec * tn.x + bVec * tn.y + n * tn.z;
        float ml = length(mapped);
        if (ml > 1.0e-6) n = mapped / ml;
      }
    }
  }

  float metallic = u_metallicFactor;
  float roughness = u_roughnessFactor;
  if (u_hasMrTex != 0) {
    vec4 mr = texture(u_mrTex, resolveUv(u_mrTexCoord, u_mrTransform));
    roughness *= mr.g;
    metallic *= mr.b;
  }
  metallic = clamp(metallic, 0.0, 1.0);
  roughness = clamp(roughness, 0.04, 1.0);

  float ao = 1.0;
  if (u_hasOccTex != 0) {
    float occ = texture(u_occTex, resolveUv(u_occTexCoord, u_occTransform)).r;
    ao = clamp(1.0 + u_occStrength * (occ - 1.0), 0.0, 1.0);
  }

  vec3 toEye = u_eye - v_worldPos;
  float vl = length(toEye);
  vec3 v = (vl > 1.0e-6) ? (toEye / vl) : vec3(0.0, 0.0, 1.0);
  float nDotV = max(dot(n, v), 0.001);
  vec3 f0 = mix(vec3(0.04), baseColor, metallic);
  vec3 diff = baseColor * (1.0 - metallic);

  float aRough = roughness * roughness;
  float a2 = aRough * aRough;
  float kG = ((roughness + 1.0) * (roughness + 1.0)) * 0.125;

  vec3 l1 = normalize(u_keyLightDir);
  vec3 l2 = normalize(vec3(-0.55, 0.25, -0.65));
  vec3 col = vec3(0.0);

  if (u_hasIbl == 0 || u_studioLightsWithIbl != 0) {
    for (int li = 0; li < 2; ++li) {
      vec3 l = (li == 0) ? l1 : l2;
      vec3 rad = (li == 0) ? vec3(2.6, 2.55, 2.45) : vec3(0.85, 0.90, 1.05);
      float nDotL = max(dot(n, l), 0.0);
      if (nDotL > 0.0) {
        vec3 hv = v + l;
        float hl = length(hv);
        vec3 h = (hl > 1.0e-6) ? (hv / hl) : n;
        float nDotH = max(dot(n, h), 0.0);
        float vDotH = max(dot(v, h), 0.0);
        float denom = nDotH * nDotH * (a2 - 1.0) + 1.0;
        float dGgx = a2 / max(PI * denom * denom, 1.0e-6);
        float gv = nDotV / (nDotV * (1.0 - kG) + kG);
        float gl = nDotL / (nDotL * (1.0 - kG) + kG);
        float gTerm = gv * gl;
        float om = 1.0 - vDotH;
        float fres = om * om * om * om * om;
        vec3 f = f0 + (1.0 - f0) * fres;
        float specScale = (dGgx * gTerm) / max(4.0 * nDotV * nDotL, 0.001);
        vec3 kd = (1.0 - f) * diff * INV_PI;
        col += (kd + f * specScale) * rad * nDotL;
      }
    }
  }

  vec3 rDir = reflect(-v, n);
  if (u_hasIbl != 0) {
    vec3 shIrr = evalSh9(n);
    float maxLod = float(max(u_iblMipCount - 1, 0));
    vec3 pref = textureLod(u_iblCube, rDir, clamp(roughness, 0.0, 1.0) * maxLod).rgb;
    vec3 envBrdf = envBrdfApprox(f0, roughness, nDotV);
    float iblS = ao * u_iblIntensity;
    col += (diff * shIrr + pref * envBrdf) * iblS;
  } else {
    float hemi = n.y * 0.5 + 0.5;
    vec3 amb = vec3(0.14 + 0.36 * hemi, 0.13 + 0.38 * hemi, 0.12 + 0.44 * hemi) * u_ambientStrength * ao;
    float rHemi = clamp(rDir.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 envC = vec3(0.16 + 0.55 * rHemi, 0.16 + 0.58 * rHemi, 0.18 + 0.66 * rHemi)
              * u_ambientStrength * ao * (1.0 - roughness * 0.6);
    float mv1 = 1.0 - nDotV;
    float fresV = mv1 * mv1 * mv1 * mv1 * mv1;
    vec3 fv = f0 + (max(vec3(1.0 - roughness), f0) - f0) * fresV;
    col += diff * amb + envC * fv;
  }

  vec3 em = u_emissiveFactor;
  if (u_hasEmTex != 0) {
    em *= srgbToLinear(texture(u_emTex, resolveUv(u_emTexCoord, u_emTransform)).rgb);
  }
  col += em;

  float safeA = isnan(alpha) ? 0.0 : clamp(alpha, 0.0, 1.0);
  fragColor = vec4(outputColor(acesTonemap(col)), safeA);
}
`;

  const RESOLVE_VERT_SRC = `#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  v_uv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

  const RESOLVE_FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_src;
out vec4 fragColor;

vec3 linearToSrgb(vec3 cIn) {
  vec3 c = clamp(cIn, 0.0, 1.0);
  c.x = isnan(cIn.x) ? 0.0 : (isinf(cIn.x) ? (cIn.x > 0.0 ? 1.0 : 0.0) : c.x);
  c.y = isnan(cIn.y) ? 0.0 : (isinf(cIn.y) ? (cIn.y > 0.0 ? 1.0 : 0.0) : c.y);
  c.z = isnan(cIn.z) ? 0.0 : (isinf(cIn.z) ? (cIn.z > 0.0 ? 1.0 : 0.0) : c.z);
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, vec3(1.0e-6)), vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, step(c, vec3(0.0031308)));
}

void main() {
  vec4 s = texture(u_src, v_uv);
  fragColor = vec4(linearToSrgb(s.rgb), 1.0);
}
`;

  const IDENTITY_MAT3 = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  // Exact sRGB->linear values of [24/255, 26/255, 32/255] so resolve yields [24, 26, 32]
  const BG_LINEAR_R = 0.0091340587;
  const BG_LINEAR_G = 0.0103298230;
  const BG_LINEAR_B = 0.0144438436;

  // IEEE-754 float32 -> float16 (clamped to non-negative HDR range [0, 65504])
  const f32Tmp = new Float32Array(1);
  const u32Tmp = new Uint32Array(f32Tmp.buffer);
  function f32ToF16NonNeg(val) {
    if (!Number.isFinite(val) || val <= 0) return 0;
    const x = Math.min(val, 65504.0);
    f32Tmp[0] = x;
    const bits = u32Tmp[0];
    const exp = ((bits >>> 23) & 0xFF) - 127 + 15;
    const mant = bits & 0x7FFFFF;
    if (exp <= 0) {
      if (exp < -10) return 0;
      const m = (mant | 0x800000) >>> (1 - exp);
      return (m + 0x1000) >>> 13;
    }
    if (exp >= 31) return 0x7BFF; // max finite half
    return Math.min(0x7BFF, (exp << 10) + ((mant + 0x1000) >>> 13));
  }

  function makeReader(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let pos = 0;
    const len = bytes.byteLength;
    function need(n) {
      if (n < 0 || pos > len || n > len - pos) {
        throw new Error("BSVN truncated");
      }
    }
    function u8() { need(1); return bytes[pos++]; }
    function bool() {
      const v = u8();
      if (v > 1) throw new Error("BSVN invalid bool tag");
      return v === 1;
    }
    function u32() { need(4); const v = dv.getUint32(pos, true); pos += 4; return v; }
    function u64() {
      need(8);
      const lo = dv.getUint32(pos, true);
      const hi = dv.getUint32(pos + 4, true);
      pos += 8;
      if (hi > 0x1FFFFF) throw new Error("BSVN u64 exceeds safe integer");
      return hi * 4294967296 + lo;
    }
    function u64OrSentinel() {
      need(8);
      const lo = dv.getUint32(pos, true);
      const hi = dv.getUint32(pos + 4, true);
      pos += 8;
      if (hi > 0x1FFFFF) return Infinity;
      return hi * 4294967296 + lo;
    }
    function f32() { need(4); const v = dv.getFloat32(pos, true); pos += 4; return v; }
    function optU64() { return bool() ? u64OrSentinel() : null; }
    function count(elemBytes) {
      const n = u64();
      if (n > MAX_PACK_ITEMS) throw new Error("BSVN count exceeds limit");
      const rem = len - pos;
      if (elemBytes > 0 && n > Math.floor(rem / elemBytes)) {
        throw new Error("BSVN count exceeds remaining bytes");
      }
      return n;
    }
    function skip(nBytes) { need(nBytes); pos += nBytes; }
    function copyF32(n) {
      const byteLen = n * 4;
      need(byteLen);
      const sliced = bytes.slice(pos, pos + byteLen);
      pos += byteLen;
      return new Float32Array(sliced.buffer);
    }
    function copyU16(n) {
      const byteLen = n * 2;
      need(byteLen);
      const sliced = bytes.slice(pos, pos + byteLen);
      pos += byteLen;
      return new Uint16Array(sliced.buffer);
    }
    function copyU32(n) {
      const byteLen = n * 4;
      need(byteLen);
      const sliced = bytes.slice(pos, pos + byteLen);
      pos += byteLen;
      return new Uint32Array(sliced.buffer);
    }
    function texRef() {
      if (!bool()) return null;
      const index = u64OrSentinel();
      const texCoord = u64OrSentinel();
      const scale = f32();
      let transform = null;
      if (bool()) {
        transform = copyF32(9);
      }
      return { index, texCoord, scale, transform };
    }
    function sliceSub(nBytes) {
      need(nBytes);
      const out = bytes.subarray(pos, pos + nBytes);
      pos += nBytes;
      return out;
    }
    return {
      u8, bool, u32, u64, u64OrSentinel, f32, optU64, count, skip, copyF32, copyU16, copyU32, texRef, sliceSub,
      get pos() { return pos; },
      get len() { return len; },
    };
  }

  function checkedRgbaFits(w, h, avail) {
    if (w === 0 || h === 0) return false;
    return Math.floor(Math.floor(avail / 4) / w) >= h;
  }

  function parseBsvn(bytes) {
    const r = makeReader(bytes);
    if (r.u32() !== BSVN_MAGIC) throw new Error("invalid BSVN magic");
    const ver = r.u32();
    if (ver !== BSVN_VERSION_V1 && ver !== BSVN_VERSION) throw new Error("unsupported BSVN version");
    const isV2 = ver >= BSVN_VERSION;
    r.bool(); // has_bounds
    r.skip(24); // bounds_lo + bounds_hi
    r.skip(24); // tri_count + tex_decoded + tex_skipped
    const animDuration = r.f32();

    const nr = r.count(8);
    r.skip(nr * 8);

    const nn = r.count(isV2 ? 60 : 52);
    const nodes = new Array(nn);
    for (let i = 0; i < nn; i++) {
      const mesh = r.optU64();
      const skin = r.optU64();
      const visible = r.bool();
      const nc = r.count(8);
      r.skip(nc * 8);
      r.skip(12 + 16 + 12); // T + R + S
      if (r.bool()) r.skip(64); // matrix
      const nodeWeights = isV2 ? r.copyF32(r.count(4)) : new Float32Array(0);
      nodes[i] = { mesh, skin, visible, weights: nodeWeights };
    }

    const nm = r.count(isV2 ? 16 : 8);
    const meshes = new Array(nm);
    const meshWeights = new Array(nm);
    for (let mi = 0; mi < nm; mi++) {
      meshWeights[mi] = isV2 ? r.copyF32(r.count(4)) : new Float32Array(0);
      const np = r.count(isV2 ? 81 : 73);
      const prims = new Array(np);
      for (let pi = 0; pi < np; pi++) {
        const material = r.optU64();
        const npos = r.count(12);
        const positions = r.copyF32(npos * 3);
        const nnorm = r.count(12);
        const normals = r.copyF32(nnorm * 3);
        const ntan = r.count(16);
        const tangents = r.copyF32(ntan * 4);
        const nuv0 = r.count(8);
        const uv0 = r.copyF32(nuv0 * 2);
        const nuv1 = r.count(8);
        const uv1 = r.copyF32(nuv1 * 2);
        const ncol = r.count(16);
        const colors = r.copyF32(ncol * 4);
        const njnt = r.count(8);
        const joints = r.copyU16(njnt * 4);
        const nwgt = r.count(16);
        const weights = r.copyF32(nwgt * 4);
        const nidx = r.count(4);
        const indices = r.copyU32(nidx);
        const morphTargets = [];
        if (isV2) {
          const nmt = r.count(24);
          for (let ti = 0; ti < nmt; ti++) {
            const npd = r.count(12);
            const posDeltas = r.copyF32(npd * 3);
            const nnd = r.count(12);
            const nrmDeltas = r.copyF32(nnd * 3);
            const ntd = r.count(12);
            const tanDeltas = r.copyF32(ntd * 3);
            if ((npd > 0 && npd !== npos) || (nnd > 0 && nnd !== npos) || (ntd > 0 && ntd !== npos)) {
              throw new Error("BSVN morph target delta length mismatch");
            }
            morphTargets.push({ posDeltas, nrmDeltas, tanDeltas });
          }
        }

        // Precompute local center for BLEND back-to-front draw sorting
        let loX = Infinity, loY = Infinity, loZ = Infinity;
        let hiX = -Infinity, hiY = -Infinity, hiZ = -Infinity;
        for (let k = 0; k < npos; k++) {
          const x = positions[k * 3];
          const y = positions[k * 3 + 1];
          const z = positions[k * 3 + 2];
          if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
            if (x < loX) loX = x; if (x > hiX) hiX = x;
            if (y < loY) loY = y; if (y > hiY) hiY = y;
            if (z < loZ) loZ = z; if (z > hiZ) hiZ = z;
          }
        }
        const center = Number.isFinite(loX)
          ? [(loX + hiX) * 0.5, (loY + hiY) * 0.5, (loZ + hiZ) * 0.5]
          : [0, 0, 0];

        prims[pi] = {
          material,
          npos,
          positions,
          normals,
          tangents,
          uv0,
          uv1,
          colors,
          joints,
          weights,
          indices,
          morphTargets,
          center,
        };
      }
      meshes[mi] = prims;
    }

    const nsk = r.count(16);
    const skins = new Array(nsk);
    let totalJoints = 0;
    for (let si = 0; si < nsk; si++) {
      const nj = r.count(8);
      r.skip(nj * 8);
      const ni = r.count(64);
      r.skip(ni * 64);
      skins[si] = { jointOffset: totalJoints, jointCount: nj };
      totalJoints += nj;
    }

    const na = r.count(12);
    let hasMorphAnims = false;
    for (let ai = 0; ai < na; ai++) {
      r.skip(4); // dur
      const nch = r.count(isV2 ? 42 : 34);
      for (let ci = 0; ci < nch; ci++) {
        r.skip(8); // target_node
        const pk = r.u8();
        const ik = r.u8();
        if (pk > 3 || ik > 2) throw new Error("BSVN invalid animation tag");
        if (pk === 3) hasMorphAnims = true;
        const nt = r.count(4); r.skip(nt * 4);
        const nv3 = r.count(12); r.skip(nv3 * 12);
        const nq = r.count(16); r.skip(nq * 16);
        if (isV2) {
          const nw = r.count(4); r.skip(nw * 4);
        }
      }
    }

    const nmat = r.count(48);
    const materials = new Array(nmat);
    for (let i = 0; i < nmat; i++) {
      const baseColorFactor = r.copyF32(4);
      const baseColorTex = r.texRef();
      const metallicFactor = r.f32();
      const roughnessFactor = r.f32();
      const mrTex = r.texRef();
      const normalTex = r.texRef();
      const occlusionTex = r.texRef();
      const emissiveTex = r.texRef();
      const emissiveFactor = r.copyF32(3);
      const alphaMode = r.u8();
      if (alphaMode > 2) throw new Error("BSVN invalid alphaMode tag");
      const alphaCutoff = r.f32();
      const doubleSided = r.bool();
      const unlit = r.bool();
      materials[i] = {
        baseColorFactor,
        baseColorTex,
        metallicFactor,
        roughnessFactor,
        mrTex,
        normalTex,
        occlusionTex,
        emissiveTex,
        emissiveFactor,
        alphaMode,
        alphaCutoff,
        doubleSided,
        unlit,
      };
    }

    const ntex = r.count(25);
    const textures = new Array(ntex);
    for (let i = 0; i < ntex; i++) {
      textures[i] = {
        image: r.u64OrSentinel(),
        wrapS: r.u64OrSentinel(),
        wrapT: r.u64OrSentinel(),
        nearest: r.bool(),
      };
    }

    const nimg = r.count(1);
    const images = new Array(nimg);
    for (let i = 0; i < nimg; i++) {
      if (!r.bool()) {
        images[i] = null;
      } else {
        images[i] = { offset: r.u64(), w: r.u32(), h: r.u32() };
      }
    }

    const atlasLen = r.u64();
    const atlas = r.sliceSub(atlasLen);
    if (r.pos !== r.len) throw new Error("trailing bytes after BSVN atlas");

    for (let i = 0; i < nimg; i++) {
      const sp = images[i];
      if (sp && (sp.offset > atlasLen || !checkedRgbaFits(sp.w, sp.h, atlasLen - sp.offset))) {
        throw new Error("BSVN TexSpan exceeds atlas bounds");
      }
    }

    return {
      nodes,
      meshes,
      meshWeights,
      skins,
      totalJoints,
      animCount: na,
      animDuration,
      hasMorphAnims,
      materials,
      textures,
      images,
      atlas,
    };
  }

  function parseBibl(bytes) {
    if (bytes.byteLength < BIBL_HEADER_BYTES) throw new Error("BIBL truncated");
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (dv.getUint32(0, true) !== BIBL_MAGIC) throw new Error("invalid BIBL magic");
    if (dv.getUint32(4, true) !== BIBL_VERSION) throw new Error("unsupported BIBL version");
    const baseSize = dv.getUint32(8, true);
    const mipCount = dv.getUint32(12, true);
    if (baseSize === 0 || baseSize > MAX_IBL_FACE_SIZE || mipCount === 0 || mipCount > MAX_IBL_MIPS) {
      throw new Error("BIBL dimensions out of range");
    }
    let expect = BIBL_HEADER_BYTES;
    for (let m = 0; m < mipCount; m++) {
      const fs = Math.max(1, baseSize >>> m);
      expect += fs * fs * 3 * 6 * 4;
    }
    if (bytes.byteLength !== expect) throw new Error("BIBL byte length mismatch");

    const sh9 = new Float32Array(27);
    let pos = 16;
    for (let k = 0; k < 27; k++) {
      const v = dv.getFloat32(pos, true);
      if (!Number.isFinite(v)) throw new Error("BIBL non-finite SH9 coefficient");
      sh9[k] = v;
      pos += 4;
    }

    const mips = new Array(mipCount);
    for (let m = 0; m < mipCount; m++) {
      const fs = Math.max(1, baseSize >>> m);
      const count = fs * fs * 3;
      const faces = new Array(6);
      for (let f = 0; f < 6; f++) {
        const face = new Float32Array(count);
        for (let i = 0; i < count; i++) {
          const v = dv.getFloat32(pos, true);
          if (!Number.isFinite(v) || v < 0) throw new Error("BIBL invalid cubemap radiance");
          face[i] = v;
          pos += 4;
        }
        faces[f] = face;
      }
      mips[m] = { size: fs, faces };
    }
    return { baseSize, mipCount, sh9, mips };
  }

  function defaultMaterial() {
    return {
      baseColorFactor: new Float32Array([1, 1, 1, 1]),
      baseColorTex: null,
      metallicFactor: 1.0,
      roughnessFactor: 1.0,
      mrTex: null,
      normalTex: null,
      occlusionTex: null,
      emissiveTex: null,
      emissiveFactor: new Float32Array([0, 0, 0]),
      alphaMode: 0,
      alphaCutoff: 0.5,
      doubleSided: false,
      unlit: false,
    };
  }

  function wrapModeToGl(gl, code) {
    if (code === GL_CLAMP_TO_EDGE) return gl.CLAMP_TO_EDGE;
    if (code === GL_MIRRORED_REPEAT) return gl.MIRRORED_REPEAT;
    return gl.REPEAT;
  }

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) || "shader compile failed";
      gl.deleteShader(sh);
      throw new Error(log);
    }
    return sh;
  }

  function linkProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || "program link failed";
      gl.deleteProgram(prog);
      throw new Error(log);
    }
    return prog;
  }

  function lookAtRh(out, eye, target, up) {
    let fx = target[0] - eye[0];
    let fy = target[1] - eye[1];
    let fz = target[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;

    let sx = fy * up[2] - fz * up[1];
    let sy = fz * up[0] - fx * up[2];
    let sz = fx * up[1] - fy * up[0];
    let sl = Math.hypot(sx, sy, sz);
    if (sl < 1e-6) {
      sx = 1; sy = 0; sz = 0;
    } else {
      sx /= sl; sy /= sl; sz /= sl;
    }
    const ux = sy * fz - sz * fy;
    const uy = sz * fx - sx * fz;
    const uz = sx * fy - sy * fx;

    out[0] = sx;  out[1] = ux;  out[2] = -fx; out[3] = 0;
    out[4] = sy;  out[5] = uy;  out[6] = -fy; out[7] = 0;
    out[8] = sz;  out[9] = uz;  out[10] = -fz; out[11] = 0;
    out[12] = -(sx * eye[0] + sy * eye[1] + sz * eye[2]);
    out[13] = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
    out[14] =  (fx * eye[0] + fy * eye[1] + fz * eye[2]);
    out[15] = 1;
  }

  function perspectiveRhNo(out, yfov, aspect, znear, zfar) {
    const f = 1.0 / Math.tan(yfov * 0.5);
    const nf = 1.0 / (znear - zfar);
    out.fill(0);
    out[0] = f / Math.max(aspect, 1e-5);
    out[5] = f;
    out[10] = (zfar + znear) * nf;
    out[11] = -1;
    out[14] = 2 * zfar * znear * nf;
  }

  function mulMat4(out, a, b) {
    for (let c = 0; c < 4; c++) {
      const b0 = b[c * 4 + 0];
      const b1 = b[c * 4 + 1];
      const b2 = b[c * 4 + 2];
      const b3 = b[c * 4 + 3];
      out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
      out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
      out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
  }

  function mat4Det3(m, off) {
    const a00 = m[off + 0], a01 = m[off + 1], a02 = m[off + 2];
    const a10 = m[off + 4], a11 = m[off + 5], a12 = m[off + 6];
    const a20 = m[off + 8], a21 = m[off + 9], a22 = m[off + 10];
    return a00 * (a11 * a22 - a12 * a21)
         - a10 * (a01 * a22 - a02 * a21)
         + a20 * (a01 * a12 - a02 * a11);
  }

  function createBackend(canvas, callbacks) {
    const gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: true,
      depth: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    if (!gl) return null;

    const cb = callbacks || {};
    let lost = false;
    let prog = null;
    let u = null;
    let resolveProg = null;
    let resolveSrcLoc = null;
    let resolveVao = null;
    let linFbo = null;
    let linColorTex = null;
    let linDepthRb = null;
    let linW = 0;
    let linH = 0;
    let canLinearFbo = false;
    let whiteTex = null;
    let whiteCubeTex = null;
    let zeroMorphTex = null;
    let defaultSampler = null;
    let anisoExt = null;
    let floatLinearExt = null;
    let colorBufFloatExt = null;
    let maxAniso = 1;
    let maxTexSize = 4096;

    let scene = null; // uploaded GPU scene resources
    let ibl = null;   // { tex, sh9, mipCount, format }
    let iblFormat = "";

    let jointTex = null;
    let jointTexRows = 0;
    let jointUploadBuf = null;

    const viewMat = new Float32Array(16);
    const projMat = new Float32Array(16);
    const vpMat = new Float32Array(16);
    const modelMat = new Float32Array(16);
    const morphWeightsBuf = new Float32Array(MAX_MORPH_TARGETS);
    const keyDir = new Float32Array([0.45, 0.75, 0.50]);
    const keyLen = Math.hypot(keyDir[0], keyDir[1], keyDir[2]);
    keyDir[0] /= keyLen; keyDir[1] /= keyLen; keyDir[2] /= keyLen;

    function drainGlErrors() {
      let had = false;
      while (gl.getError() !== gl.NO_ERROR) had = true;
      return had;
    }

    function disposeLinearFbo() {
      if (!lost) {
        if (linFbo) gl.deleteFramebuffer(linFbo);
        if (linColorTex) gl.deleteTexture(linColorTex);
        if (linDepthRb) gl.deleteRenderbuffer(linDepthRb);
      }
      linFbo = null;
      linColorTex = null;
      linDepthRb = null;
      linW = 0;
      linH = 0;
    }

    function ensureLinearFbo(w, h) {
      if (!canLinearFbo) return false;
      if (linFbo && linW === w && linH === h) return true;
      disposeLinearFbo();
      const fbo = gl.createFramebuffer();
      const colorTex = gl.createTexture();
      const depthRb = gl.createRenderbuffer();
      drainGlErrors();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, colorTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);

      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, colorTex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
      const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      if (drainGlErrors() || status !== gl.FRAMEBUFFER_COMPLETE) {
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(colorTex);
        gl.deleteRenderbuffer(depthRb);
        canLinearFbo = false;
        return false;
      }
      linFbo = fbo;
      linColorTex = colorTex;
      linDepthRb = depthRb;
      linW = w;
      linH = h;
      return true;
    }

    function initGlState() {
      anisoExt = gl.getExtension("EXT_texture_filter_anisotropic")
        || gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic")
        || gl.getExtension("MOZ_EXT_texture_filter_anisotropic");
      floatLinearExt = gl.getExtension("OES_texture_float_linear");
      colorBufFloatExt = gl.getExtension("EXT_color_buffer_float")
        || gl.getExtension("EXT_color_buffer_half_float");
      canLinearFbo = !!colorBufFloatExt;
      maxAniso = anisoExt ? Math.min(8, gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 1) : 1;
      maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;

      prog = linkProgram(gl, VERT_SRC, FRAG_SRC);
      const names = [
        "u_vp", "u_model", "u_isSkinned", "u_jointOffset", "u_jointCount", "u_jointTex",
        "u_morphCount", "u_morphVertCount", "u_morphHasNrm", "u_morphHasTan", "u_morphWeights", "u_morphTex",
        "u_eye", "u_unlitMode", "u_keyLightDir", "u_ambientStrength",
        "u_baseColorFactor", "u_metallicFactor", "u_roughnessFactor", "u_emissiveFactor",
        "u_alphaMode", "u_alphaCutoff", "u_matUnlit", "u_hasTangent", "u_flipWinding",
        "u_bcTex", "u_hasBcTex", "u_bcTexCoord", "u_bcTransform",
        "u_mrTex", "u_hasMrTex", "u_mrTexCoord", "u_mrTransform",
        "u_nrmTex", "u_hasNrmTex", "u_nrmTexCoord", "u_nrmTransform", "u_nrmScale",
        "u_occTex", "u_hasOccTex", "u_occTexCoord", "u_occTransform", "u_occStrength",
        "u_emTex", "u_hasEmTex", "u_emTexCoord", "u_emTransform",
        "u_hasIbl", "u_studioLightsWithIbl", "u_iblIntensity", "u_iblMipCount", "u_sh9", "u_iblCube",
        "u_linearOut",
      ];
      u = {};
      for (const n of names) u[n] = gl.getUniformLocation(prog, n);

      if (canLinearFbo) {
        try {
          resolveProg = linkProgram(gl, RESOLVE_VERT_SRC, RESOLVE_FRAG_SRC);
          resolveSrcLoc = gl.getUniformLocation(resolveProg, "u_src");
          resolveVao = gl.createVertexArray();
        } catch {
          if (resolveProg) gl.deleteProgram(resolveProg);
          if (resolveVao) gl.deleteVertexArray(resolveVao);
          resolveProg = null;
          resolveSrcLoc = null;
          resolveVao = null;
          canLinearFbo = false;
        }
      }

      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

      whiteTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, whiteTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

      // 1x1 fallback cubemap so unit 5 is always complete even with u_hasIbl == 0
      whiteCubeTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, whiteCubeTex);
      const wc = new Uint8Array([0, 0, 0, 255]);
      for (let f = 0; f < 6; f++) {
        gl.texImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, wc);
      }
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      gl.activeTexture(gl.TEXTURE0);

      defaultSampler = gl.createSampler();
      gl.samplerParameteri(defaultSampler, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.samplerParameteri(defaultSampler, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.samplerParameteri(defaultSampler, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.samplerParameteri(defaultSampler, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      // 1x1 dummy RGBA32F joint texture so unit 6 is always complete
      ensureJointTexRows(1);

      // 1x1 dummy RGBA32F morph delta texture so unit 7 is always complete
      zeroMorphTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, zeroMorphTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array(4));
      gl.activeTexture(gl.TEXTURE0);
    }

    function ensureJointTexRows(rows) {
      const needRows = Math.max(1, rows);
      if (needRows > maxTexSize) {
        throw new Error(`skin joint count exceeds GPU texture limit (${needRows} > ${maxTexSize} rows)`);
      }
      if (jointTex && needRows <= jointTexRows) return;
      const nextBuf = new Float32Array(JOINT_TEX_WIDTH * needRows * 4);
      // Fill identity matrices as safe default
      for (let j = 0; j < JOINT_TEX_MATS_PER_ROW * needRows; j++) {
        const base = j * 16;
        nextBuf[base + 0] = 1;
        nextBuf[base + 5] = 1;
        nextBuf[base + 10] = 1;
        nextBuf[base + 15] = 1;
      }
      const nextTex = gl.createTexture();
      drainGlErrors();
      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, nextTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, JOINT_TEX_WIDTH, needRows, 0, gl.RGBA, gl.FLOAT, nextBuf);
      gl.activeTexture(gl.TEXTURE0);
      if (drainGlErrors()) {
        gl.deleteTexture(nextTex);
        throw new Error("failed to allocate RGBA32F joint texture");
      }
      if (jointTex) gl.deleteTexture(jointTex);
      jointTex = nextTex;
      jointTexRows = needRows;
      jointUploadBuf = nextBuf;
    }

    function deleteSceneResources(sc) {
      if (!sc || lost) return;
      for (const b of sc.buffers) gl.deleteBuffer(b);
      for (const v of sc.vaos) gl.deleteVertexArray(v);
      for (const t of sc.imageTexs) { if (t) gl.deleteTexture(t); }
      for (const mt of sc.morphTexs) { if (mt) gl.deleteTexture(mt); }
      for (const s of sc.samplers) { if (s) gl.deleteSampler(s); }
    }

    function disposeScene() {
      if (scene) {
        deleteSceneResources(scene);
        scene = null;
      }
    }

    function disposeIbl() {
      if (ibl && !lost) {
        if (ibl.tex) gl.deleteTexture(ibl.tex);
      }
      ibl = null;
      iblFormat = "";
    }

    function makeBuf(target, data) {
      const buf = gl.createBuffer();
      gl.bindBuffer(target, buf);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return buf;
    }

    function uploadScene(bsvnBytes) {
      if (lost) throw new Error("WebGL2 context lost");
      const parsed = parseBsvn(bsvnBytes);
      const buffers = [];
      const vaos = [];
      const morphTexs = [];
      const imageTexs = new Array(parsed.images.length).fill(null);
      const samplers = new Array(parsed.textures.length).fill(null);
      const fallbackMat = defaultMaterial();

      try {
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

        for (let i = 0; i < parsed.images.length; i++) {
          const sp = parsed.images[i];
          if (!sp) continue;
          if (sp.w > maxTexSize || sp.h > maxTexSize) continue;
          const byteLen = sp.w * sp.h * 4;
          const slice = parsed.atlas.subarray(sp.offset, sp.offset + byteLen);
          const tex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, sp.w, sp.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, slice);
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          if (anisoExt && maxAniso > 1) {
            gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
          }
          imageTexs[i] = tex;
        }

        for (let i = 0; i < parsed.textures.length; i++) {
          const t = parsed.textures[i];
          const smp = gl.createSampler();
          gl.samplerParameteri(smp, gl.TEXTURE_WRAP_S, wrapModeToGl(gl, t.wrapS));
          gl.samplerParameteri(smp, gl.TEXTURE_WRAP_T, wrapModeToGl(gl, t.wrapT));
          if (t.nearest) {
            gl.samplerParameteri(smp, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
            gl.samplerParameteri(smp, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
          } else {
            gl.samplerParameteri(smp, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
            gl.samplerParameteri(smp, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            if (anisoExt && maxAniso > 1) {
              gl.samplerParameterf(smp, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
            }
          }
          samplers[i] = smp;
        }

        const gpuMeshes = new Array(parsed.meshes.length);
        let triCount = 0;
        for (let mi = 0; mi < parsed.meshes.length; mi++) {
          const srcPrims = parsed.meshes[mi];
          const gpuPrims = new Array(srcPrims.length);
          for (let pi = 0; pi < srcPrims.length; pi++) {
            const p = srcPrims[pi];
            const vao = gl.createVertexArray();
            vaos.push(vao);
            gl.bindVertexArray(vao);

            const posBuf = makeBuf(gl.ARRAY_BUFFER, p.positions);
            buffers.push(posBuf);
            gl.enableVertexAttribArray(0);
            gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

            if (p.normals.length === p.npos * 3 && p.npos > 0) {
              const b = makeBuf(gl.ARRAY_BUFFER, p.normals);
              buffers.push(b);
              gl.enableVertexAttribArray(1);
              gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
            } else {
              gl.disableVertexAttribArray(1);
              gl.vertexAttrib3f(1, 0, 1, 0);
            }

            const hasTangent = p.tangents.length === p.npos * 4 && p.npos > 0;
            if (hasTangent) {
              const b = makeBuf(gl.ARRAY_BUFFER, p.tangents);
              buffers.push(b);
              gl.enableVertexAttribArray(2);
              gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
            } else {
              gl.disableVertexAttribArray(2);
              gl.vertexAttrib4f(2, 0, 0, 0, 0);
            }

            let uv0Buf = null;
            if (p.uv0.length === p.npos * 2 && p.npos > 0) {
              uv0Buf = makeBuf(gl.ARRAY_BUFFER, p.uv0);
              buffers.push(uv0Buf);
              gl.enableVertexAttribArray(3);
              gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);
            } else {
              gl.disableVertexAttribArray(3);
              gl.vertexAttrib2f(3, 0, 0);
            }

            // Match render/raster.blood: when TEXCOORD_1 is absent, fallback to TEXCOORD_0
            if (p.uv1.length === p.npos * 2 && p.npos > 0) {
              const b = makeBuf(gl.ARRAY_BUFFER, p.uv1);
              buffers.push(b);
              gl.enableVertexAttribArray(4);
              gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 0, 0);
            } else if (uv0Buf) {
              gl.bindBuffer(gl.ARRAY_BUFFER, uv0Buf);
              gl.enableVertexAttribArray(4);
              gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 0, 0);
            } else {
              gl.disableVertexAttribArray(4);
              gl.vertexAttrib2f(4, 0, 0);
            }

            if (p.colors.length === p.npos * 4 && p.npos > 0) {
              const b = makeBuf(gl.ARRAY_BUFFER, p.colors);
              buffers.push(b);
              gl.enableVertexAttribArray(5);
              gl.vertexAttribPointer(5, 4, gl.FLOAT, false, 0, 0);
            } else {
              gl.disableVertexAttribArray(5);
              gl.vertexAttrib4f(5, 1, 1, 1, 1);
            }

            const hasSkinAttrs = p.joints.length === p.npos * 4 && p.weights.length === p.npos * 4 && p.npos > 0;
            if (hasSkinAttrs) {
              const jb = makeBuf(gl.ARRAY_BUFFER, p.joints);
              buffers.push(jb);
              gl.enableVertexAttribArray(6);
              gl.vertexAttribIPointer(6, 4, gl.UNSIGNED_SHORT, 0, 0);

              const wb = makeBuf(gl.ARRAY_BUFFER, p.weights);
              buffers.push(wb);
              gl.enableVertexAttribArray(7);
              gl.vertexAttribPointer(7, 4, gl.FLOAT, false, 0, 0);
            } else {
              gl.disableVertexAttribArray(6);
              gl.vertexAttribI4ui(6, 0, 0, 0, 0);
              gl.disableVertexAttribArray(7);
              gl.vertexAttrib4f(7, 0, 0, 0, 0);
            }

            const idxBuf = makeBuf(gl.ELEMENT_ARRAY_BUFFER, p.indices);
            buffers.push(idxBuf);

            gl.bindVertexArray(null);

            const mat = (p.material !== null && Number.isFinite(p.material) && p.material < parsed.materials.length)
              ? parsed.materials[p.material]
              : fallbackMat;
            let morphTex = null;
            let morphCount = 0;
            let morphHasNrm = 0;
            let morphHasTan = 0;
            if (p.morphTargets && p.morphTargets.length > 0 && p.npos > 0) {
              if (p.morphTargets.length > MAX_MORPH_TARGETS) {
                const msg = `morph target count (${p.morphTargets.length}) exceeds WebGL2 limit (${MAX_MORPH_TARGETS}); falling back to CPU`;
                if (typeof console !== "undefined" && typeof console.warn === "function") console.warn(msg);
                throw new Error(msg);
              }
              morphCount = p.morphTargets.length;
              for (let ti = 0; ti < morphCount; ti++) {
                if (p.morphTargets[ti].nrmDeltas.length === p.npos * 3) morphHasNrm = 1;
                if (p.morphTargets[ti].tanDeltas.length === p.npos * 3) morphHasTan = 1;
              }
              const slotStride = 1 + morphHasNrm + morphHasTan;
              const totalTexels = morphCount * slotStride * p.npos;
              const rows = Math.ceil(totalTexels / MORPH_TEX_WIDTH);
              if (rows > maxTexSize) {
                throw new Error(`morph target texture exceeds GPU limit (${rows} > ${maxTexSize} rows)`);
              }
              const mdata = new Float32Array(rows * MORPH_TEX_WIDTH * 4);
              const writeVec3Slot = (baseSlot, arr) => {
                if (arr.length !== p.npos * 3) return;
                for (let vi = 0; vi < p.npos; vi++) {
                  const dst = (baseSlot + vi) * 4;
                  mdata[dst + 0] = arr[vi * 3 + 0];
                  mdata[dst + 1] = arr[vi * 3 + 1];
                  mdata[dst + 2] = arr[vi * 3 + 2];
                }
              };
              for (let ti = 0; ti < morphCount; ti++) {
                const mt = p.morphTargets[ti];
                const baseSlot = ti * slotStride * p.npos;
                writeVec3Slot(baseSlot, mt.posDeltas);
                let nextOff = p.npos;
                if (morphHasNrm) {
                  writeVec3Slot(baseSlot + nextOff, mt.nrmDeltas);
                  nextOff += p.npos;
                }
                if (morphHasTan) {
                  writeVec3Slot(baseSlot + nextOff, mt.tanDeltas);
                }
              }
              morphTex = gl.createTexture();
              morphTexs.push(morphTex);
              drainGlErrors();
              gl.activeTexture(gl.TEXTURE7);
              gl.bindTexture(gl.TEXTURE_2D, morphTex);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
              gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
              gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, MORPH_TEX_WIDTH, rows, 0, gl.RGBA, gl.FLOAT, mdata);
              gl.activeTexture(gl.TEXTURE0);
              if (drainGlErrors()) {
                throw new Error("failed to allocate RGBA32F morph delta texture (GL error / OOM); falling back to CPU");
              }
            }
            triCount += Math.floor(p.indices.length / 3);
            gpuPrims[pi] = {
              vao,
              indexCount: p.indices.length,
              npos: p.npos,
              mat,
              hasTangent,
              hasSkinAttrs,
              morphTex,
              morphCount,
              morphHasNrm,
              morphHasTan,
              meshWeights: parsed.meshWeights[mi] || new Float32Array(0),
              center: p.center,
            };
          }
          gpuMeshes[mi] = gpuPrims;
        }

        if (parsed.totalJoints > 0) {
          ensureJointTexRows(Math.ceil(parsed.totalJoints / JOINT_TEX_MATS_PER_ROW));
        }

        // Prebuild static draw list grouped by pass (opaque/mask vs blend)
        const opaqueList = [];
        const blendList = [];
        let totalMorphWeights = 0;
        for (let ni = 0; ni < parsed.nodes.length; ni++) {
          const node = parsed.nodes[ni];
          if (node.mesh === null || !Number.isFinite(node.mesh) || node.mesh >= gpuMeshes.length) continue;
          const skinInfo = (node.skin !== null && Number.isFinite(node.skin) && node.skin < parsed.skins.length)
            ? parsed.skins[node.skin]
            : null;
          const prims = gpuMeshes[node.mesh];
          const mw = parsed.meshWeights[node.mesh] || [];
          let nodeMaxMorph = Math.max(node.weights ? node.weights.length : 0, mw.length);
          for (let pi = 0; pi < prims.length; pi++) {
            if (prims[pi].morphCount > nodeMaxMorph) nodeMaxMorph = prims[pi].morphCount;
            const item = { nodeIdx: ni, skinInfo, prim: prims[pi], distSq: 0 };
            if (prims[pi].mat.alphaMode === 2) blendList.push(item);
            else opaqueList.push(item);
          }
          totalMorphWeights += nodeMaxMorph;
        }

        // Atomic swap: dispose old scene only after new GPU resources succeed
        const old = scene;
        scene = {
          buffers,
          vaos,
          morphTexs,
          imageTexs,
          samplers,
          textures: parsed.textures,
          nodes: parsed.nodes,
          skins: parsed.skins,
          nodeCount: parsed.nodes.length,
          totalJoints: parsed.totalJoints,
          totalMorphWeights,
          hasMorphAnims: !!parsed.hasMorphAnims,
          animCount: parsed.animCount,
          animDuration: parsed.animDuration,
          triCount,
          texCount: imageTexs.filter(Boolean).length,
          opaqueList,
          blendList,
        };
        if (old) deleteSceneResources(old);
        return {
          nodeCount: scene.nodeCount,
          totalJoints: scene.totalJoints,
          totalMorphWeights: scene.totalMorphWeights,
          hasMorphAnims: scene.hasMorphAnims,
          animCount: scene.animCount,
          animDuration: scene.animDuration,
          triCount: scene.triCount,
          texCount: scene.texCount,
        };
      } catch (e) {
        for (const b of buffers) gl.deleteBuffer(b);
        for (const v of vaos) gl.deleteVertexArray(v);
        for (const mt of morphTexs) { if (mt) gl.deleteTexture(mt); }
        for (const t of imageTexs) { if (t) gl.deleteTexture(t); }
        for (const s of samplers) { if (s) gl.deleteSampler(s); }
        throw e;
      }
    }

    function uploadIbl(biblBytes) {
      if (lost) throw new Error("WebGL2 context lost");
      const parsed = parseBibl(biblBytes);
      const tex = gl.createTexture();
      let chosen = floatLinearExt ? "RGBA32F" : "RGBA16F";
      try {
        gl.activeTexture(gl.TEXTURE5);
        gl.bindTexture(gl.TEXTURE_CUBE_MAP, tex);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

        const uploadMipLevel = (mode) => {
          for (let m = 0; m < parsed.mipCount; m++) {
            const level = parsed.mips[m];
            const fs = level.size;
            const n = fs * fs;
            for (let f = 0; f < 6; f++) {
              const rgb = level.faces[f];
              const target = gl.TEXTURE_CUBE_MAP_POSITIVE_X + f;
              if (mode === "RGBA32F") {
                const rgba = new Float32Array(n * 4);
                for (let i = 0; i < n; i++) {
                  rgba[i * 4 + 0] = rgb[i * 3 + 0];
                  rgba[i * 4 + 1] = rgb[i * 3 + 1];
                  rgba[i * 4 + 2] = rgb[i * 3 + 2];
                  rgba[i * 4 + 3] = 1.0;
                }
                gl.texImage2D(target, m, gl.RGBA32F, fs, fs, 0, gl.RGBA, gl.FLOAT, rgba);
              } else if (mode === "RGBA16F") {
                const rgba = new Uint16Array(n * 4);
                for (let i = 0; i < n; i++) {
                  rgba[i * 4 + 0] = f32ToF16NonNeg(rgb[i * 3 + 0]);
                  rgba[i * 4 + 1] = f32ToF16NonNeg(rgb[i * 3 + 1]);
                  rgba[i * 4 + 2] = f32ToF16NonNeg(rgb[i * 3 + 2]);
                  rgba[i * 4 + 3] = 0x3C00; // 1.0 in f16
                }
                gl.texImage2D(target, m, gl.RGBA16F, fs, fs, 0, gl.RGBA, gl.HALF_FLOAT, rgba);
              } else {
                const rgba = new Uint8Array(n * 4);
                for (let i = 0; i < n; i++) {
                  rgba[i * 4 + 0] = Math.min(255, Math.max(0, Math.round(Math.min(1.0, rgb[i * 3 + 0]) * 255)));
                  rgba[i * 4 + 1] = Math.min(255, Math.max(0, Math.round(Math.min(1.0, rgb[i * 3 + 1]) * 255)));
                  rgba[i * 4 + 2] = Math.min(255, Math.max(0, Math.round(Math.min(1.0, rgb[i * 3 + 2]) * 255)));
                  rgba[i * 4 + 3] = 255;
                }
                gl.texImage2D(target, m, gl.RGBA8, fs, fs, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
              }
            }
          }
        };

        drainGlErrors();
        uploadMipLevel(chosen);
        if (drainGlErrors()) {
          if (chosen === "RGBA32F") {
            chosen = "RGBA16F";
            uploadMipLevel(chosen);
          }
          if (drainGlErrors()) {
            chosen = "RGBA8";
            uploadMipLevel(chosen);
            drainGlErrors();
          }
        }

        // Critical in WebGL2: clamp max level to uploaded mipCount - 1 so cubemap stays complete!
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_BASE_LEVEL, 0);
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAX_LEVEL, parsed.mipCount - 1);
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      } catch (e) {
        gl.deleteTexture(tex);
        throw e;
      } finally {
        gl.activeTexture(gl.TEXTURE0);
      }

      const old = ibl;
      ibl = { tex, sh9: parsed.sh9, mipCount: parsed.mipCount, format: chosen };
      iblFormat = chosen;
      if (old && old.tex) gl.deleteTexture(old.tex);
      return { format: chosen, baseSize: parsed.baseSize, mipCount: parsed.mipCount };
    }

    function bindTexSlot(unit, texRef, hasLoc, tcLoc, xformLoc, scaleLoc) {
      let bound = false;
      if (texRef && Number.isFinite(texRef.index) && texRef.index < scene.textures.length) {
        const texRec = scene.textures[texRef.index];
        const glTex = (Number.isFinite(texRec.image) && texRec.image < scene.imageTexs.length)
          ? scene.imageTexs[texRec.image]
          : null;
        if (glTex) {
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, glTex);
          gl.bindSampler(unit, scene.samplers[texRef.index] || defaultSampler);
          gl.uniform1i(hasLoc, 1);
          gl.uniform1i(tcLoc, texRef.texCoord === 1 ? 1 : 0);
          gl.uniformMatrix3fv(xformLoc, false, texRef.transform || IDENTITY_MAT3);
          if (scaleLoc) gl.uniform1f(scaleLoc, texRef.scale);
          bound = true;
        }
      }
      if (!bound) {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, whiteTex);
        gl.bindSampler(unit, defaultSampler);
        gl.uniform1i(hasLoc, 0);
        gl.uniform1i(tcLoc, 0);
        gl.uniformMatrix3fv(xformLoc, false, IDENTITY_MAT3);
        if (scaleLoc) gl.uniform1f(scaleLoc, 1.0);
      }
    }

    function uploadJoints(jointMats) {
      if (!scene || scene.totalJoints === 0 || !jointMats || lost) return;
      const rows = Math.ceil(scene.totalJoints / JOINT_TEX_MATS_PER_ROW);
      ensureJointTexRows(rows);
      const copyCount = Math.min(scene.totalJoints * 16, jointMats.length);
      jointUploadBuf.set(jointMats.subarray(0, copyCount), 0);
      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, jointTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, JOINT_TEX_WIDTH, rows, gl.RGBA, gl.FLOAT, jointUploadBuf.subarray(0, rows * JOINT_TEX_WIDTH * 4));
      gl.activeTexture(gl.TEXTURE0);
    }

    function drawItem(item, nodeMats, nodeVis, uploadJointsActive, morphOffsets, morphWeights) {
      const ni = item.nodeIdx;
      if (!nodeVis[ni]) return 0;
      const prim = item.prim;
      if (prim.indexCount === 0) return 0;
      const mat = prim.mat;
      const mOff = ni * 16;
      modelMat.set(nodeMats.subarray(mOff, mOff + 16));

      const useSkin = item.skinInfo !== null && prim.hasSkinAttrs && item.skinInfo.jointCount > 0 && uploadJointsActive;
      const flipWinding = useSkin ? false : (mat4Det3(nodeMats, mOff) < 0);

      gl.uniformMatrix4fv(u.u_model, false, modelMat);
      gl.uniform1i(u.u_isSkinned, useSkin ? 1 : 0);
      gl.uniform1i(u.u_jointOffset, useSkin ? item.skinInfo.jointOffset : 0);
      gl.uniform1i(u.u_jointCount, useSkin ? item.skinInfo.jointCount : 0);

      const nodeRec = scene.nodes[ni];
      let activeWeights = (nodeRec.weights && nodeRec.weights.length > 0) ? nodeRec.weights : prim.meshWeights;
      if (morphOffsets && morphWeights && ni + 1 < morphOffsets.length) {
        const ws = morphOffsets[ni];
        const we = morphOffsets[ni + 1];
        if (we > ws && we <= morphWeights.length) {
          activeWeights = morphWeights.subarray(ws, we);
        }
      }
      const useMorph = prim.morphTex !== null && prim.morphCount > 0 && activeWeights && activeWeights.length > 0;
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, useMorph ? prim.morphTex : zeroMorphTex);
      gl.bindSampler(7, null);
      if (useMorph) {
        if (prim.morphCount > MAX_MORPH_TARGETS || activeWeights.length > MAX_MORPH_TARGETS) {
          throw new Error(`morph target weight count exceeds WebGL2 limit (${Math.max(prim.morphCount, activeWeights.length)} > ${MAX_MORPH_TARGETS})`);
        }
        const mc = Math.min(prim.morphCount, activeWeights.length);
        morphWeightsBuf.fill(0);
        for (let k = 0; k < mc; k++) morphWeightsBuf[k] = activeWeights[k];
        gl.uniform1i(u.u_morphCount, mc);
        gl.uniform1i(u.u_morphVertCount, prim.npos);
        gl.uniform1i(u.u_morphHasNrm, prim.morphHasNrm);
        gl.uniform1i(u.u_morphHasTan, prim.morphHasTan);
        gl.uniform1fv(u.u_morphWeights, morphWeightsBuf);
      } else {
        gl.uniform1i(u.u_morphCount, 0);
        gl.uniform1i(u.u_morphVertCount, 0);
        gl.uniform1i(u.u_morphHasNrm, 0);
        gl.uniform1i(u.u_morphHasTan, 0);
      }

      gl.uniform4fv(u.u_baseColorFactor, mat.baseColorFactor);
      gl.uniform1f(u.u_metallicFactor, mat.metallicFactor);
      gl.uniform1f(u.u_roughnessFactor, mat.roughnessFactor);
      gl.uniform3fv(u.u_emissiveFactor, mat.emissiveFactor);
      gl.uniform1i(u.u_alphaMode, mat.alphaMode);
      gl.uniform1f(u.u_alphaCutoff, mat.alphaCutoff);
      gl.uniform1i(u.u_matUnlit, mat.unlit ? 1 : 0);
      gl.uniform1i(u.u_hasTangent, prim.hasTangent ? 1 : 0);
      gl.uniform1i(u.u_flipWinding, flipWinding ? 1 : 0);

      bindTexSlot(0, mat.baseColorTex, u.u_hasBcTex, u.u_bcTexCoord, u.u_bcTransform, null);
      bindTexSlot(1, mat.mrTex, u.u_hasMrTex, u.u_mrTexCoord, u.u_mrTransform, null);
      bindTexSlot(2, mat.normalTex, u.u_hasNrmTex, u.u_nrmTexCoord, u.u_nrmTransform, u.u_nrmScale);
      bindTexSlot(3, mat.occlusionTex, u.u_hasOccTex, u.u_occTexCoord, u.u_occTransform, u.u_occStrength);
      bindTexSlot(4, mat.emissiveTex, u.u_hasEmTex, u.u_emTexCoord, u.u_emTransform, null);

      gl.frontFace(flipWinding ? gl.CW : gl.CCW);
      if (mat.doubleSided) {
        gl.disable(gl.CULL_FACE);
      } else {
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
      }

      gl.bindVertexArray(prim.vao);
      gl.drawElements(gl.TRIANGLES, prim.indexCount, gl.UNSIGNED_INT, 0);
      return Math.floor(prim.indexCount / 3);
    }

    function render(params) {
      if (lost || !scene || !prog) return 0;
      const { w, h, eye, target, yfov, znear, zfar, unlit, nodeMats, nodeVis, jointMats, morphOffsets, morphWeights, iblIntensity } = params;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const useLinear = !!(resolveProg && resolveVao && ensureLinearFbo(w, h));
      if (useLinear) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, linFbo);
        gl.clearColor(BG_LINEAR_R, BG_LINEAR_G, BG_LINEAR_B, 1.0);
      } else {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.clearColor(24 / 255, 26 / 255, 32 / 255, 1.0);
      }
      gl.viewport(0, 0, w, h);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const hasJoints = scene.totalJoints > 0 && jointMats && jointMats.length >= scene.totalJoints * 16;
      if (hasJoints && params.jointsDirty) {
        uploadJoints(jointMats);
      }

      lookAtRh(viewMat, eye, target, [0, 1, 0]);
      perspectiveRhNo(projMat, yfov, w / Math.max(h, 1), znear, zfar);
      mulMat4(vpMat, projMat, viewMat);

      gl.useProgram(prog);
      gl.uniformMatrix4fv(u.u_vp, false, vpMat);
      gl.uniform3f(u.u_eye, eye[0], eye[1], eye[2]);
      gl.uniform1i(u.u_unlitMode, unlit ? 1 : 0);
      gl.uniform3fv(u.u_keyLightDir, keyDir);
      gl.uniform1f(u.u_ambientStrength, 0.35);
      gl.uniform1i(u.u_linearOut, useLinear ? 1 : 0);

      gl.uniform1i(u.u_bcTex, 0);
      gl.uniform1i(u.u_mrTex, 1);
      gl.uniform1i(u.u_nrmTex, 2);
      gl.uniform1i(u.u_occTex, 3);
      gl.uniform1i(u.u_emTex, 4);
      gl.uniform1i(u.u_iblCube, 5);
      gl.uniform1i(u.u_jointTex, 6);
      gl.uniform1i(u.u_morphTex, 7);
      gl.uniform1i(u.u_studioLightsWithIbl, params.studioLightsWithIbl ? 1 : 0);

      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, jointTex);
      gl.bindSampler(6, null);

      if (ibl && ibl.tex) {
        gl.activeTexture(gl.TEXTURE5);
        gl.bindTexture(gl.TEXTURE_CUBE_MAP, ibl.tex);
        gl.bindSampler(5, null);
        gl.uniform1i(u.u_hasIbl, 1);
        gl.uniform1f(u.u_iblIntensity, iblIntensity !== undefined ? iblIntensity : 1.0);
        gl.uniform1i(u.u_iblMipCount, ibl.mipCount);
        gl.uniform3fv(u.u_sh9, ibl.sh9);
      } else {
        gl.activeTexture(gl.TEXTURE5);
        gl.bindTexture(gl.TEXTURE_CUBE_MAP, whiteCubeTex);
        gl.bindSampler(5, null);
        gl.uniform1i(u.u_hasIbl, 0);
        gl.uniform1f(u.u_iblIntensity, 1.0);
        gl.uniform1i(u.u_iblMipCount, 1);
      }

      let drawnTris = 0;

      // Pass 1: OPAQUE + MASK
      for (let i = 0; i < scene.opaqueList.length; i++) {
        drawnTris += drawItem(scene.opaqueList[i], nodeMats, nodeVis, hasJoints, morphOffsets, morphWeights);
      }

      // Pass 2: BLEND (sorted back-to-front by transformed primitive center)
      const bl = scene.blendList;
      if (bl.length > 0) {
        for (let i = 0; i < bl.length; i++) {
          const item = bl[i];
          const mOff = item.nodeIdx * 16;
          const c = item.prim.center;
          const wx = nodeMats[mOff + 0] * c[0] + nodeMats[mOff + 4] * c[1] + nodeMats[mOff + 8]  * c[2] + nodeMats[mOff + 12];
          const wy = nodeMats[mOff + 1] * c[0] + nodeMats[mOff + 5] * c[1] + nodeMats[mOff + 9]  * c[2] + nodeMats[mOff + 13];
          const wz = nodeMats[mOff + 2] * c[0] + nodeMats[mOff + 6] * c[1] + nodeMats[mOff + 10] * c[2] + nodeMats[mOff + 14];
          const dx = wx - eye[0], dy = wy - eye[1], dz = wz - eye[2];
          item.distSq = dx * dx + dy * dy + dz * dz;
        }
        bl.sort((a, b) => {
          const af = Number.isFinite(a.distSq);
          const bf = Number.isFinite(b.distSq);
          if (!af && !bf) return 0;
          if (!af) return 1;
          if (!bf) return -1;
          if (b.distSq > a.distSq) return 1;
          if (b.distSq < a.distSq) return -1;
          return 0;
        });
        gl.depthMask(false);
        gl.enable(gl.BLEND);
        gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        for (let i = 0; i < bl.length; i++) {
          drawnTris += drawItem(bl[i], nodeMats, nodeVis, hasJoints, morphOffsets, morphWeights);
        }
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }

      if (useLinear) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, w, h);
        gl.disable(gl.DEPTH_TEST);
        gl.depthMask(false);
        gl.disable(gl.CULL_FACE);
        gl.disable(gl.BLEND);
        gl.useProgram(resolveProg);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, linColorTex);
        gl.bindSampler(0, defaultSampler);
        gl.uniform1i(resolveSrcLoc, 0);
        gl.bindVertexArray(resolveVao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
      }

      gl.bindVertexArray(null);
      return drawnTris;
    }

    function onLost(e) {
      e.preventDefault();
      lost = true;
      scene = null;
      ibl = null;
      iblFormat = "";
      prog = null;
      u = null;
      resolveProg = null;
      resolveSrcLoc = null;
      resolveVao = null;
      linFbo = null;
      linColorTex = null;
      linDepthRb = null;
      linW = 0;
      linH = 0;
      canLinearFbo = false;
      whiteTex = null;
      whiteCubeTex = null;
      zeroMorphTex = null;
      defaultSampler = null;
      jointTex = null;
      jointTexRows = 0;
      jointUploadBuf = null;
      if (typeof cb.onContextLost === "function") cb.onContextLost();
    }

    function onRestored() {
      lost = false;
      try {
        initGlState();
        if (typeof cb.onContextRestored === "function") cb.onContextRestored();
      } catch (e) {
        lost = true;
        if (typeof cb.onContextLost === "function") cb.onContextLost(e);
      }
    }

    canvas.addEventListener("webglcontextlost", onLost);
    canvas.addEventListener("webglcontextrestored", onRestored);

    try {
      initGlState();
    } catch (e) {
      canvas.removeEventListener("webglcontextlost", onLost);
      canvas.removeEventListener("webglcontextrestored", onRestored);
      return null;
    }

    function dispose() {
      canvas.removeEventListener("webglcontextlost", onLost);
      canvas.removeEventListener("webglcontextrestored", onRestored);
      disposeScene();
      disposeIbl();
      disposeLinearFbo();
      if (!lost) {
        if (jointTex) gl.deleteTexture(jointTex);
        if (zeroMorphTex) gl.deleteTexture(zeroMorphTex);
        if (whiteTex) gl.deleteTexture(whiteTex);
        if (whiteCubeTex) gl.deleteTexture(whiteCubeTex);
        if (defaultSampler) gl.deleteSampler(defaultSampler);
        if (resolveVao) gl.deleteVertexArray(resolveVao);
        if (resolveProg) gl.deleteProgram(resolveProg);
        if (prog) gl.deleteProgram(prog);
      }
      jointTex = null;
      jointTexRows = 0;
      jointUploadBuf = null;
      zeroMorphTex = null;
      whiteTex = null;
      whiteCubeTex = null;
      defaultSampler = null;
      resolveVao = null;
      resolveProg = null;
      prog = null;
    }

    return {
      uploadScene,
      uploadIbl,
      disposeScene,
      disposeIbl,
      render,
      dispose,
      isContextLost: () => lost,
      hasScene: () => !!scene,
      hasIbl: () => !!ibl,
      getIblFormat: () => iblFormat,
      getSceneInfo: () => scene ? {
        nodeCount: scene.nodeCount,
        totalJoints: scene.totalJoints,
        animCount: scene.animCount,
        animDuration: scene.animDuration,
        triCount: scene.triCount,
        texCount: scene.texCount,
      } : null,
      getCapabilities: () => ({
        floatLinear: !!floatLinearExt,
        linearFbo: !!canLinearFbo,
        aniso: maxAniso,
        maxTexSize,
      }),
    };
  }

  window.BloodGLBackend = {
    createBackend,
    parseBsvn,
    parseBibl,
  };
})();
