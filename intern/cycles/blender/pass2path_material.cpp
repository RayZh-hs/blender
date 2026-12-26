/* SPDX-FileCopyrightText: 2026 Pass2Path Team
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "blender/pass2path_material.h"

#include <cstring>
#include <unordered_map>

#include "scene/film.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/math.h"

CCL_NAMESPACE_BEGIN

namespace {

struct SocketOrValue {
  ShaderOutput *link = nullptr;
  float3 color = zero_float3();
  float scalar = 0.0f;

  static SocketOrValue from_float(float v)
  {
    SocketOrValue r;
    r.scalar = v;
    r.color = make_float3(v, v, v);
    return r;
  }

  static SocketOrValue from_color(float3 c)
  {
    SocketOrValue r;
    r.color = c;
    r.scalar = average(c);
    return r;
  }

  static SocketOrValue from_output(ShaderOutput *out)
  {
    SocketOrValue r;
    r.link = out;
    return r;
  }
};

struct PbrValues {
  SocketOrValue BaseColor;
  SocketOrValue Roughness;
  SocketOrValue Metallic;
  SocketOrValue IOR;
  SocketOrValue Transmission;
  SocketOrValue SpecularIORLevel;
  SocketOrValue SpecularTint;
  SocketOrValue DiffuseRoughness;
  SocketOrValue SurfaceAlpha;
  SocketOrValue ThinWall;
  SocketOrValue DispersionInvAbbe;
  SocketOrValue ThinFilmThickness;
  SocketOrValue ThinFilmIOR;
  SocketOrValue CoatWeight;
  SocketOrValue CoatRoughness;
  SocketOrValue CoatIOR;
  SocketOrValue CoatTint;
  SocketOrValue CoatNormal;
  SocketOrValue SheenColor;
  SocketOrValue SheenRoughness;
  SocketOrValue Anisotropic;
  SocketOrValue AnisoTangent;
  SocketOrValue SubsurfaceWeight;
  SocketOrValue EffectiveSSSRadius;
  SocketOrValue SubsurfaceAnisotropy;
  SocketOrValue EffectiveSSSIOR;
  SocketOrValue SubsurfaceMethod;
  SocketOrValue EmissionColor;
  SocketOrValue EmissionStrength;
  SocketOrValue Emission;
  SocketOrValue SurfaceMask;
  SocketOrValue PBRApproximate;
  SocketOrValue ShadingNormal;
  SocketOrValue GeometricNormal;
};

SocketOrValue read_input_float(ShaderNode *node, const char *socket_name, float fallback)
{
  ShaderInput *in = node->input(socket_name);
  if (in == nullptr) {
    return SocketOrValue::from_float(fallback);
  }
  if (in->link != nullptr) {
    return SocketOrValue::from_output(in->link);
  }
  if (in->type() == SocketType::INT) {
    return SocketOrValue::from_float(float(node->get_int(in->socket_type)));
  }
  if (in->type() == SocketType::BOOLEAN) {
    return SocketOrValue::from_float(node->get_bool(in->socket_type) ? 1.0f : 0.0f);
  }
  return SocketOrValue::from_float(node->get_float(in->socket_type));
}

SocketOrValue read_input_color(ShaderNode *node, const char *socket_name, float3 fallback)
{
  ShaderInput *in = node->input(socket_name);
  if (in == nullptr) {
    return SocketOrValue::from_color(fallback);
  }
  if (in->link != nullptr) {
    return SocketOrValue::from_output(in->link);
  }
  return SocketOrValue::from_color(node->get_float3(in->socket_type));
}

void feed_socket(ShaderGraph *graph, const SocketOrValue &val, ShaderInput *dst)
{
  if (dst == nullptr) {
    return;
  }
  if (val.link != nullptr) {
    graph->connect(val.link, dst);
  }
  else if (dst->type() == SocketType::FLOAT) {
    dst->set(val.scalar);
  }
  else {
    dst->set(val.color);
  }
}

SocketOrValue math_sv(ShaderGraph *graph,
                      NodeMathType op,
                      const SocketOrValue &a,
                      const SocketOrValue &b = SocketOrValue::from_float(0.0f),
                      bool has_b = true)
{
  if (a.link == nullptr && (!has_b || b.link == nullptr)) {
    const float fa = a.scalar;
    const float fb = b.scalar;
    switch (op) {
      case NODE_MATH_ADD:
        return SocketOrValue::from_float(fa + fb);
      case NODE_MATH_SUBTRACT:
        return SocketOrValue::from_float(fa - fb);
      case NODE_MATH_MULTIPLY:
        return SocketOrValue::from_float(fa * fb);
      case NODE_MATH_DIVIDE:
        return SocketOrValue::from_float(fabsf(fb) > 1e-12f ? (fa / fb) : 0.0f);
      case NODE_MATH_MINIMUM:
        return SocketOrValue::from_float(min(fa, fb));
      case NODE_MATH_MAXIMUM:
        return SocketOrValue::from_float(max(fa, fb));
      case NODE_MATH_SQRT:
        return SocketOrValue::from_float(sqrtf(max(fa, 0.0f)));
      case NODE_MATH_LESS_THAN:
        return SocketOrValue::from_float(fa < fb ? 1.0f : 0.0f);
      case NODE_MATH_GREATER_THAN:
        return SocketOrValue::from_float(fa > fb ? 1.0f : 0.0f);
      default:
        break;
    }
  }
  MathNode *node = graph->create_node<MathNode>();
  node->set_math_type(op);
  feed_socket(graph, a, node->input("Value1"));
  if (has_b) {
    feed_socket(graph, b, node->input("Value2"));
  }
  return SocketOrValue::from_output(node->output("Value"));
}

SocketOrValue clamp_sv(ShaderGraph *graph, const SocketOrValue &x, float lo, float hi)
{
  if (x.link == nullptr) {
    return SocketOrValue::from_float(clamp(x.scalar, lo, hi));
  }
  return math_sv(graph,
                 NODE_MATH_MINIMUM,
                 SocketOrValue::from_float(hi),
                 math_sv(graph, NODE_MATH_MAXIMUM, SocketOrValue::from_float(lo), x));
}

SocketOrValue vec3_scale_nonneg_sv(ShaderGraph *graph,
                                   const SocketOrValue &vec,
                                   const SocketOrValue &scalar)
{
  if (scalar.link == nullptr && scalar.scalar <= 0.0f) {
    return SocketOrValue::from_color(zero_float3());
  }
  if (vec.link == nullptr && scalar.link == nullptr) {
    const float s = max(scalar.scalar, 0.0f);
    return SocketOrValue::from_color(make_float3(
        max(vec.color.x, 0.0f) * s, max(vec.color.y, 0.0f) * s, max(vec.color.z, 0.0f) * s));
  }
  SocketOrValue s_nonneg = math_sv(
      graph, NODE_MATH_MAXIMUM, SocketOrValue::from_float(0.0f), scalar);
  VectorMathNode *vmax = graph->create_node<VectorMathNode>();
  vmax->set_math_type(NODE_VECTOR_MATH_MAXIMUM);
  feed_socket(graph, vec, vmax->input("Vector1"));
  feed_socket(graph, SocketOrValue::from_color(zero_float3()), vmax->input("Vector2"));

  VectorMathNode *vscale = graph->create_node<VectorMathNode>();
  vscale->set_math_type(NODE_VECTOR_MATH_SCALE);
  graph->connect(vmax->output("Vector"), vscale->input("Vector1"));
  feed_socket(graph, s_nonneg, vscale->input("Scale"));
  return SocketOrValue::from_output(vscale->output("Vector"));
}

SocketOrValue vec3_add_sv(ShaderGraph *graph, const SocketOrValue &a, const SocketOrValue &b)
{
  if (a.link == nullptr && b.link == nullptr) {
    return SocketOrValue::from_color(a.color + b.color);
  }
  if (a.link == nullptr && is_zero(a.color)) {
    return b;
  }
  if (b.link == nullptr && is_zero(b.color)) {
    return a;
  }
  VectorMathNode *vadd = graph->create_node<VectorMathNode>();
  vadd->set_math_type(NODE_VECTOR_MATH_ADD);
  feed_socket(graph, a, vadd->input("Vector1"));
  feed_socket(graph, b, vadd->input("Vector2"));
  return SocketOrValue::from_output(vadd->output("Vector"));
}

SocketOrValue compute_effective_eta_sv(ShaderGraph *graph,
                                       const SocketOrValue &ior,
                                       const SocketOrValue &spec_level)
{
  if (spec_level.link == nullptr && fabsf(spec_level.scalar - 0.5f) < 1e-6f) {
    return ior;
  }
  if (ior.link == nullptr && spec_level.link == nullptr) {
    const float eta = ior.scalar;
    const float lvl = max(spec_level.scalar, 0.0f);
    const float r = (eta - 1.0f) / max(eta + 1.0f, 1e-6f);
    const float f0 = clamp(r * r * 2.0f * lvl, 0.0f, 0.9999f);
    const float s = sqrtf(f0);
    const float out = (1.0f + s) / max(1.0f - s, 1e-4f);
    return SocketOrValue::from_float((eta < 1.0f) ? (1.0f / out) : out);
  }
  SocketOrValue num = math_sv(graph, NODE_MATH_SUBTRACT, ior, SocketOrValue::from_float(1.0f));
  SocketOrValue den = math_sv(graph,
                              NODE_MATH_MAXIMUM,
                              SocketOrValue::from_float(1e-4f),
                              math_sv(graph, NODE_MATH_ADD, ior, SocketOrValue::from_float(1.0f)));
  SocketOrValue ratio = math_sv(graph, NODE_MATH_DIVIDE, num, den);
  SocketOrValue f0_base = math_sv(graph, NODE_MATH_MULTIPLY, ratio, ratio);
  SocketOrValue lvl_pos = math_sv(
      graph, NODE_MATH_MAXIMUM, SocketOrValue::from_float(0.0f), spec_level);
  SocketOrValue f0 = clamp_sv(
      graph,
      math_sv(graph,
              NODE_MATH_MULTIPLY,
              f0_base,
              math_sv(graph, NODE_MATH_MULTIPLY, SocketOrValue::from_float(2.0f), lvl_pos)),
      0.0f,
      0.9999f);
  SocketOrValue sf0 = math_sv(graph, NODE_MATH_SQRT, f0, SocketOrValue::from_float(0.0f), false);
  /* The sign of the amplitude matters for relative IOR below one. The
   * constant and linked paths must have the same convention. */
  const auto below_one = math_sv(graph, NODE_MATH_LESS_THAN, ior, SocketOrValue::from_float(1.0f));
  const auto sign = math_sv(
      graph,
      NODE_MATH_SUBTRACT,
      SocketOrValue::from_float(1.0f),
      math_sv(graph, NODE_MATH_MULTIPLY, SocketOrValue::from_float(2.0f), below_one));
  sf0 = math_sv(graph, NODE_MATH_MULTIPLY, sf0, sign);
  return math_sv(
      graph,
      NODE_MATH_DIVIDE,
      math_sv(graph, NODE_MATH_ADD, SocketOrValue::from_float(1.0f), sf0),
      math_sv(graph,
              NODE_MATH_MAXIMUM,
              SocketOrValue::from_float(1e-4f),
              math_sv(graph, NODE_MATH_SUBTRACT, SocketOrValue::from_float(1.0f), sf0)));
}

SocketOrValue compute_aniso_tangent_sv(ShaderGraph *graph,
                                       const SocketOrValue &aniso,
                                       const SocketOrValue &rotation,
                                       ShaderInput *tangent_input,
                                       const SocketOrValue &shading_normal)
{
  if (aniso.link == nullptr && aniso.scalar <= 0.0f) {
    return SocketOrValue::from_color(zero_float3());
  }
  SocketOrValue aniso_clamped = clamp_sv(graph, aniso, 0.0f, 1.0f);
  SocketOrValue t_vec;
  if (tangent_input != nullptr && tangent_input->link != nullptr) {
    t_vec = SocketOrValue::from_output(tangent_input->link);
  }
  else {
    TangentNode *tan_node = graph->create_node<TangentNode>();
    tan_node->set_direction_type(NODE_TANGENT_RADIAL);
    tan_node->set_axis(NODE_TANGENT_AXIS_Z);
    t_vec = SocketOrValue::from_output(tan_node->output("Tangent"));
  }
  if (rotation.link != nullptr || fabsf(rotation.scalar) > 1e-6f) {
    VectorRotateNode *rot = graph->create_node<VectorRotateNode>();
    rot->set_rotate_type(NODE_VECTOR_ROTATE_TYPE_AXIS);
    feed_socket(graph, t_vec, rot->input("Vector"));
    feed_socket(graph, SocketOrValue::from_color(zero_float3()), rot->input("Center"));
    feed_socket(graph, shading_normal, rot->input("Axis"));
    SocketOrValue ang = math_sv(
        graph, NODE_MATH_MULTIPLY, rotation, SocketOrValue::from_float(M_2PI_F));
    feed_socket(graph, ang, rot->input("Angle"));
    t_vec = SocketOrValue::from_output(rot->output("Vector"));
  }
  VectorMathNode *vnorm = graph->create_node<VectorMathNode>();
  vnorm->set_math_type(NODE_VECTOR_MATH_NORMALIZE);
  feed_socket(graph, t_vec, vnorm->input("Vector1"));

  VectorMathNode *vscale = graph->create_node<VectorMathNode>();
  vscale->set_math_type(NODE_VECTOR_MATH_SCALE);
  graph->connect(vnorm->output("Vector"), vscale->input("Vector1"));
  feed_socket(graph, aniso_clamped, vscale->input("Scale"));
  return SocketOrValue::from_output(vscale->output("Vector"));
}

float sss_method_to_code(ClosureType method)
{
  switch (method) {
    case CLOSURE_BSSRDF_BURLEY_ID:
      return 0.0f;
    case CLOSURE_BSSRDF_RANDOM_WALK_ID:
      return 1.0f / 3.0f;
    case CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID:
      return 2.0f / 3.0f;
    case CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID:
      return 1.0f;
    default:
      return 1.0f / 3.0f;
  }
}

SocketOrValue mix_sv(ShaderGraph *graph,
                     const SocketOrValue &a,
                     const SocketOrValue &b,
                     const SocketOrValue &fac,
                     bool is_color)
{
  if (a.link != nullptr && a.link == b.link) {
    return a;
  }
  if (fac.link == nullptr) {
    const float f = saturatef(fac.scalar);
    if (f <= 0.0f) {
      return a;
    }
    if (f >= 1.0f) {
      return b;
    }
    if (a.link == nullptr && b.link == nullptr) {
      if (is_color) {
        return SocketOrValue::from_color(a.color * (1.0f - f) + b.color * f);
      }
      return SocketOrValue::from_float(a.scalar * (1.0f - f) + b.scalar * f);
    }
  }
  if (a.link == nullptr && b.link == nullptr) {
    if (is_color && isequal(a.color, b.color)) {
      return a;
    }
    if (!is_color && fabsf(a.scalar - b.scalar) < 1e-7f) {
      return a;
    }
  }
  if (is_color) {
    MixColorNode *mix = graph->create_node<MixColorNode>();
    mix->set_blend_type(NODE_MIX_BLEND);
    mix->set_use_clamp(true);
    mix->set_use_clamp_result(false);
    feed_socket(graph, fac, mix->input("Factor"));
    feed_socket(graph, a, mix->input("A"));
    feed_socket(graph, b, mix->input("B"));
    return SocketOrValue::from_output(mix->output("Result"));
  }
  MixFloatNode *mix = graph->create_node<MixFloatNode>();
  mix->set_use_clamp(true);
  feed_socket(graph, fac, mix->input("Factor"));
  feed_socket(graph, a, mix->input("A"));
  feed_socket(graph, b, mix->input("B"));
  return SocketOrValue::from_output(mix->output("Result"));
}

PbrValues make_default_pbr(ShaderGraph *graph)
{
  GeometryNode *geo = graph->create_node<GeometryNode>();
  PbrValues v;
  v.BaseColor = SocketOrValue::from_color(zero_float3());
  v.Roughness = SocketOrValue::from_float(0.5f);
  v.Metallic = SocketOrValue::from_float(0.0f);
  v.IOR = SocketOrValue::from_float(1.5f);
  v.Transmission = SocketOrValue::from_float(0.0f);
  v.SpecularIORLevel = SocketOrValue::from_float(0.5f);
  v.SpecularTint = SocketOrValue::from_color(one_float3());
  v.DiffuseRoughness = SocketOrValue::from_float(0.0f);
  v.SurfaceAlpha = SocketOrValue::from_float(1.0f);
  v.ThinWall = SocketOrValue::from_float(0.0f);
  v.DispersionInvAbbe = SocketOrValue::from_float(0.0f);
  v.ThinFilmThickness = SocketOrValue::from_float(0.0f);
  v.ThinFilmIOR = SocketOrValue::from_float(0.0f);
  v.CoatWeight = SocketOrValue::from_float(0.0f);
  v.CoatRoughness = SocketOrValue::from_float(0.03f);
  v.CoatIOR = SocketOrValue::from_float(1.5f);
  v.CoatTint = SocketOrValue::from_color(one_float3());
  v.SheenColor = SocketOrValue::from_color(zero_float3());
  v.SheenRoughness = SocketOrValue::from_float(0.5f);
  v.Anisotropic = SocketOrValue::from_float(0.0f);
  v.AnisoTangent = SocketOrValue::from_color(zero_float3());
  v.SubsurfaceWeight = SocketOrValue::from_float(0.0f);
  v.EffectiveSSSRadius = SocketOrValue::from_color(zero_float3());
  v.SubsurfaceAnisotropy = SocketOrValue::from_float(0.0f);
  v.EffectiveSSSIOR = SocketOrValue::from_float(1.5f);
  v.SubsurfaceMethod = SocketOrValue::from_float(1.0f / 3.0f);
  v.EmissionColor = SocketOrValue::from_color(zero_float3());
  v.EmissionStrength = SocketOrValue::from_float(0.0f);
  v.Emission = SocketOrValue::from_color(zero_float3());
  v.SurfaceMask = SocketOrValue::from_float(1.0f);
  v.PBRApproximate = SocketOrValue::from_float(0.0f);
  v.ShadingNormal = SocketOrValue::from_output(geo->output("Normal"));
  v.CoatNormal = v.ShadingNormal;
  v.GeometricNormal = SocketOrValue::from_output(geo->output("True Normal"));
  return v;
}

enum class Layout { COMMON, LEGACY, FULL };

struct MaterialField {
  const char *name;
  PassType type;
  SocketOrValue PbrValues::*value;
  Layout layout;
  /* Scale radiance and lobe weights by their original closure fraction. */
  bool weighted = false;
};

constexpr MaterialField material_fields[] = {
#define COMMON(field, type) {#field, PASS_AOV_##type, &PbrValues::field, Layout::COMMON}
#define LEGACY(field, type) {#field, PASS_AOV_##type, &PbrValues::field, Layout::LEGACY}
#define FULL(field, type) {#field, PASS_AOV_##type, &PbrValues::field, Layout::FULL}
    COMMON(BaseColor, COLOR),
    COMMON(Roughness, VALUE),
    {"Metallic", PASS_AOV_VALUE, &PbrValues::Metallic, Layout::COMMON, true},
    COMMON(IOR, VALUE),
    {"Transmission", PASS_AOV_VALUE, &PbrValues::Transmission, Layout::COMMON, true},
    COMMON(SpecularIORLevel, VALUE),
    COMMON(SurfaceAlpha, VALUE),
    {"CoatWeight", PASS_AOV_VALUE, &PbrValues::CoatWeight, Layout::COMMON, true},
    COMMON(CoatRoughness, VALUE),
    {"SubsurfaceWeight", PASS_AOV_VALUE, &PbrValues::SubsurfaceWeight, Layout::COMMON, true},
    COMMON(SurfaceMask, VALUE),
    COMMON(ShadingNormal, COLOR),
    COMMON(GeometricNormal, COLOR),
    {"Emission", PASS_AOV_COLOR, &PbrValues::Emission, Layout::FULL, true},
    FULL(DiffuseRoughness, VALUE),
    FULL(ThinWall, VALUE),
    FULL(DispersionInvAbbe, VALUE),
    FULL(ThinFilmThickness, VALUE),
    FULL(ThinFilmIOR, VALUE),
    FULL(SpecularTint, COLOR),
    FULL(CoatIOR, VALUE),
    FULL(CoatTint, COLOR),
    FULL(CoatNormal, COLOR),
    {"SheenColor", PASS_AOV_COLOR, &PbrValues::SheenColor, Layout::FULL, true},
    FULL(SheenRoughness, VALUE),
    FULL(AnisoTangent, COLOR),
    FULL(EffectiveSSSRadius, COLOR),
    FULL(SubsurfaceAnisotropy, VALUE),
    FULL(EffectiveSSSIOR, VALUE),
    FULL(SubsurfaceMethod, VALUE),
    LEGACY(Anisotropic, VALUE),
    LEGACY(EmissionColor, COLOR),
    {"EmissionStrength", PASS_AOV_VALUE, &PbrValues::EmissionStrength, Layout::LEGACY, true},
    LEGACY(PBRApproximate, VALUE),
#undef COMMON
#undef LEGACY
#undef FULL
};

PbrValues mix_pbr_values(ShaderGraph *graph,
                         const PbrValues &a,
                         const PbrValues &b,
                         const SocketOrValue &factor,
                         bool add_emissions)
{
  /* Material parameters are conditional on the non-transparent lobes. Using the
   * shader factor directly would tint even a pure red cutout with white from the
   * Transparent BSDF. Keep opacity as an independent, unnormalized channel. */
  const auto f = clamp_sv(graph, factor, 0.0f, 1.0f);
  const auto alpha = mix_sv(graph, a.SurfaceAlpha, b.SurfaceAlpha, f, false);
  SocketOrValue fac = f;
  if (a.SurfaceAlpha.link || b.SurfaceAlpha.link || a.SurfaceAlpha.scalar != b.SurfaceAlpha.scalar)
  {
    if (!a.SurfaceAlpha.link && a.SurfaceAlpha.scalar == 0.0f) {
      fac = SocketOrValue::from_float(1.0f);
    }
    else if (!b.SurfaceAlpha.link && b.SurfaceAlpha.scalar == 0.0f) {
      fac = SocketOrValue::from_float(0.0f);
    }
    else {
      fac = math_sv(
          graph, NODE_MATH_DIVIDE, math_sv(graph, NODE_MATH_MULTIPLY, b.SurfaceAlpha, f), alpha);
    }
  }
  /* Keep the original shader factor for lobe weights and emitted radiance.
   * A trace of Translucent in a steam card must not become full transmission. */
  PbrValues v;
  for (const MaterialField &field : material_fields) {
    const auto member = field.value;
    if (member == &PbrValues::SurfaceAlpha) {
      v.*member = alpha;
    }
    else if (member == &PbrValues::PBRApproximate) {
      v.*member = SocketOrValue::from_float(1.0f);
    }
    else if (add_emissions && member == &PbrValues::Emission) {
      v.*member = vec3_add_sv(graph, a.Emission, b.Emission);
    }
    else {
      v.*member = mix_sv(
          graph, a.*member, b.*member, field.weighted ? f : fac, field.type == PASS_AOV_COLOR);
    }
  }
  return v;
}

/* Normal-incidence reflectance of a physical conductor. The F82 Base Color socket
 * is inactive in this mode. Use vector nodes so textured n and k work as well. */
SocketOrValue conductor_reflectance(ShaderGraph *graph, ShaderNode *node)
{
  const auto op =
      [graph](NodeVectorMathType type, const SocketOrValue &a, const SocketOrValue &b) {
        VectorMathNode *math = graph->create_node<VectorMathNode>();
        math->set_math_type(type);
        feed_socket(graph, a, math->input("Vector1"));
        feed_socket(graph, b, math->input("Vector2"));
        return SocketOrValue::from_output(math->output("Vector"));
      };
  const auto zero = SocketOrValue::from_color(zero_float3());
  const auto one = SocketOrValue::from_color(one_float3());
  const auto n = op(NODE_VECTOR_MATH_MAXIMUM, read_input_color(node, "IOR", one_float3()), zero);
  const auto k = op(
      NODE_VECTOR_MATH_MAXIMUM, read_input_color(node, "Extinction", zero_float3()), zero);
  const auto k2 = op(NODE_VECTOR_MATH_MULTIPLY, k, k);
  const auto norm2 = [&](const SocketOrValue &x) {
    return op(NODE_VECTOR_MATH_ADD, op(NODE_VECTOR_MATH_MULTIPLY, x, x), k2);
  };
  return op(NODE_VECTOR_MATH_DIVIDE,
            norm2(op(NODE_VECTOR_MATH_SUBTRACT, n, one)),
            norm2(op(NODE_VECTOR_MATH_ADD, n, one)));
}

void extract_thin_film(ShaderGraph *graph, ShaderNode *node, PbrValues &v)
{
  v.ThinFilmThickness = math_sv(graph,
                                NODE_MATH_MAXIMUM,
                                SocketOrValue::from_float(0.0f),
                                read_input_float(node, "Thin Film Thickness", 0.0f));
  const auto ior = math_sv(graph,
                           NODE_MATH_MAXIMUM,
                           SocketOrValue::from_float(1e-5f),
                           read_input_float(node, "Thin Film IOR", 1.33f));
  const auto has_film = math_sv(graph,
                                NODE_MATH_GREATER_THAN,
                                v.ThinFilmThickness,
                                SocketOrValue::from_float(THINFILM_THICKNESS_CUTOFF));
  v.ThinFilmIOR = math_sv(graph, NODE_MATH_MULTIPLY, ior, has_film);
}

class MaterialExtractor {
 public:
  explicit MaterialExtractor(ShaderGraph *graph) : graph(graph), defaults(make_default_pbr(graph))
  {
  }

  /* A closure graph is a DAG. Memoize shared branches instead of expanding its
   * paths exponentially or dropping data at an arbitrary recursion depth. */
  const PbrValues &extract(ShaderInput *input)
  {
    ShaderNode *node = input && input->link ? input->link->parent : nullptr;
    auto [it, inserted] = cache.try_emplace(node, defaults);
    PbrValues &v = it->second;
    if (!inserted) {
      return v;
    }
    if (node == nullptr) {
      v.SurfaceAlpha = SocketOrValue::from_float(0.0f);
      v.SurfaceMask = SocketOrValue::from_float(0.0f);
    }
    else if (dynamic_cast<MixClosureNode *>(node) || dynamic_cast<AddClosureNode *>(node)) {
      const bool add = dynamic_cast<AddClosureNode *>(node) != nullptr;
      const auto fac = add ? SocketOrValue::from_float(0.5f) : read_input_float(node, "Fac", 0.5f);
      const auto &a = extract(node->input("Closure1"));
      const auto &b = extract(node->input("Closure2"));
      v = mix_pbr_values(graph, a, b, fac, add);
    }
    else {
      extract_leaf(node, v);
    }
    return v;
  }

 private:
  ShaderGraph *graph;
  const PbrValues defaults;
  std::unordered_map<ShaderNode *, PbrValues> cache;

  void extract_leaf(ShaderNode *node, PbrValues &v)
  {
    /* Extract shading normal if present and linked on the BSDF node. */
    if (ShaderInput *n_in = node->input("Normal")) {
      if (n_in->link != nullptr) {
        v.ShadingNormal = SocketOrValue::from_output(n_in->link);
        v.CoatNormal = v.ShadingNormal;
      }
    }

    if (auto *principled = dynamic_cast<PrincipledBsdfNode *>(node)) {
      v.BaseColor = read_input_color(node, "Base Color", make_float3(0.8f, 0.8f, 0.8f));
      v.Roughness = read_input_float(node, "Roughness", 0.5f);
      v.Metallic = read_input_float(node, "Metallic", 0.0f);
      v.IOR = read_input_float(node, "IOR", 1.5f);
      v.Transmission = read_input_float(node, "Transmission Weight", 0.0f);
      v.SpecularIORLevel = read_input_float(node, "Specular IOR Level", 0.5f);
      v.SurfaceAlpha = clamp_sv(graph, read_input_float(node, "Alpha", 1.0f), 0.0f, 1.0f);
      v.CoatWeight = read_input_float(node, "Coat Weight", 0.0f);
      v.CoatRoughness = read_input_float(node, "Coat Roughness", 0.03f);
      v.Anisotropic = read_input_float(node, "Anisotropic", 0.0f);
      v.SubsurfaceWeight = read_input_float(node, "Subsurface Weight", 0.0f);
      v.EmissionColor = read_input_color(node, "Emission Color", one_float3());
      v.EmissionStrength = read_input_float(node, "Emission Strength", 0.0f);

      v.SpecularTint = read_input_color(node, "Specular Tint", one_float3());
      v.DiffuseRoughness = read_input_float(node, "Diffuse Roughness", 0.0f);
      v.ThinWall = read_input_float(node, "Thin Wall", 0.0f);
      v.CoatIOR = read_input_float(node, "Coat IOR", 1.5f);
      v.CoatTint = read_input_color(node, "Coat Tint", one_float3());
      v.SheenRoughness = read_input_float(node, "Sheen Roughness", 0.5f);
      v.SubsurfaceAnisotropy = read_input_float(node, "Subsurface Anisotropy", 0.0f);

      /* 1. Compressed Emission = max(EmissionColor, 0) * max(EmissionStrength, 0) */
      v.Emission = vec3_scale_nonneg_sv(graph, v.EmissionColor, v.EmissionStrength);

      /* 2. Compressed DispersionInvAbbe = saturate(scale) / max(abbe, 1e-4) * (abbe > 0) */
      SocketOrValue d_scale = clamp_sv(
          graph, read_input_float(node, "Transmission Dispersion Scale", 0.0f), 0.0f, 1.0f);
      SocketOrValue d_abbe = read_input_float(node, "Transmission Dispersion Abbe Number", 20.0f);
      if ((d_scale.link == nullptr && d_scale.scalar <= 0.0f) ||
          (d_abbe.link == nullptr && d_abbe.scalar <= 0.0f))
      {
        v.DispersionInvAbbe = SocketOrValue::from_float(0.0f);
      }
      else {
        SocketOrValue abbe_pos = math_sv(
            graph, NODE_MATH_GREATER_THAN, d_abbe, SocketOrValue::from_float(0.0f));
        SocketOrValue inv_a = math_sv(
            graph,
            NODE_MATH_DIVIDE,
            d_scale,
            math_sv(graph, NODE_MATH_MAXIMUM, SocketOrValue::from_float(1e-4f), d_abbe));
        v.DispersionInvAbbe = math_sv(graph, NODE_MATH_MULTIPLY, inv_a, abbe_pos);
      }

      extract_thin_film(graph, node, v);

      /* 4. Coat Normal (defaults to ShadingNormal when unlinked) */
      if (ShaderInput *cn_in = node->input("Coat Normal")) {
        if (cn_in->link != nullptr) {
          v.CoatNormal = SocketOrValue::from_output(cn_in->link);
        }
      }

      /* 5. Compressed SheenColor = max(SheenTint, 0) * max(SheenWeight, 0) */
      v.SheenColor = vec3_scale_nonneg_sv(graph,
                                          read_input_color(node, "Sheen Tint", one_float3()),
                                          read_input_float(node, "Sheen Weight", 0.0f));

      /* 6. Compressed AnisoTangent = clamp(Anisotropic, 0, 1) * normalize(rotate(T, N, rot*2pi))
       */
      v.AnisoTangent = compute_aniso_tangent_sv(
          graph,
          v.Anisotropic,
          read_input_float(node, "Anisotropic Rotation", 0.0f),
          node->input("Tangent"),
          v.ShadingNormal);

      /* 7. Compressed Subsurface */
      const ClosureType sss_method = principled->get_subsurface_method();
      v.SubsurfaceMethod = SocketOrValue::from_float(sss_method_to_code(sss_method));
      /* Evaluate the enable mask per shading point. The weight controls the
       * lobe contribution, never the scattering distance of an active lobe. */
      const auto active = math_sv(
          graph, NODE_MATH_GREATER_THAN, v.SubsurfaceWeight, SocketOrValue::from_float(0.0f));
      const auto scale = read_input_float(node, "Subsurface Scale", 0.005f);
      v.EffectiveSSSRadius = vec3_scale_nonneg_sv(
          graph,
          read_input_color(node, "Subsurface Radius", make_float3(1.0f, 0.2f, 0.1f)),
          math_sv(graph, NODE_MATH_MULTIPLY, scale, active));
      if (sss_method == CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID) {
        v.EffectiveSSSIOR = read_input_float(node, "Subsurface IOR", 1.4f);
      }
      else {
        v.EffectiveSSSIOR = compute_effective_eta_sv(graph, v.IOR, v.SpecularIORLevel);
      }
      return;
    }

    /* Non-Principled closures are an approximation in the fixed input schema.
     * Start with the actual sockets common to all colored closures, including Toon,
     * Hair, Ray Portal and Background. Metallic IOR is a vector, never a scalar. */
    v.PBRApproximate = SocketOrValue::from_float(1.0f);
    v.BaseColor = read_input_color(node, "Color", zero_float3());
    v.Roughness = read_input_float(node, "Roughness", 0.5f);
    if (ShaderInput *ior = node->input("IOR"); ior && ior->type() == SocketType::FLOAT) {
      v.IOR = read_input_float(node, "IOR", 1.5f);
      v.EffectiveSSSIOR = v.IOR;
    }

    if (dynamic_cast<DiffuseBsdfNode *>(node)) {
      v.DiffuseRoughness = v.Roughness;
    }
    else if (dynamic_cast<HairBsdfNode *>(node)) {
      v.Roughness = read_input_float(node, "RoughnessU", 0.2f);
    }
    else if (dynamic_cast<GlossyBsdfNode *>(node) || dynamic_cast<MetallicBsdfNode *>(node) ||
             dynamic_cast<GlassBsdfNode *>(node))
    {
      if (auto *metallic = dynamic_cast<MetallicBsdfNode *>(node)) {
        v.BaseColor = metallic->get_fresnel_type() == CLOSURE_BSDF_PHYSICAL_CONDUCTOR ?
                          conductor_reflectance(graph, node) :
                          read_input_color(node, "Base Color", zero_float3());
        extract_thin_film(graph, node, v);
      }
      if (dynamic_cast<GlassBsdfNode *>(node)) {
        v.Transmission = SocketOrValue::from_float(1.0f);
        extract_thin_film(graph, node, v);
      }
      else {
        v.Metallic = SocketOrValue::from_float(1.0f);
      }
      v.Anisotropic = read_input_float(node, "Anisotropy", 0.0f);
      v.AnisoTangent = compute_aniso_tangent_sv(graph,
                                                v.Anisotropic,
                                                read_input_float(node, "Rotation", 0.0f),
                                                node->input("Tangent"),
                                                v.ShadingNormal);
    }
    else if (dynamic_cast<RefractionBsdfNode *>(node) || dynamic_cast<TranslucentBsdfNode *>(node))
    {
      v.Transmission = SocketOrValue::from_float(1.0f);
    }
    else if (dynamic_cast<TransparentBsdfNode *>(node)) {
      v.SurfaceAlpha = SocketOrValue::from_float(0.0f);
    }
    else if (dynamic_cast<HoldoutNode *>(node)) {
      v.SurfaceAlpha = SocketOrValue::from_float(0.0f);
      v.SurfaceMask = SocketOrValue::from_float(0.0f);
    }
    else if (dynamic_cast<SheenBsdfNode *>(node)) {
      v.SheenColor = v.BaseColor;
      v.SheenRoughness = v.Roughness;
    }
    else if (auto *sss_node = dynamic_cast<SubsurfaceScatteringNode *>(node)) {
      v.SubsurfaceWeight = SocketOrValue::from_float(1.0f);
      v.SubsurfaceMethod = SocketOrValue::from_float(sss_method_to_code(sss_node->get_method()));
      v.SubsurfaceAnisotropy = read_input_float(node, "Anisotropy", 0.0f);
      v.EffectiveSSSRadius = vec3_scale_nonneg_sv(
          graph,
          read_input_color(node, "Radius", make_float3(1.0f, 0.2f, 0.1f)),
          read_input_float(node, "Scale", 0.005f));
    }
    else if (dynamic_cast<EmissionNode *>(node) || dynamic_cast<BackgroundNode *>(node)) {
      v.EmissionColor = v.BaseColor;
      v.EmissionStrength = read_input_float(node, "Strength", 1.0f);
      v.Emission = vec3_scale_nonneg_sv(graph, v.EmissionColor, v.EmissionStrength);
    }
  }
};

}  // namespace

void pass2path_add_material_passes(std::vector<Pass2PathPass> &passes, const bool full_bsdf)
{
  const Layout layout = full_bsdf ? Layout::FULL : Layout::LEGACY;
  for (const MaterialField &field : material_fields) {
    if (field.layout == Layout::COMMON || field.layout == layout) {
      passes.push_back({field.name, field.type, field.type == PASS_AOV_COLOR ? 3 : 1});
    }
  }
}

bool pass2path_material_output(const char *name)
{
  for (const MaterialField &field : material_fields) {
    if (strcmp(name, field.name) == 0) {
      return true;
    }
  }
  return false;
}

void pass2path_add_material_outputs(Scene *scene, ShaderGraph *graph)
{
  /* The graph must have proxies removed, but still contain the original BSDF links.
   * Simplification disconnects gated inputs and lowers Bump into derivative taps. */
  assert(!graph->simplified && !graph->finalized);
  ShaderInput *surface = graph->output()->input("Surface");
  if (!surface->link) {
    return;
  }
  const PbrValues values = MaterialExtractor(graph).extract(surface);
  for (const MaterialField &field : material_fields) {
    bool color;
    if (scene->film->get_aov_offset(scene, field.name, color) == -1) {
      continue;
    }
    if (color != (field.type == PASS_AOV_COLOR)) {
      continue;
    }
    OutputAOVNode *aov = graph->create_node<OutputAOVNode>();
    aov->set_name(ustring(field.name));
    aov->needs_surface = false;
    feed_socket(graph, values.*field.value, aov->input(color ? "Color" : "Value"));
  }
}

CCL_NAMESPACE_END
