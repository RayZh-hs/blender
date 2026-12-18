/* SPDX-FileCopyrightText: 2026 Pass2Path Team
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "blender/pass2path_capture.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "DNA_camera_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_userdef_types.h"
#include "DNA_view3d_types.h"

#include "DEG_depsgraph_query.hh"

#include "RE_engine.h"

#include "RNA_prototypes.hh"
#include "RNA_access.hh"

#include "blender/device.h"
#include "blender/session.h"
#include "blender/sync.h"
#include "blender/util.h"

#include "device/device.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/image.h"
#include "scene/integrator.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "session/output_driver.h"
#include "session/session.h"

#include "util/math.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

void *pylong_as_ptr_or_null(PyObject *obj)
{
  if (obj == nullptr || obj == Py_None) {
    return nullptr;
  }
  return PyLong_AsVoidPtr(obj);
}

struct CapturedPass {
  int width = 0;
  int height = 0;
  int channels = 0;
  std::vector<float> pixels;
};

struct PassRequest {
  const char *name;
  PassType type;
  int channels;
};

class MemoryOutputDriver : public OutputDriver {
 public:
  explicit MemoryOutputDriver(std::vector<PassRequest> requests) : requests_(std::move(requests)) {}

  void write_render_tile(const Tile &tile) override
  {
    const int w = tile.size.x;
    const int h = tile.size.y;
    if (w <= 0 || h <= 0) {
      return;
    }
    for (const PassRequest &req : requests_) {
      CapturedPass &dst = captured[req.name];
      dst.width = w;
      dst.height = h;
      dst.channels = req.channels;
      dst.pixels.assign(size_t(w) * size_t(h) * size_t(req.channels), 0.0f);
      tile.get_pass_pixels(req.name, req.channels, dst.pixels.data());
    }
  }

  std::unordered_map<std::string, CapturedPass> captured;

 private:
  std::vector<PassRequest> requests_;
};

/* ---------------------------------------------------------------------------
 * In-memory Cycles ShaderGraph PBR AOV injector (mirrors Pass2Path pbr_aovs.py)
 * --------------------------------------------------------------------------- */

struct SocketOrValue {
  ShaderOutput *link = nullptr;
  float3 color = zero_float3();
  float scalar = 0.0f;
  bool is_color = false;

  static SocketOrValue from_float(float v)
  {
    SocketOrValue r;
    r.scalar = v;
    r.color = make_float3(v, v, v);
    r.is_color = false;
    return r;
  }

  static SocketOrValue from_color(float3 c)
  {
    SocketOrValue r;
    r.color = c;
    r.scalar = average(c);
    r.is_color = true;
    return r;
  }

  static SocketOrValue from_output(ShaderOutput *out, bool color)
  {
    SocketOrValue r;
    r.link = out;
    r.is_color = color;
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
  SocketOrValue SurfaceAlpha;
  SocketOrValue CoatWeight;
  SocketOrValue CoatRoughness;
  SocketOrValue Anisotropic;
  SocketOrValue SubsurfaceWeight;
  SocketOrValue EmissionColor;
  SocketOrValue EmissionStrength;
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
    return SocketOrValue::from_output(in->link, false);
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
    return SocketOrValue::from_output(in->link, true);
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

SocketOrValue mix_sv(ShaderGraph *graph,
                     const SocketOrValue &a,
                     const SocketOrValue &b,
                     const SocketOrValue &fac,
                     bool is_color)
{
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
  if (is_color) {
    MixColorNode *mix = graph->create_node<MixColorNode>();
    mix->set_blend_type(NODE_MIX_BLEND);
    mix->set_use_clamp(true);
    mix->set_use_clamp_result(false);
    feed_socket(graph, fac, mix->input("Factor"));
    feed_socket(graph, a, mix->input("A"));
    feed_socket(graph, b, mix->input("B"));
    return SocketOrValue::from_output(mix->output("Result"), true);
  }
  MixFloatNode *mix = graph->create_node<MixFloatNode>();
  mix->set_use_clamp(true);
  feed_socket(graph, fac, mix->input("Factor"));
  feed_socket(graph, a, mix->input("A"));
  feed_socket(graph, b, mix->input("B"));
  return SocketOrValue::from_output(mix->output("Result"), false);
}

PbrValues make_default_pbr(ShaderGraph *graph, GeometryNode *&geo)
{
  if (geo == nullptr) {
    geo = graph->create_node<GeometryNode>();
  }
  PbrValues v;
  v.BaseColor = SocketOrValue::from_color(zero_float3());
  v.Roughness = SocketOrValue::from_float(0.5f);
  v.Metallic = SocketOrValue::from_float(0.0f);
  v.IOR = SocketOrValue::from_float(1.5f);
  v.Transmission = SocketOrValue::from_float(0.0f);
  v.SpecularIORLevel = SocketOrValue::from_float(0.5f);
  v.SurfaceAlpha = SocketOrValue::from_float(1.0f);
  v.CoatWeight = SocketOrValue::from_float(0.0f);
  v.CoatRoughness = SocketOrValue::from_float(0.03f);
  v.Anisotropic = SocketOrValue::from_float(0.0f);
  v.SubsurfaceWeight = SocketOrValue::from_float(0.0f);
  v.EmissionColor = SocketOrValue::from_color(zero_float3());
  v.EmissionStrength = SocketOrValue::from_float(0.0f);
  v.SurfaceMask = SocketOrValue::from_float(1.0f);
  v.PBRApproximate = SocketOrValue::from_float(0.0f);
  v.ShadingNormal = SocketOrValue::from_output(geo->output("Normal"), true);
  v.GeometricNormal = SocketOrValue::from_output(geo->output("True Normal"), true);
  return v;
}

PbrValues extract_pbr_from_closure(ShaderGraph *graph,
                                   ShaderInput *closure_input,
                                   GeometryNode *&geo,
                                   int depth = 0)
{
  PbrValues v = make_default_pbr(graph, geo);
  if (closure_input == nullptr || closure_input->link == nullptr || depth > 32) {
    v.SurfaceAlpha = SocketOrValue::from_float(0.0f);
    v.SurfaceMask = SocketOrValue::from_float(0.0f);
    return v;
  }

  ShaderNode *node = closure_input->link->parent;
  if (node == nullptr) {
    return v;
  }

  if (auto *mix_node = dynamic_cast<MixClosureNode *>(node)) {
    SocketOrValue fac = read_input_float(mix_node, "Fac", 0.5f);
    PbrValues a = extract_pbr_from_closure(graph, mix_node->input("Closure1"), geo, depth + 1);
    PbrValues b = extract_pbr_from_closure(graph, mix_node->input("Closure2"), geo, depth + 1);
    v.BaseColor = mix_sv(graph, a.BaseColor, b.BaseColor, fac, true);
    v.Roughness = mix_sv(graph, a.Roughness, b.Roughness, fac, false);
    v.Metallic = mix_sv(graph, a.Metallic, b.Metallic, fac, false);
    v.IOR = mix_sv(graph, a.IOR, b.IOR, fac, false);
    v.Transmission = mix_sv(graph, a.Transmission, b.Transmission, fac, false);
    v.SpecularIORLevel = mix_sv(graph, a.SpecularIORLevel, b.SpecularIORLevel, fac, false);
    v.SurfaceAlpha = mix_sv(graph, a.SurfaceAlpha, b.SurfaceAlpha, fac, false);
    v.CoatWeight = mix_sv(graph, a.CoatWeight, b.CoatWeight, fac, false);
    v.CoatRoughness = mix_sv(graph, a.CoatRoughness, b.CoatRoughness, fac, false);
    v.Anisotropic = mix_sv(graph, a.Anisotropic, b.Anisotropic, fac, false);
    v.SubsurfaceWeight = mix_sv(graph, a.SubsurfaceWeight, b.SubsurfaceWeight, fac, false);
    v.EmissionColor = mix_sv(graph, a.EmissionColor, b.EmissionColor, fac, true);
    v.EmissionStrength = mix_sv(graph, a.EmissionStrength, b.EmissionStrength, fac, false);
    v.SurfaceMask = mix_sv(graph, a.SurfaceMask, b.SurfaceMask, fac, false);
    v.PBRApproximate = SocketOrValue::from_float(1.0f);
    v.ShadingNormal = mix_sv(graph, a.ShadingNormal, b.ShadingNormal, fac, true);
    v.GeometricNormal = mix_sv(graph, a.GeometricNormal, b.GeometricNormal, fac, true);
    return v;
  }

  if (auto *add_node = dynamic_cast<AddClosureNode *>(node)) {
    SocketOrValue fac = SocketOrValue::from_float(0.5f);
    PbrValues a = extract_pbr_from_closure(graph, add_node->input("Closure1"), geo, depth + 1);
    PbrValues b = extract_pbr_from_closure(graph, add_node->input("Closure2"), geo, depth + 1);
    v.BaseColor = mix_sv(graph, a.BaseColor, b.BaseColor, fac, true);
    v.Roughness = mix_sv(graph, a.Roughness, b.Roughness, fac, false);
    v.Metallic = mix_sv(graph, a.Metallic, b.Metallic, fac, false);
    v.IOR = mix_sv(graph, a.IOR, b.IOR, fac, false);
    v.Transmission = mix_sv(graph, a.Transmission, b.Transmission, fac, false);
    v.SpecularIORLevel = mix_sv(graph, a.SpecularIORLevel, b.SpecularIORLevel, fac, false);
    v.SurfaceAlpha = mix_sv(graph, a.SurfaceAlpha, b.SurfaceAlpha, fac, false);
    v.CoatWeight = mix_sv(graph, a.CoatWeight, b.CoatWeight, fac, false);
    v.CoatRoughness = mix_sv(graph, a.CoatRoughness, b.CoatRoughness, fac, false);
    v.Anisotropic = mix_sv(graph, a.Anisotropic, b.Anisotropic, fac, false);
    v.SubsurfaceWeight = mix_sv(graph, a.SubsurfaceWeight, b.SubsurfaceWeight, fac, false);
    v.EmissionColor = mix_sv(graph, a.EmissionColor, b.EmissionColor, fac, true);
    v.EmissionStrength = mix_sv(graph, a.EmissionStrength, b.EmissionStrength, fac, false);
    v.SurfaceMask = mix_sv(graph, a.SurfaceMask, b.SurfaceMask, fac, false);
    v.PBRApproximate = SocketOrValue::from_float(1.0f);
    v.ShadingNormal = mix_sv(graph, a.ShadingNormal, b.ShadingNormal, fac, true);
    v.GeometricNormal = mix_sv(graph, a.GeometricNormal, b.GeometricNormal, fac, true);
    return v;
  }

  /* Extract shading normal if present and linked on the BSDF node. */
  if (ShaderInput *n_in = node->input("Normal")) {
    if (n_in->link != nullptr) {
      v.ShadingNormal = SocketOrValue::from_output(n_in->link, true);
    }
  }

  if (dynamic_cast<PrincipledBsdfNode *>(node)) {
    v.BaseColor = read_input_color(node, "Base Color", make_float3(0.8f, 0.8f, 0.8f));
    v.Roughness = read_input_float(node, "Roughness", 0.5f);
    v.Metallic = read_input_float(node, "Metallic", 0.0f);
    v.IOR = read_input_float(node, "IOR", 1.5f);
    v.Transmission = read_input_float(node, "Transmission Weight", 0.0f);
    v.SpecularIORLevel = read_input_float(node, "Specular IOR Level", 0.5f);
    v.SurfaceAlpha = read_input_float(node, "Alpha", 1.0f);
    v.CoatWeight = read_input_float(node, "Coat Weight", 0.0f);
    v.CoatRoughness = read_input_float(node, "Coat Roughness", 0.03f);
    v.Anisotropic = read_input_float(node, "Anisotropic", 0.0f);
    v.SubsurfaceWeight = read_input_float(node, "Subsurface Weight", 0.0f);
    v.EmissionColor = read_input_color(node, "Emission Color", zero_float3());
    v.EmissionStrength = read_input_float(node, "Emission Strength", 0.0f);
    return v;
  }

  v.PBRApproximate = SocketOrValue::from_float(1.0f);

  if (dynamic_cast<DiffuseBsdfNode *>(node)) {
    v.BaseColor = read_input_color(node, "Color", make_float3(0.8f, 0.8f, 0.8f));
    v.Roughness = read_input_float(node, "Roughness", 0.5f);
  }
  else if (dynamic_cast<GlossyBsdfNode *>(node)) {
    v.BaseColor = read_input_color(node, "Color", make_float3(0.8f, 0.8f, 0.8f));
    v.Roughness = read_input_float(node, "Roughness", 0.5f);
    v.Anisotropic = read_input_float(node, "Anisotropy", 0.0f);
    v.Metallic = SocketOrValue::from_float(1.0f);
  }
  else if (dynamic_cast<MetallicBsdfNode *>(node)) {
    v.BaseColor = read_input_color(node, "Base Color", make_float3(0.617f, 0.577f, 0.540f));
    v.Roughness = read_input_float(node, "Roughness", 0.5f);
    v.Anisotropic = read_input_float(node, "Anisotropy", 0.0f);
    v.Metallic = SocketOrValue::from_float(1.0f);
  }
  else if (dynamic_cast<GlassBsdfNode *>(node) || dynamic_cast<RefractionBsdfNode *>(node)) {
    v.BaseColor = read_input_color(node, "Color", one_float3());
    v.Roughness = read_input_float(node, "Roughness", 0.0f);
    v.IOR = read_input_float(node, "IOR", 1.45f);
    v.Transmission = SocketOrValue::from_float(1.0f);
  }
  else if (dynamic_cast<TranslucentBsdfNode *>(node)) {
    v.BaseColor = read_input_color(node, "Color", make_float3(0.8f, 0.8f, 0.8f));
    v.Transmission = SocketOrValue::from_float(1.0f);
  }
  else if (dynamic_cast<TransparentBsdfNode *>(node)) {
    v.BaseColor = read_input_color(node, "Color", one_float3());
    v.SurfaceAlpha = SocketOrValue::from_float(0.0f);
  }
  else if (dynamic_cast<EmissionNode *>(node)) {
    v.BaseColor = read_input_color(node, "Color", one_float3());
    v.EmissionColor = v.BaseColor;
    v.EmissionStrength = read_input_float(node, "Strength", 1.0f);
  }

  return v;
}

void attach_aov(ShaderGraph *graph, const char *name, const SocketOrValue &val, bool is_color)
{
  OutputAOVNode *aov = graph->create_node<OutputAOVNode>();
  aov->set_name(ustring(name));
  feed_socket(graph, val, aov->input(is_color ? "Color" : "Value"));
}

bool shader_has_pbr_aovs(const Shader *shader)
{
  if (shader == nullptr || shader->graph == nullptr) {
    return true;
  }
  for (const ShaderNode *node : shader->graph->nodes) {
    if (const auto *aov = dynamic_cast<const OutputAOVNode *>(node)) {
      if (aov->get_name() == ustring("BaseColor")) {
        return true;
      }
    }
  }
  return false;
}

void inject_pbr_aovs_into_shader(Scene *scene, Shader *shader, bool is_default_surface)
{
  if (shader == nullptr || shader->graph == nullptr || shader_has_pbr_aovs(shader)) {
    return;
  }
  ShaderGraph *graph = shader->graph.get();
  ShaderNode *out = graph->output();
  if (out == nullptr) {
    return;
  }

  GeometryNode *geo = nullptr;
  PbrValues v;
  if (is_default_surface) {
    v = make_default_pbr(graph, geo);
    v.BaseColor = SocketOrValue::from_color(make_float3(0.8f, 0.8f, 0.8f));
    v.Roughness = SocketOrValue::from_float(0.5f);
  }
  else {
    v = extract_pbr_from_closure(graph, out->input("Surface"), geo);
  }

  attach_aov(graph, "BaseColor", v.BaseColor, true);
  attach_aov(graph, "Roughness", v.Roughness, false);
  attach_aov(graph, "Metallic", v.Metallic, false);
  attach_aov(graph, "IOR", v.IOR, false);
  attach_aov(graph, "Transmission", v.Transmission, false);
  attach_aov(graph, "SpecularIORLevel", v.SpecularIORLevel, false);
  attach_aov(graph, "SurfaceAlpha", v.SurfaceAlpha, false);
  attach_aov(graph, "CoatWeight", v.CoatWeight, false);
  attach_aov(graph, "CoatRoughness", v.CoatRoughness, false);
  attach_aov(graph, "Anisotropic", v.Anisotropic, false);
  attach_aov(graph, "SubsurfaceWeight", v.SubsurfaceWeight, false);
  attach_aov(graph, "EmissionColor", v.EmissionColor, true);
  attach_aov(graph, "EmissionStrength", v.EmissionStrength, false);
  attach_aov(graph, "SurfaceMask", v.SurfaceMask, false);
  attach_aov(graph, "PBRApproximate", v.PBRApproximate, false);
  attach_aov(graph, "ShadingNormal", v.ShadingNormal, true);
  attach_aov(graph, "GeometricNormal", v.GeometricNormal, true);

  shader->tag_update(scene);
}

bool use_sdpb(blender::Scene *scene, blender::ViewLayer *layer)
{
  blender::PointerRNA ptr = RNA_pointer_create_id_subdata(scene->id, blender::RNA_ViewLayer, layer);
  blender::PointerRNA cycles = RNA_pointer_get(&ptr, "cycles");
  return RNA_boolean_get(&cycles, "use_pass_sdpb");
}

std::vector<PassRequest> build_pass2path_requests(const bool sdpb)
{
  std::vector<PassRequest> requests = {
      {"Combined", PASS_COMBINED, 4},
      {"Depth", PASS_DEPTH, 1},
      {"Normal", PASS_NORMAL, 3},
      {"Position", PASS_POSITION, 3},
      {"Ambient Occlusion", PASS_AO, 3},
      {"Diffuse Direct", PASS_DIFFUSE_DIRECT, 3},
      {"Glossy Direct", PASS_GLOSSY_DIRECT, 3},
      /* v5 + v6 Refraction passes */
      {"Refraction Albedo", PASS_REFRACTION_ALBEDO, 3},
      {"Refraction Normal", PASS_REFRACTION_NORMAL, 3},
      {"Refraction Depth", PASS_REFRACTION_DEPTH, 1},
      {"Refraction Roughness", PASS_REFRACTION_ROUGHNESS, 1},
      {"Refraction Metallic", PASS_REFRACTION_METALLIC, 1},
      {"Refraction Emission", PASS_REFRACTION_EMISSION, 3},
      {"Refraction Direct", PASS_REFRACTION_DIRECT, 3},
      {"Refraction Position", PASS_REFRACTION_POSITION, 3},
      {"Refraction Throughput", PASS_REFRACTION_THROUGHPUT, 3},
      {"Refraction Direction", PASS_REFRACTION_DIRECTION, 3},
      {"Refraction Mask", PASS_REFRACTION_MASK, 1},
      /* v6 Reflection passes */
      {"Reflection Albedo", PASS_REFLECTION_ALBEDO, 3},
      {"Reflection Normal", PASS_REFLECTION_NORMAL, 3},
      {"Reflection Depth", PASS_REFLECTION_DEPTH, 1},
      {"Reflection Emission", PASS_REFLECTION_EMISSION, 3},
      {"Reflection Direct", PASS_REFLECTION_DIRECT, 3},
      {"Reflection Throughput", PASS_REFLECTION_THROUGHPUT, 3},
      {"Reflection Direction", PASS_REFLECTION_DIRECTION, 3},
      {"Reflection Mask", PASS_REFLECTION_MASK, 1},
      /* 17 PBR AOV passes */
      {"BaseColor", PASS_AOV_COLOR, 3},
      {"Roughness", PASS_AOV_VALUE, 1},
      {"Metallic", PASS_AOV_VALUE, 1},
      {"IOR", PASS_AOV_VALUE, 1},
      {"Transmission", PASS_AOV_VALUE, 1},
      {"SpecularIORLevel", PASS_AOV_VALUE, 1},
      {"SurfaceAlpha", PASS_AOV_VALUE, 1},
      {"CoatWeight", PASS_AOV_VALUE, 1},
      {"CoatRoughness", PASS_AOV_VALUE, 1},
      {"Anisotropic", PASS_AOV_VALUE, 1},
      {"SubsurfaceWeight", PASS_AOV_VALUE, 1},
      {"EmissionColor", PASS_AOV_COLOR, 3},
      {"EmissionStrength", PASS_AOV_VALUE, 1},
      {"SurfaceMask", PASS_AOV_VALUE, 1},
      {"PBRApproximate", PASS_AOV_VALUE, 1},
      {"ShadingNormal", PASS_AOV_COLOR, 3},
      {"GeometricNormal", PASS_AOV_COLOR, 3},
  };
  if (sdpb) {
    requests.insert(requests.end(), {
      {"Diffuse Color", PASS_DIFFUSE_COLOR, 3},
      {"Glossy Color", PASS_GLOSSY_COLOR, 3},
      {"Transmission Color", PASS_TRANSMISSION_COLOR, 3},
      {"Transmission Direct", PASS_TRANSMISSION_DIRECT, 3},
      {"Emission", PASS_EMISSION, 3},
      {"Refraction Geo Normal", PASS_REFRACTION_GEO_NORMAL, 3},
      {"Refraction Optics", PASS_REFRACTION_OPTICS, 3},
      {"Refraction Alpha", PASS_REFRACTION_ALPHA, 1},
      {"Refraction BSDF", PASS_REFRACTION_BSDF, 3},
      {"Refraction Anisotropic", PASS_REFRACTION_ANISOTROPIC, 1},
      {"Refraction Diffuse Color", PASS_REFRACTION_DIFFUSE_COLOR, 3},
      {"Refraction Glossy Color", PASS_REFRACTION_GLOSSY_COLOR, 3},
      {"Refraction Transmission Color", PASS_REFRACTION_TRANSMISSION_COLOR, 3},
      {"Refraction Diffuse Direct", PASS_REFRACTION_DIFFUSE_DIRECT, 3},
      {"Refraction Glossy Direct", PASS_REFRACTION_GLOSSY_DIRECT, 3},
      {"Refraction Transport", PASS_REFRACTION_TRANSPORT, 3},
      {"Reflection Roughness", PASS_REFLECTION_ROUGHNESS, 1},
      {"Reflection Metallic", PASS_REFLECTION_METALLIC, 1},
      {"Reflection Position", PASS_REFLECTION_POSITION, 3},
      {"Reflection Geo Normal", PASS_REFLECTION_GEO_NORMAL, 3},
      {"Reflection Optics", PASS_REFLECTION_OPTICS, 3},
      {"Reflection Alpha", PASS_REFLECTION_ALPHA, 1},
      {"Reflection BSDF", PASS_REFLECTION_BSDF, 3},
      {"Reflection Anisotropic", PASS_REFLECTION_ANISOTROPIC, 1},
      {"Reflection Diffuse Color", PASS_REFLECTION_DIFFUSE_COLOR, 3},
      {"Reflection Glossy Color", PASS_REFLECTION_GLOSSY_COLOR, 3},
      {"Reflection Transmission Color", PASS_REFLECTION_TRANSMISSION_COLOR, 3},
      {"Reflection Diffuse Direct", PASS_REFLECTION_DIFFUSE_DIRECT, 3},
      {"Reflection Glossy Direct", PASS_REFLECTION_GLOSSY_DIRECT, 3},
      {"Reflection Transport", PASS_REFLECTION_TRANSPORT, 3},
#define SDPB_REQUEST(id, label) \
      {"SDPB " label, PASS_SDPB_##id, 3}, \
      {"Reflection " label, PASS_SDPB_R_##id, 3}, \
      {"Refraction " label, PASS_SDPB_L_##id, 3},
      SDPB_FIELDS(SDPB_REQUEST)
#undef SDPB_REQUEST
    });
  }
  return requests;
}

void set_scene_passes(Scene *scene, const std::vector<PassRequest> &requests)
{
  const vector<Pass *> old_passes = scene->passes;
  scene->delete_nodes(set<Pass *>(old_passes.begin(), old_passes.end()));

  for (const PassRequest &req : requests) {
    Pass *pass = scene->create_node<Pass>();
    pass->set_type(req.type);
    pass->set_name(ustring(req.name));
    pass->set_mode(PassMode::NOISY);
  }
  scene->film->tag_modified();
}

void configure_session_params_for_capture(SessionParams &params, int samples)
{
  params.background = true;
  params.headless = true;
  params.use_auto_tile = false;
  params.samples = max(samples, 1);

  /* When Pass2Path is the active RenderEngine, the Cycles Device panel is hidden and
   * scene.cycles.device defaults to CPU. Prefer the user's configured GPU device, or
   * fall back to the first available CUDA/OPTIX GPU, so pass & reference capture stays fast. */
  if (params.device.type == DEVICE_CPU) {
    if (params.denoise_device.type != DEVICE_CPU && params.denoise_device.type != DEVICE_NONE) {
      params.device = params.denoise_device;
    }
    else {
      const vector<DeviceInfo> gpus = Device::available_devices(DEVICE_MASK_OPTIX |
                                                                DEVICE_MASK_CUDA);
      for (const DeviceInfo &gpu : gpus) {
        if (gpu.meets_driver_requirement) {
          params.device = gpu;
          break;
        }
      }
    }
  }
}

PyObject *captured_pass_to_pytuple(const CapturedPass &cp)
{
  PyObject *bytes_obj = PyBytes_FromStringAndSize(
      reinterpret_cast<const char *>(cp.pixels.data()),
      Py_ssize_t(cp.pixels.size() * sizeof(float)));
  if (bytes_obj == nullptr) {
    return nullptr;
  }
  PyObject *tup = Py_BuildValue("(iiiN)", cp.width, cp.height, cp.channels, bytes_obj);
  return tup;
}

}  // namespace

PyObject *pass2path_capture_py(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_engine = nullptr;
  PyObject *py_prefs = nullptr;
  PyObject *py_data = nullptr;
  PyObject *py_depsgraph = nullptr;
  PyObject *py_screen = nullptr;
  PyObject *py_v3d = nullptr;
  PyObject *py_rv3d = nullptr;
  int width = 512;
  int height = 512;
  int feature_samples = 32;
  int refraction_samples = 8;
  int hdri_width = 1024;
  int hdri_height = 512;
  int hdri_samples = 16;
  int capture_hdri = 1;
  float ao_distance = 1.0f;

  if (!PyArg_ParseTuple(args,
                        "OOOOOOOiiiiiiiif",
                        &py_engine,
                        &py_prefs,
                        &py_data,
                        &py_depsgraph,
                        &py_screen,
                        &py_v3d,
                        &py_rv3d,
                        &width,
                        &height,
                        &feature_samples,
                        &refraction_samples,
                        &hdri_width,
                        &hdri_height,
                        &hdri_samples,
                        &capture_hdri,
                        &ao_distance))
  {
    return nullptr;
  }

  if (width < 1 || height < 1) {
    PyErr_SetString(PyExc_ValueError, "width and height must be positive");
    return nullptr;
  }

  blender::RenderEngine dummy_engine{};
  blender::RenderEngine *b_engine = static_cast<blender::RenderEngine *>(
      pylong_as_ptr_or_null(py_engine));
  if (b_engine == nullptr) {
    b_engine = &dummy_engine;
  }

  blender::UserDef *b_userpref = static_cast<blender::UserDef *>(pylong_as_ptr_or_null(py_prefs));
  blender::Main *b_data = static_cast<blender::Main *>(pylong_as_ptr_or_null(py_data));
  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      pylong_as_ptr_or_null(py_depsgraph));
  blender::bScreen *b_screen = static_cast<blender::bScreen *>(pylong_as_ptr_or_null(py_screen));
  blender::View3D *b_v3d = static_cast<blender::View3D *>(pylong_as_ptr_or_null(py_v3d));
  blender::RegionView3D *b_rv3d = static_cast<blender::RegionView3D *>(
      pylong_as_ptr_or_null(py_rv3d));

  if (b_userpref == nullptr || b_data == nullptr || b_depsgraph == nullptr) {
    PyErr_SetString(PyExc_ValueError, "preferences, data, and depsgraph pointers are required");
    return nullptr;
  }

  blender::Scene *b_scene = DEG_get_evaluated_scene(b_depsgraph);
  blender::ViewLayer *b_view_layer = DEG_get_evaluated_view_layer(b_depsgraph);
  if (b_scene == nullptr || b_view_layer == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Evaluated scene or view layer is null");
    return nullptr;
  }

  std::unordered_map<std::string, CapturedPass> captured_passes;
  CapturedPass captured_hdri;
  bool has_hdri = false;
  std::string error_msg;

  Py_BEGIN_ALLOW_THREADS;
  try {
    const bool is_viewport = (b_v3d != nullptr && b_rv3d != nullptr);

    SessionParams session_params = BlenderSync::get_session_params(
        *b_engine, *b_userpref, *b_scene, true, 1.0f);
    configure_session_params_for_capture(session_params, feature_samples);

    SceneParams scene_params = BlenderSync::get_scene_params(
        *b_userpref, *b_data, *b_scene, true, false);
    scene_params.background = true;

    unique_ptr<Session> session = make_unique<Session>(session_params, scene_params);
    Scene *scene = session->scene.get();

    unique_ptr<BlenderSync> sync = make_unique<BlenderSync>(
        *b_engine, *b_data, *b_scene, scene, false, false, session->progress);

    /* Sync view layer, camera/viewport, and full scene data (materials, geometry, lights, world). */
    sync->sync_view_layer(*b_view_layer);
    if (is_viewport) {
      sync->sync_view(b_depsgraph, b_v3d, b_rv3d, width, height);
    }
    else {
      sync->sync_camera(b_scene->r, width, height, "");
    }
    sync->sync_data(b_scene->r,
                    *b_depsgraph,
                    b_screen,
                    b_v3d,
                    b_rv3d,
                    width,
                    height,
                    session_params.denoise_device);

    scene->image_manager->device_load_builtin(session->device.get(), scene, session->progress);

    /* Inject all 17 PBR AOV outputs directly into Cycles ShaderGraphs without mutating bpy.data. */
    for (Shader *shader : scene->shaders) {
      if (shader == scene->default_background || shader == scene->default_light ||
          shader == scene->default_empty || shader == scene->background->get_shader())
      {
        continue;
      }
      inject_pbr_aovs_into_shader(scene, shader, shader == scene->default_surface);
    }

    /* Configure all Pass2Path passes (G-buffer + direct light + v6 traced + 17 PBR AOVs). */
    const std::vector<PassRequest> pass_requests = build_pass2path_requests(use_sdpb(b_scene, b_view_layer));
    set_scene_passes(scene, pass_requests);

    /* Override integrator to 0-bounce G-buffer + direct light + v6 auxiliary traces. */
    scene->integrator->set_max_bounce(0);
    scene->integrator->set_max_diffuse_bounce(0);
    scene->integrator->set_max_glossy_bounce(0);
    scene->integrator->set_max_transmission_bounce(0);
    scene->integrator->set_max_volume_bounce(0);
    scene->integrator->set_transparent_max_bounce(0);
    scene->integrator->set_refraction_samples(max(refraction_samples, 1));
    scene->integrator->set_use_adaptive_sampling(false);
    scene->integrator->set_use_denoise(false);
    scene->integrator->set_ao_bounces(0);
    scene->integrator->set_ao_factor(0.0f);
    scene->integrator->set_ao_distance(max(ao_distance, 1e-4f));
    scene->integrator->tag_update(scene, Integrator::UPDATE_ALL);

    scene->background->set_transparent(false);
    scene->background->tag_update(scene);

    BufferParams buffer_params;
    buffer_params.width = width;
    buffer_params.height = height;
    buffer_params.full_x = 0;
    buffer_params.full_y = 0;
    buffer_params.full_width = width;
    buffer_params.full_height = height;
    buffer_params.layer = b_view_layer->name;
    buffer_params.view = "";

    /* Ensure camera border covers full output buffer (no passepartout cropping). */
    scene->camera->set_full_width(width);
    scene->camera->set_full_height(height);
    scene->camera->set_border_left(0.0f);
    scene->camera->set_border_right(1.0f);
    scene->camera->set_border_bottom(0.0f);
    scene->camera->set_border_top(1.0f);
    scene->camera->tag_modified();

    auto driver = make_unique<MemoryOutputDriver>(pass_requests);
    MemoryOutputDriver *driver_ptr = driver.get();
    session->set_output_driver(std::move(driver));

    session->reset(session_params, buffer_params);
    session->start();
    session->wait();

    if (session->progress.get_error()) {
      error_msg = session->progress.get_error_message();
    }
    else {
      captured_passes = std::move(driver_ptr->captured);
    }

    /* Optional equirectangular World HDRI capture inside the exact same Cycles session. */
    if (error_msg.empty() && capture_hdri) {
      std::vector<uint> saved_vis;
      saved_vis.reserve(scene->objects.size());
      for (Object *obj : scene->objects) {
        saved_vis.push_back(obj->get_visibility());
        obj->set_visibility(0);
      }
      scene->object_manager->tag_update(scene, ObjectManager::VISIBILITY_MODIFIED);

      /* Panorama equirectangular camera matching Blender Euler (pi/2, 0, pi).
       * IMPORTANT: Reset viewplane and viewport_camera_border to [0, 1] x [0, 1]!
       * Otherwise the prior perspective/viewport camera's viewplane (e.g. [-2.5, 2.5] x [-1, 1])
       * wraps longitude and latitude multiple times and mirrors the sky onto the ground. */
      Camera *cam = scene->camera;
      cam->set_camera_type(CAMERA_PANORAMA);
      cam->set_panorama_type(PANORAMA_EQUIRECTANGULAR);
      cam->set_latitude_min(-M_PI_2_F);
      cam->set_latitude_max(M_PI_2_F);
      cam->set_longitude_min(-M_PI_F);
      cam->set_longitude_max(M_PI_F);
      cam->set_use_spherical_stereo(false);
      cam->set_aperturesize(0.0f);
      cam->set_viewplane_left(0.0f);
      cam->set_viewplane_right(1.0f);
      cam->set_viewplane_bottom(0.0f);
      cam->set_viewplane_top(1.0f);
      cam->set_border_left(0.0f);
      cam->set_border_right(1.0f);
      cam->set_border_bottom(0.0f);
      cam->set_border_top(1.0f);
      cam->set_viewport_camera_border_left(0.0f);
      cam->set_viewport_camera_border_right(1.0f);
      cam->set_viewport_camera_border_bottom(0.0f);
      cam->set_viewport_camera_border_top(1.0f);
      cam->set_matrix(
          make_transform(0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f));
      array<Transform> empty_motion;
      cam->set_motion(empty_motion);
      cam->set_full_width(hdri_width);
      cam->set_full_height(hdri_height);
      cam->tag_modified();

      const std::vector<PassRequest> hdri_requests = {{"Combined", PASS_COMBINED, 4}};
      set_scene_passes(scene, hdri_requests);

      SessionParams hdri_session_params = session_params;
      hdri_session_params.samples = max(hdri_samples, 1);

      BufferParams hdri_buf;
      hdri_buf.width = hdri_width;
      hdri_buf.height = hdri_height;
      hdri_buf.full_x = 0;
      hdri_buf.full_y = 0;
      hdri_buf.full_width = hdri_width;
      hdri_buf.full_height = hdri_height;
      hdri_buf.layer = b_view_layer->name;
      hdri_buf.view = "";

      auto hdri_driver = make_unique<MemoryOutputDriver>(hdri_requests);
      MemoryOutputDriver *hdri_driver_ptr = hdri_driver.get();
      session->set_output_driver(std::move(hdri_driver));

      session->reset(hdri_session_params, hdri_buf);
      session->start();
      session->wait();

      if (session->progress.get_error()) {
        error_msg = session->progress.get_error_message();
      }
      else {
        auto it = hdri_driver_ptr->captured.find("Combined");
        if (it != hdri_driver_ptr->captured.end()) {
          const CapturedPass &rgba = it->second;
          captured_hdri.width = rgba.width;
          captured_hdri.height = rgba.height;
          captured_hdri.channels = 3;
          const size_t npix = size_t(rgba.width) * size_t(rgba.height);
          captured_hdri.pixels.resize(npix * 3);
          for (size_t i = 0; i < npix; ++i) {
            captured_hdri.pixels[i * 3 + 0] = rgba.pixels[i * 4 + 0];
            captured_hdri.pixels[i * 3 + 1] = rgba.pixels[i * 4 + 1];
            captured_hdri.pixels[i * 3 + 2] = rgba.pixels[i * 4 + 2];
          }
          has_hdri = true;
        }
      }
    }

    session->set_output_driver(nullptr);
  }
  catch (const std::exception &e) {
    error_msg = e.what();
  }
  Py_END_ALLOW_THREADS;

  if (!error_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, error_msg.c_str());
    return nullptr;
  }

  PyObject *passes_dict = PyDict_New();
  if (passes_dict == nullptr) {
    return nullptr;
  }
  for (const auto &kv : captured_passes) {
    PyObject *val = captured_pass_to_pytuple(kv.second);
    if (val == nullptr) {
      Py_DECREF(passes_dict);
      return nullptr;
    }
    PyDict_SetItemString(passes_dict, kv.first.c_str(), val);
    Py_DECREF(val);
  }

  PyObject *hdri_obj = nullptr;
  if (has_hdri) {
    hdri_obj = captured_pass_to_pytuple(captured_hdri);
    if (hdri_obj == nullptr) {
      Py_DECREF(passes_dict);
      return nullptr;
    }
  }
  else {
    Py_INCREF(Py_None);
    hdri_obj = Py_None;
  }

  PyObject *result = PyDict_New();
  if (result == nullptr) {
    Py_DECREF(passes_dict);
    Py_DECREF(hdri_obj);
    return nullptr;
  }
  PyDict_SetItemString(result, "passes", passes_dict);
  PyDict_SetItemString(result, "hdri", hdri_obj);
  Py_DECREF(passes_dict);
  Py_DECREF(hdri_obj);
  return result;
}

PyObject *pass2path_capture_cycles_py(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_prefs = nullptr;
  PyObject *py_data = nullptr;
  PyObject *py_depsgraph = nullptr;
  int width = 512;
  int height = 512;
  int samples = 64;
  int use_denoising = 1;

  if (!PyArg_ParseTuple(args,
                        "OOOiiii",
                        &py_prefs,
                        &py_data,
                        &py_depsgraph,
                        &width,
                        &height,
                        &samples,
                        &use_denoising))
  {
    return nullptr;
  }

  blender::UserDef *b_userpref = static_cast<blender::UserDef *>(pylong_as_ptr_or_null(py_prefs));
  blender::Main *b_data = static_cast<blender::Main *>(pylong_as_ptr_or_null(py_data));
  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      pylong_as_ptr_or_null(py_depsgraph));

  if (b_userpref == nullptr || b_data == nullptr || b_depsgraph == nullptr) {
    PyErr_SetString(PyExc_ValueError, "preferences, data, and depsgraph pointers are required");
    return nullptr;
  }

  blender::Scene *b_scene = DEG_get_evaluated_scene(b_depsgraph);
  blender::ViewLayer *b_view_layer = DEG_get_evaluated_view_layer(b_depsgraph);
  if (b_scene == nullptr || b_view_layer == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Evaluated scene or view layer is null");
    return nullptr;
  }

  CapturedPass combined;
  std::string error_msg;

  Py_BEGIN_ALLOW_THREADS;
  try {
    blender::RenderEngine dummy_engine{};
    SessionParams session_params = BlenderSync::get_session_params(
        dummy_engine, *b_userpref, *b_scene, true, 1.0f);
    configure_session_params_for_capture(session_params, samples);

    SceneParams scene_params = BlenderSync::get_scene_params(
        *b_userpref, *b_data, *b_scene, true, false);
    scene_params.background = true;

    unique_ptr<Session> session = make_unique<Session>(session_params, scene_params);
    Scene *scene = session->scene.get();

    unique_ptr<BlenderSync> sync = make_unique<BlenderSync>(
        dummy_engine, *b_data, *b_scene, scene, false, false, session->progress);

    sync->sync_view_layer(*b_view_layer);
    sync->sync_camera(b_scene->r, width, height, "");
    sync->sync_data(b_scene->r,
                    *b_depsgraph,
                    nullptr,
                    nullptr,
                    nullptr,
                    width,
                    height,
                    session_params.denoise_device);

    scene->image_manager->device_load_builtin(session->device.get(), scene, session->progress);

    const std::vector<PassRequest> requests = {{"Combined", PASS_COMBINED, 4}};
    {
      const vector<Pass *> old_passes = scene->passes;
      scene->delete_nodes(set<Pass *>(old_passes.begin(), old_passes.end()));
      Pass *pass = scene->create_node<Pass>();
      pass->set_type(PASS_COMBINED);
      pass->set_name(ustring("Combined"));
      pass->set_mode(use_denoising ? PassMode::DENOISED : PassMode::NOISY);
      scene->film->tag_modified();
    }

    scene->integrator->set_use_denoise(use_denoising != 0);
    scene->integrator->set_use_adaptive_sampling(false);
    scene->integrator->tag_update(scene, Integrator::UPDATE_ALL);

    BufferParams buffer_params;
    buffer_params.width = width;
    buffer_params.height = height;
    buffer_params.full_x = 0;
    buffer_params.full_y = 0;
    buffer_params.full_width = width;
    buffer_params.full_height = height;
    buffer_params.layer = b_view_layer->name;
    buffer_params.view = "";

    scene->camera->set_full_width(width);
    scene->camera->set_full_height(height);
    scene->camera->set_border_left(0.0f);
    scene->camera->set_border_right(1.0f);
    scene->camera->set_border_bottom(0.0f);
    scene->camera->set_border_top(1.0f);
    scene->camera->tag_modified();

    auto driver = make_unique<MemoryOutputDriver>(requests);
    MemoryOutputDriver *driver_ptr = driver.get();
    session->set_output_driver(std::move(driver));

    session->reset(session_params, buffer_params);
    session->start();
    session->wait();

    if (session->progress.get_error()) {
      error_msg = session->progress.get_error_message();
    }
    else {
      auto it = driver_ptr->captured.find("Combined");
      if (it != driver_ptr->captured.end()) {
        combined = std::move(it->second);
      }
      else {
        error_msg = "Cycles capture produced no Combined pass";
      }
    }
    session->set_output_driver(nullptr);
  }
  catch (const std::exception &e) {
    error_msg = e.what();
  }
  Py_END_ALLOW_THREADS;

  if (!error_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, error_msg.c_str());
    return nullptr;
  }

  return captured_pass_to_pytuple(combined);
}

/* ---------------------------------------------------------------------------
 * Persistent Viewport Cycles Session (avoids teardown/rebuild on camera moves)
 * --------------------------------------------------------------------------- */

namespace {

constexpr const char *kViewportCapsuleName = "pass2path.viewport_session";

struct Pass2PathViewportSession {
  std::mutex mutex;
  blender::RenderEngine dummy_engine{};
  unique_ptr<Session> session;
  unique_ptr<BlenderSync> sync;
  SessionParams base_session_params;
  SceneParams base_scene_params;
  bool sdpb = false;
  std::vector<PassRequest> pass_requests;

  const blender::UserDef *bound_userpref = nullptr;
  const blender::Main *bound_data = nullptr;
  const blender::Scene *bound_scene = nullptr;

  bool initialized = false;
  bool needs_sync = true;
  bool passes_configured = false;
  int last_refraction_samples = -1;
  float last_ao_distance = -1.0f;

  void reset_session()
  {
    if (session) {
      session->set_output_driver(nullptr);
    }
    sync.reset();
    session.reset();
    bound_userpref = nullptr;
    bound_data = nullptr;
    bound_scene = nullptr;
    initialized = false;
    needs_sync = true;
    passes_configured = false;
    last_refraction_samples = -1;
    last_ao_distance = -1.0f;
  }

  ~Pass2PathViewportSession()
  {
    reset_session();
  }
};

void pass2path_vp_capsule_destructor(PyObject *capsule)
{
  auto *vp = static_cast<Pass2PathViewportSession *>(
      PyCapsule_GetPointer(capsule, kViewportCapsuleName));
  delete vp;
}

Pass2PathViewportSession *get_vp_session(PyObject *capsule)
{
  auto *vp = static_cast<Pass2PathViewportSession *>(
      PyCapsule_GetPointer(capsule, kViewportCapsuleName));
  return vp;
}

void apply_pass2path_integrator_settings(Scene *scene,
                                         int refraction_samples,
                                         float ao_distance,
                                         bool force_tag,
                                         int &last_refraction_samples,
                                         float &last_ao_distance)
{
  const int refr_spp = max(refraction_samples, 1);
  const float ao_dist = max(ao_distance, 1e-4f);
  if (!force_tag && last_refraction_samples == refr_spp && fabsf(last_ao_distance - ao_dist) < 1e-6f)
  {
    return;
  }
  scene->integrator->set_max_bounce(0);
  scene->integrator->set_max_diffuse_bounce(0);
  scene->integrator->set_max_glossy_bounce(0);
  scene->integrator->set_max_transmission_bounce(0);
  scene->integrator->set_max_volume_bounce(0);
  scene->integrator->set_transparent_max_bounce(0);
  scene->integrator->set_refraction_samples(refr_spp);
  scene->integrator->set_use_adaptive_sampling(false);
  scene->integrator->set_use_denoise(false);
  scene->integrator->set_ao_bounces(0);
  scene->integrator->set_ao_factor(0.0f);
  scene->integrator->set_ao_distance(ao_dist);
  scene->integrator->tag_update(scene, Integrator::UPDATE_ALL);

  scene->background->set_transparent(false);
  scene->background->tag_update(scene);

  last_refraction_samples = refr_spp;
  last_ao_distance = ao_dist;
}

PyObject *build_capture_result_dict(
    const std::unordered_map<std::string, CapturedPass> &captured_passes,
    const CapturedPass &captured_hdri,
    bool has_hdri)
{
  PyObject *passes_dict = PyDict_New();
  if (passes_dict == nullptr) {
    return nullptr;
  }
  for (const auto &kv : captured_passes) {
    PyObject *val = captured_pass_to_pytuple(kv.second);
    if (val == nullptr) {
      Py_DECREF(passes_dict);
      return nullptr;
    }
    PyDict_SetItemString(passes_dict, kv.first.c_str(), val);
    Py_DECREF(val);
  }

  PyObject *hdri_obj = nullptr;
  if (has_hdri) {
    hdri_obj = captured_pass_to_pytuple(captured_hdri);
    if (hdri_obj == nullptr) {
      Py_DECREF(passes_dict);
      return nullptr;
    }
  }
  else {
    Py_INCREF(Py_None);
    hdri_obj = Py_None;
  }

  PyObject *result = PyDict_New();
  if (result == nullptr) {
    Py_DECREF(passes_dict);
    Py_DECREF(hdri_obj);
    return nullptr;
  }
  PyDict_SetItemString(result, "passes", passes_dict);
  PyDict_SetItemString(result, "hdri", hdri_obj);
  Py_DECREF(passes_dict);
  Py_DECREF(hdri_obj);
  return result;
}

}  // namespace

PyObject *pass2path_vp_create_py(PyObject * /*self*/, PyObject * /*args*/)
{
  auto *vp = new Pass2PathViewportSession();
  PyObject *capsule = PyCapsule_New(vp, kViewportCapsuleName, pass2path_vp_capsule_destructor);
  if (capsule == nullptr) {
    delete vp;
    return nullptr;
  }
  return capsule;
}

PyObject *pass2path_vp_destroy_py(PyObject * /*self*/, PyObject *capsule)
{
  Pass2PathViewportSession *vp = get_vp_session(capsule);
  if (vp == nullptr) {
    return nullptr;
  }
  Py_BEGIN_ALLOW_THREADS;
  std::lock_guard<std::mutex> lock(vp->mutex);
  vp->reset_session();
  Py_END_ALLOW_THREADS;
  Py_RETURN_NONE;
}

PyObject *pass2path_vp_recalc_py(PyObject * /*self*/, PyObject *args)
{
  PyObject *capsule = nullptr;
  PyObject *py_depsgraph = nullptr;
  PyObject *py_screen = nullptr;
  PyObject *py_v3d = nullptr;
  PyObject *py_rv3d = nullptr;

  if (!PyArg_ParseTuple(
          args, "OOOOO", &capsule, &py_depsgraph, &py_screen, &py_v3d, &py_rv3d))
  {
    return nullptr;
  }

  Pass2PathViewportSession *vp = get_vp_session(capsule);
  if (vp == nullptr) {
    return nullptr;
  }

  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      pylong_as_ptr_or_null(py_depsgraph));
  blender::bScreen *b_screen = static_cast<blender::bScreen *>(pylong_as_ptr_or_null(py_screen));
  blender::View3D *b_v3d = static_cast<blender::View3D *>(pylong_as_ptr_or_null(py_v3d));
  blender::RegionView3D *b_rv3d = static_cast<blender::RegionView3D *>(
      pylong_as_ptr_or_null(py_rv3d));

  std::lock_guard<std::mutex> lock(vp->mutex);
  vp->needs_sync = true;
  if (vp->initialized && vp->sync && b_depsgraph != nullptr) {
    blender::Scene *b_scene = DEG_get_evaluated_scene(b_depsgraph);
    if (b_scene == vp->bound_scene) {
      vp->sync->sync_recalc(*b_depsgraph, b_screen, b_v3d, b_rv3d);
    }
  }
  Py_RETURN_NONE;
}

PyObject *pass2path_vp_capture_py(PyObject * /*self*/, PyObject *args)
{
  PyObject *capsule = nullptr;
  PyObject *py_prefs = nullptr;
  PyObject *py_data = nullptr;
  PyObject *py_depsgraph = nullptr;
  PyObject *py_screen = nullptr;
  PyObject *py_v3d = nullptr;
  PyObject *py_rv3d = nullptr;
  int width = 512;
  int height = 512;
  int feature_samples = 4;
  int refraction_samples = 2;
  int hdri_width = 1024;
  int hdri_height = 512;
  int hdri_samples = 4;
  int capture_hdri = 0;
  float ao_distance = 1.0f;

  if (!PyArg_ParseTuple(args,
                        "OOOOOOOiiiiiiiif",
                        &capsule,
                        &py_prefs,
                        &py_data,
                        &py_depsgraph,
                        &py_screen,
                        &py_v3d,
                        &py_rv3d,
                        &width,
                        &height,
                        &feature_samples,
                        &refraction_samples,
                        &hdri_width,
                        &hdri_height,
                        &hdri_samples,
                        &capture_hdri,
                        &ao_distance))
  {
    return nullptr;
  }

  Pass2PathViewportSession *vp = get_vp_session(capsule);
  if (vp == nullptr) {
    return nullptr;
  }
  if (width < 1 || height < 1) {
    PyErr_SetString(PyExc_ValueError, "width and height must be positive");
    return nullptr;
  }

  blender::UserDef *b_userpref = static_cast<blender::UserDef *>(pylong_as_ptr_or_null(py_prefs));
  blender::Main *b_data = static_cast<blender::Main *>(pylong_as_ptr_or_null(py_data));
  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      pylong_as_ptr_or_null(py_depsgraph));
  blender::bScreen *b_screen = static_cast<blender::bScreen *>(pylong_as_ptr_or_null(py_screen));
  blender::View3D *b_v3d = static_cast<blender::View3D *>(pylong_as_ptr_or_null(py_v3d));
  blender::RegionView3D *b_rv3d = static_cast<blender::RegionView3D *>(
      pylong_as_ptr_or_null(py_rv3d));

  if (b_userpref == nullptr || b_data == nullptr || b_depsgraph == nullptr) {
    PyErr_SetString(PyExc_ValueError, "preferences, data, and depsgraph pointers are required");
    return nullptr;
  }

  blender::Scene *b_scene = DEG_get_evaluated_scene(b_depsgraph);
  blender::ViewLayer *b_view_layer = DEG_get_evaluated_view_layer(b_depsgraph);
  if (b_scene == nullptr || b_view_layer == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Evaluated scene or view layer is null");
    return nullptr;
  }

  std::unordered_map<std::string, CapturedPass> captured_passes;
  CapturedPass captured_hdri;
  bool has_hdri = false;
  std::string error_msg;

  Py_BEGIN_ALLOW_THREADS;
  std::lock_guard<std::mutex> lock(vp->mutex);
  try {
    const bool is_viewport = (b_v3d != nullptr && b_rv3d != nullptr);

    SessionParams session_params = BlenderSync::get_session_params(
        vp->dummy_engine, *b_userpref, *b_scene, true, 1.0f);
    configure_session_params_for_capture(session_params, feature_samples);

    /* Use dynamic BVH (background=false in get_scene_params) so object/transform edits refit
     * quickly without full static BVH rebuilds. */
    SceneParams scene_params = BlenderSync::get_scene_params(
        *b_userpref, *b_data, *b_scene, false, false);
    scene_params.background = false;

    const bool sdpb = use_sdpb(b_scene, b_view_layer);
    const bool ptrs_changed = (vp->sdpb != sdpb || vp->bound_userpref != b_userpref || vp->bound_data != b_data ||
                               vp->bound_scene != b_scene);
    const bool params_changed =
        (!vp->initialized || vp->session == nullptr || vp->sync == nullptr || ptrs_changed ||
         vp->base_scene_params.modified(scene_params) ||
         vp->base_session_params.device != session_params.device);

    if (params_changed) {
      vp->reset_session();
      vp->sdpb = sdpb;
      vp->pass_requests = build_pass2path_requests(sdpb);
      vp->base_session_params = session_params;
      vp->base_scene_params = scene_params;
      vp->session = make_unique<Session>(session_params, scene_params);
      vp->sync = make_unique<BlenderSync>(
          vp->dummy_engine, *b_data, *b_scene, vp->session->scene.get(), false, false,
          vp->session->progress);
      vp->bound_userpref = b_userpref;
      vp->bound_data = b_data;
      vp->bound_scene = b_scene;
      vp->initialized = true;
      vp->needs_sync = true;
      vp->passes_configured = false;
    }

    Session *session = vp->session.get();
    Scene *scene = session->scene.get();
    BlenderSync *sync = vp->sync.get();

    if (vp->needs_sync) {
      sync->reset(*b_data, *b_scene);
      sync->sync_view_layer(*b_view_layer);
      sync->tag_update();
      sync->sync_data(b_scene->r,
                      *b_depsgraph,
                      b_screen,
                      b_v3d,
                      b_rv3d,
                      width,
                      height,
                      session_params.denoise_device);
      scene->image_manager->device_load_builtin(session->device.get(), scene, session->progress);

      /* Inject 17 PBR AOVs into any new or modified surface shader without duplicating nodes. */
      for (Shader *shader : scene->shaders) {
        if (shader == scene->default_background || shader == scene->default_light ||
            shader == scene->default_empty || shader == scene->background->get_shader())
        {
          continue;
        }
        inject_pbr_aovs_into_shader(scene, shader, shader == scene->default_surface);
      }

      if (!vp->passes_configured) {
        set_scene_passes(scene, vp->pass_requests);
        vp->passes_configured = true;
      }

      apply_pass2path_integrator_settings(
          scene, refraction_samples, ao_distance, true, vp->last_refraction_samples,
          vp->last_ao_distance);
      vp->needs_sync = false;
    }
    else {
      /* Fast camera-only path: update integrator only if sampling/AO params changed. */
      apply_pass2path_integrator_settings(
          scene, refraction_samples, ao_distance, false, vp->last_refraction_samples,
          vp->last_ao_distance);
    }

    /* Always update camera / viewport projection (sub-millisecond). */
    if (is_viewport) {
      sync->sync_view(b_depsgraph, b_v3d, b_rv3d, width, height);
    }
    else {
      sync->sync_camera(b_scene->r, width, height, "");
    }
    scene->camera->set_full_width(width);
    scene->camera->set_full_height(height);
    scene->camera->set_border_left(0.0f);
    scene->camera->set_border_right(1.0f);
    scene->camera->set_border_bottom(0.0f);
    scene->camera->set_border_top(1.0f);
    scene->camera->tag_modified();

    BufferParams buffer_params;
    buffer_params.width = width;
    buffer_params.height = height;
    buffer_params.full_x = 0;
    buffer_params.full_y = 0;
    buffer_params.full_width = width;
    buffer_params.full_height = height;
    buffer_params.layer = b_view_layer->name;
    buffer_params.view = "";

    auto driver = make_unique<MemoryOutputDriver>(vp->pass_requests);
    MemoryOutputDriver *driver_ptr = driver.get();
    session->set_output_driver(std::move(driver));

    session->progress.reset();
    session->reset(session_params, buffer_params);
    session->start();
    session->wait();

    if (session->progress.get_error()) {
      error_msg = session->progress.get_error_message();
    }
    else {
      captured_passes = std::move(driver_ptr->captured);
    }

    /* Optional equirectangular World HDRI capture (only when World changed), then restore state! */
    if (error_msg.empty() && capture_hdri) {
      std::vector<uint> saved_vis;
      saved_vis.reserve(scene->objects.size());
      for (Object *obj : scene->objects) {
        saved_vis.push_back(obj->get_visibility());
        obj->set_visibility(0);
      }
      scene->object_manager->tag_update(scene, ObjectManager::VISIBILITY_MODIFIED);

      Camera *cam = scene->camera;
      cam->set_camera_type(CAMERA_PANORAMA);
      cam->set_panorama_type(PANORAMA_EQUIRECTANGULAR);
      cam->set_latitude_min(-M_PI_2_F);
      cam->set_latitude_max(M_PI_2_F);
      cam->set_longitude_min(-M_PI_F);
      cam->set_longitude_max(M_PI_F);
      cam->set_use_spherical_stereo(false);
      cam->set_aperturesize(0.0f);
      cam->set_viewplane_left(0.0f);
      cam->set_viewplane_right(1.0f);
      cam->set_viewplane_bottom(0.0f);
      cam->set_viewplane_top(1.0f);
      cam->set_border_left(0.0f);
      cam->set_border_right(1.0f);
      cam->set_border_bottom(0.0f);
      cam->set_border_top(1.0f);
      cam->set_viewport_camera_border_left(0.0f);
      cam->set_viewport_camera_border_right(1.0f);
      cam->set_viewport_camera_border_bottom(0.0f);
      cam->set_viewport_camera_border_top(1.0f);
      cam->set_matrix(
          make_transform(0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f));
      array<Transform> empty_motion;
      cam->set_motion(empty_motion);
      cam->set_full_width(hdri_width);
      cam->set_full_height(hdri_height);
      cam->tag_modified();

      const std::vector<PassRequest> hdri_requests = {{"Combined", PASS_COMBINED, 4}};
      set_scene_passes(scene, hdri_requests);

      SessionParams hdri_session_params = session_params;
      hdri_session_params.samples = max(hdri_samples, 1);

      BufferParams hdri_buf;
      hdri_buf.width = hdri_width;
      hdri_buf.height = hdri_height;
      hdri_buf.full_x = 0;
      hdri_buf.full_y = 0;
      hdri_buf.full_width = hdri_width;
      hdri_buf.full_height = hdri_height;
      hdri_buf.layer = b_view_layer->name;
      hdri_buf.view = "";

      auto hdri_driver = make_unique<MemoryOutputDriver>(hdri_requests);
      MemoryOutputDriver *hdri_driver_ptr = hdri_driver.get();
      session->set_output_driver(std::move(hdri_driver));

      session->progress.reset();
      session->reset(hdri_session_params, hdri_buf);
      session->start();
      session->wait();

      if (session->progress.get_error()) {
        error_msg = session->progress.get_error_message();
      }
      else {
        auto it = hdri_driver_ptr->captured.find("Combined");
        if (it != hdri_driver_ptr->captured.end()) {
          const CapturedPass &rgba = it->second;
          captured_hdri.width = rgba.width;
          captured_hdri.height = rgba.height;
          captured_hdri.channels = 3;
          const size_t npix = size_t(rgba.width) * size_t(rgba.height);
          captured_hdri.pixels.resize(npix * 3);
          for (size_t i = 0; i < npix; ++i) {
            captured_hdri.pixels[i * 3 + 0] = rgba.pixels[i * 4 + 0];
            captured_hdri.pixels[i * 3 + 1] = rgba.pixels[i * 4 + 1];
            captured_hdri.pixels[i * 3 + 2] = rgba.pixels[i * 4 + 2];
          }
          has_hdri = true;
        }
      }

      /* Restore scene objects & Pass2Path passes so the next camera-only frame is ready. */
      for (size_t i = 0; i < scene->objects.size() && i < saved_vis.size(); ++i) {
        scene->objects[i]->set_visibility(saved_vis[i]);
      }
      scene->object_manager->tag_update(scene, ObjectManager::VISIBILITY_MODIFIED);
      set_scene_passes(scene, vp->pass_requests);
      vp->passes_configured = true;
    }

    session->set_output_driver(nullptr);
  }
  catch (const std::exception &e) {
    error_msg = e.what();
    vp->reset_session();
  }
  Py_END_ALLOW_THREADS;

  if (!error_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, error_msg.c_str());
    return nullptr;
  }

  return build_capture_result_dict(captured_passes, captured_hdri, has_hdri);
}

/* ---------------------------------------------------------------------------
 * Non-Blocking Async Cycles & Pass2Path Capture Jobs (for Render & Compare UI)
 * --------------------------------------------------------------------------- */

namespace {

constexpr const char *kAsyncJobCapsuleName = "pass2path.async_job";

struct Pass2PathAsyncJob {
  blender::RenderEngine dummy_engine{};
  unique_ptr<Session> session;
  MemoryOutputDriver *driver_ptr = nullptr;
  std::thread worker;
  std::mutex result_mutex;

  bool is_passes_job = false;
  bool capture_hdri = false;
  int hdri_width = 1024;
  int hdri_height = 512;
  int hdri_samples = 16;
  std::string layer_name;
  SessionParams hdri_session_params;

  std::atomic<bool> done{false};
  std::atomic<bool> cancelled{false};
  std::atomic<bool> in_hdri_stage{false};

  std::string error_msg;
  std::unordered_map<std::string, CapturedPass> captured_passes;
  CapturedPass captured_hdri;
  CapturedPass captured_combined;
  bool has_hdri = false;

  void cancel_and_join()
  {
    cancelled.store(true);
    if (session) {
      session->cancel(true);
    }
    if (worker.joinable()) {
      worker.join();
    }
    if (session) {
      session->set_output_driver(nullptr);
      session.reset();
    }
    driver_ptr = nullptr;
  }

  ~Pass2PathAsyncJob()
  {
    cancel_and_join();
  }
};

void pass2path_async_capsule_destructor(PyObject *capsule)
{
  auto *job = static_cast<Pass2PathAsyncJob *>(
      PyCapsule_GetPointer(capsule, kAsyncJobCapsuleName));
  delete job;
}

Pass2PathAsyncJob *get_async_job(PyObject *capsule)
{
  return static_cast<Pass2PathAsyncJob *>(PyCapsule_GetPointer(capsule, kAsyncJobCapsuleName));
}

}  // namespace

PyObject *pass2path_cycles_async_start_py(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_prefs = nullptr;
  PyObject *py_data = nullptr;
  PyObject *py_depsgraph = nullptr;
  int width = 512;
  int height = 512;
  int samples = 64;
  int use_denoising = 1;

  if (!PyArg_ParseTuple(args,
                        "OOOiiii",
                        &py_prefs,
                        &py_data,
                        &py_depsgraph,
                        &width,
                        &height,
                        &samples,
                        &use_denoising))
  {
    return nullptr;
  }

  blender::UserDef *b_userpref = static_cast<blender::UserDef *>(pylong_as_ptr_or_null(py_prefs));
  blender::Main *b_data = static_cast<blender::Main *>(pylong_as_ptr_or_null(py_data));
  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      pylong_as_ptr_or_null(py_depsgraph));

  if (b_userpref == nullptr || b_data == nullptr || b_depsgraph == nullptr) {
    PyErr_SetString(PyExc_ValueError, "preferences, data, and depsgraph pointers are required");
    return nullptr;
  }

  blender::Scene *b_scene = DEG_get_evaluated_scene(b_depsgraph);
  blender::ViewLayer *b_view_layer = DEG_get_evaluated_view_layer(b_depsgraph);
  if (b_scene == nullptr || b_view_layer == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Evaluated scene or view layer is null");
    return nullptr;
  }

  auto *job = new Pass2PathAsyncJob();
  job->is_passes_job = false;
  std::string init_error;

  /* Perform fast BlenderSync on the caller's thread so Blender DNA is never touched off-thread. */
  try {
    SessionParams session_params = BlenderSync::get_session_params(
        job->dummy_engine, *b_userpref, *b_scene, true, 1.0f);
    configure_session_params_for_capture(session_params, samples);

    SceneParams scene_params = BlenderSync::get_scene_params(
        *b_userpref, *b_data, *b_scene, true, false);
    scene_params.background = true;

    job->session = make_unique<Session>(session_params, scene_params);
    Scene *scene = job->session->scene.get();

    {
      unique_ptr<BlenderSync> sync = make_unique<BlenderSync>(
          job->dummy_engine, *b_data, *b_scene, scene, false, false, job->session->progress);
      sync->sync_view_layer(*b_view_layer);
      sync->sync_camera(b_scene->r, width, height, "");
      sync->sync_data(b_scene->r,
                      *b_depsgraph,
                      nullptr,
                      nullptr,
                      nullptr,
                      width,
                      height,
                      session_params.denoise_device);
    }

    scene->image_manager->device_load_builtin(
        job->session->device.get(), scene, job->session->progress);

    const std::vector<PassRequest> requests = {{"Combined", PASS_COMBINED, 4}};
    {
      const vector<Pass *> old_passes = scene->passes;
      scene->delete_nodes(set<Pass *>(old_passes.begin(), old_passes.end()));
      Pass *pass = scene->create_node<Pass>();
      pass->set_type(PASS_COMBINED);
      pass->set_name(ustring("Combined"));
      pass->set_mode(use_denoising ? PassMode::DENOISED : PassMode::NOISY);
      scene->film->tag_modified();
    }

    scene->integrator->set_use_denoise(use_denoising != 0);
    scene->integrator->set_use_adaptive_sampling(false);
    scene->integrator->tag_update(scene, Integrator::UPDATE_ALL);

    BufferParams buffer_params;
    buffer_params.width = width;
    buffer_params.height = height;
    buffer_params.full_x = 0;
    buffer_params.full_y = 0;
    buffer_params.full_width = width;
    buffer_params.full_height = height;
    buffer_params.layer = b_view_layer->name;
    buffer_params.view = "";

    scene->camera->set_full_width(width);
    scene->camera->set_full_height(height);
    scene->camera->set_border_left(0.0f);
    scene->camera->set_border_right(1.0f);
    scene->camera->set_border_bottom(0.0f);
    scene->camera->set_border_top(1.0f);
    scene->camera->tag_modified();

    auto driver = make_unique<MemoryOutputDriver>(requests);
    job->driver_ptr = driver.get();
    job->session->set_output_driver(std::move(driver));

    job->session->reset(session_params, buffer_params);
    job->session->start();

    job->worker = std::thread([job]() {
      try {
        job->session->wait();
        std::lock_guard<std::mutex> lock(job->result_mutex);
        if (job->cancelled.load()) {
          /* Cancelled by user. */
        }
        else if (job->session->progress.get_error()) {
          job->error_msg = job->session->progress.get_error_message();
        }
        else if (job->driver_ptr != nullptr) {
          auto it = job->driver_ptr->captured.find("Combined");
          if (it != job->driver_ptr->captured.end()) {
            job->captured_combined = std::move(it->second);
          }
          else {
            job->error_msg = "Cycles capture produced no Combined pass";
          }
        }
        job->session->set_output_driver(nullptr);
        job->driver_ptr = nullptr;
      }
      catch (const std::exception &e) {
        std::lock_guard<std::mutex> lock(job->result_mutex);
        job->error_msg = e.what();
      }
      job->done.store(true);
    });
  }
  catch (const std::exception &e) {
    init_error = e.what();
  }

  if (!init_error.empty()) {
    delete job;
    PyErr_SetString(PyExc_RuntimeError, init_error.c_str());
    return nullptr;
  }

  PyObject *capsule = PyCapsule_New(job, kAsyncJobCapsuleName, pass2path_async_capsule_destructor);
  if (capsule == nullptr) {
    delete job;
    return nullptr;
  }
  return capsule;
}

PyObject *pass2path_passes_async_start_py(PyObject * /*self*/, PyObject *args)
{
  PyObject *py_prefs = nullptr;
  PyObject *py_data = nullptr;
  PyObject *py_depsgraph = nullptr;
  int width = 512;
  int height = 512;
  int feature_samples = 32;
  int refraction_samples = 8;
  int hdri_width = 1024;
  int hdri_height = 512;
  int hdri_samples = 16;
  int capture_hdri = 1;
  float ao_distance = 1.0f;

  if (!PyArg_ParseTuple(args,
                        "OOOiiiiiiiif",
                        &py_prefs,
                        &py_data,
                        &py_depsgraph,
                        &width,
                        &height,
                        &feature_samples,
                        &refraction_samples,
                        &hdri_width,
                        &hdri_height,
                        &hdri_samples,
                        &capture_hdri,
                        &ao_distance))
  {
    return nullptr;
  }

  blender::UserDef *b_userpref = static_cast<blender::UserDef *>(pylong_as_ptr_or_null(py_prefs));
  blender::Main *b_data = static_cast<blender::Main *>(pylong_as_ptr_or_null(py_data));
  blender::Depsgraph *b_depsgraph = static_cast<blender::Depsgraph *>(
      pylong_as_ptr_or_null(py_depsgraph));

  if (b_userpref == nullptr || b_data == nullptr || b_depsgraph == nullptr) {
    PyErr_SetString(PyExc_ValueError, "preferences, data, and depsgraph pointers are required");
    return nullptr;
  }

  blender::Scene *b_scene = DEG_get_evaluated_scene(b_depsgraph);
  blender::ViewLayer *b_view_layer = DEG_get_evaluated_view_layer(b_depsgraph);
  if (b_scene == nullptr || b_view_layer == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Evaluated scene or view layer is null");
    return nullptr;
  }

  auto *job = new Pass2PathAsyncJob();
  job->is_passes_job = true;
  job->capture_hdri = (capture_hdri != 0);
  job->hdri_width = hdri_width;
  job->hdri_height = hdri_height;
  job->hdri_samples = max(hdri_samples, 1);
  job->layer_name = b_view_layer->name;
  std::string init_error;

  try {
    SessionParams session_params = BlenderSync::get_session_params(
        job->dummy_engine, *b_userpref, *b_scene, true, 1.0f);
    configure_session_params_for_capture(session_params, feature_samples);
    job->hdri_session_params = session_params;
    job->hdri_session_params.samples = job->hdri_samples;

    SceneParams scene_params = BlenderSync::get_scene_params(
        *b_userpref, *b_data, *b_scene, true, false);
    scene_params.background = true;

    job->session = make_unique<Session>(session_params, scene_params);
    Scene *scene = job->session->scene.get();

    {
      unique_ptr<BlenderSync> sync = make_unique<BlenderSync>(
          job->dummy_engine, *b_data, *b_scene, scene, false, false, job->session->progress);
      sync->sync_view_layer(*b_view_layer);
      sync->sync_camera(b_scene->r, width, height, "");
      sync->sync_data(b_scene->r,
                      *b_depsgraph,
                      nullptr,
                      nullptr,
                      nullptr,
                      width,
                      height,
                      session_params.denoise_device);
    }

    scene->image_manager->device_load_builtin(
        job->session->device.get(), scene, job->session->progress);

    for (Shader *shader : scene->shaders) {
      if (shader == scene->default_background || shader == scene->default_light ||
          shader == scene->default_empty || shader == scene->background->get_shader())
      {
        continue;
      }
      inject_pbr_aovs_into_shader(scene, shader, shader == scene->default_surface);
    }

    const std::vector<PassRequest> pass_requests = build_pass2path_requests(use_sdpb(b_scene, b_view_layer));
    set_scene_passes(scene, pass_requests);

    int dummy_refr = -1;
    float dummy_ao = -1.0f;
    apply_pass2path_integrator_settings(
        scene, refraction_samples, ao_distance, true, dummy_refr, dummy_ao);

    BufferParams buffer_params;
    buffer_params.width = width;
    buffer_params.height = height;
    buffer_params.full_x = 0;
    buffer_params.full_y = 0;
    buffer_params.full_width = width;
    buffer_params.full_height = height;
    buffer_params.layer = job->layer_name;
    buffer_params.view = "";

    scene->camera->set_full_width(width);
    scene->camera->set_full_height(height);
    scene->camera->set_border_left(0.0f);
    scene->camera->set_border_right(1.0f);
    scene->camera->set_border_bottom(0.0f);
    scene->camera->set_border_top(1.0f);
    scene->camera->tag_modified();

    auto driver = make_unique<MemoryOutputDriver>(pass_requests);
    job->driver_ptr = driver.get();
    job->session->set_output_driver(std::move(driver));

    job->session->reset(session_params, buffer_params);
    job->session->start();

    job->worker = std::thread([job]() {
      try {
        job->session->wait();
        bool ok = false;
        {
          std::lock_guard<std::mutex> lock(job->result_mutex);
          if (job->cancelled.load()) {
            ok = false;
          }
          else if (job->session->progress.get_error()) {
            job->error_msg = job->session->progress.get_error_message();
          }
          else if (job->driver_ptr != nullptr) {
            job->captured_passes = std::move(job->driver_ptr->captured);
            ok = true;
          }
        }

        if (ok && job->capture_hdri && !job->cancelled.load()) {
          job->in_hdri_stage.store(true);
          Scene *scene = job->session->scene.get();
          for (Object *obj : scene->objects) {
            obj->set_visibility(0);
          }
          scene->object_manager->tag_update(scene, ObjectManager::VISIBILITY_MODIFIED);

          Camera *cam = scene->camera;
          cam->set_camera_type(CAMERA_PANORAMA);
          cam->set_panorama_type(PANORAMA_EQUIRECTANGULAR);
          cam->set_latitude_min(-M_PI_2_F);
          cam->set_latitude_max(M_PI_2_F);
          cam->set_longitude_min(-M_PI_F);
          cam->set_longitude_max(M_PI_F);
          cam->set_use_spherical_stereo(false);
          cam->set_aperturesize(0.0f);
          cam->set_viewplane_left(0.0f);
          cam->set_viewplane_right(1.0f);
          cam->set_viewplane_bottom(0.0f);
          cam->set_viewplane_top(1.0f);
          cam->set_border_left(0.0f);
          cam->set_border_right(1.0f);
          cam->set_border_bottom(0.0f);
          cam->set_border_top(1.0f);
          cam->set_viewport_camera_border_left(0.0f);
          cam->set_viewport_camera_border_right(1.0f);
          cam->set_viewport_camera_border_bottom(0.0f);
          cam->set_viewport_camera_border_top(1.0f);
          cam->set_matrix(make_transform(
              0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f));
          array<Transform> empty_motion;
          cam->set_motion(empty_motion);
          cam->set_full_width(job->hdri_width);
          cam->set_full_height(job->hdri_height);
          cam->tag_modified();

          const std::vector<PassRequest> hdri_requests = {{"Combined", PASS_COMBINED, 4}};
          set_scene_passes(scene, hdri_requests);

          BufferParams hdri_buf;
          hdri_buf.width = job->hdri_width;
          hdri_buf.height = job->hdri_height;
          hdri_buf.full_x = 0;
          hdri_buf.full_y = 0;
          hdri_buf.full_width = job->hdri_width;
          hdri_buf.full_height = job->hdri_height;
          hdri_buf.layer = job->layer_name;
          hdri_buf.view = "";

          auto hdri_driver = make_unique<MemoryOutputDriver>(hdri_requests);
          MemoryOutputDriver *hdri_driver_ptr = hdri_driver.get();
          job->session->set_output_driver(std::move(hdri_driver));
          job->driver_ptr = hdri_driver_ptr;

          job->session->progress.reset();
          job->session->reset(job->hdri_session_params, hdri_buf);
          job->session->start();
          job->session->wait();

          std::lock_guard<std::mutex> lock(job->result_mutex);
          if (job->cancelled.load()) {
            /* Cancelled. */
          }
          else if (job->session->progress.get_error()) {
            job->error_msg = job->session->progress.get_error_message();
          }
          else {
            auto it = hdri_driver_ptr->captured.find("Combined");
            if (it != hdri_driver_ptr->captured.end()) {
              const CapturedPass &rgba = it->second;
              job->captured_hdri.width = rgba.width;
              job->captured_hdri.height = rgba.height;
              job->captured_hdri.channels = 3;
              const size_t npix = size_t(rgba.width) * size_t(rgba.height);
              job->captured_hdri.pixels.resize(npix * 3);
              for (size_t i = 0; i < npix; ++i) {
                job->captured_hdri.pixels[i * 3 + 0] = rgba.pixels[i * 4 + 0];
                job->captured_hdri.pixels[i * 3 + 1] = rgba.pixels[i * 4 + 1];
                job->captured_hdri.pixels[i * 3 + 2] = rgba.pixels[i * 4 + 2];
              }
              job->has_hdri = true;
            }
          }
        }

        job->session->set_output_driver(nullptr);
        job->driver_ptr = nullptr;
      }
      catch (const std::exception &e) {
        std::lock_guard<std::mutex> lock(job->result_mutex);
        job->error_msg = e.what();
      }
      job->done.store(true);
    });
  }
  catch (const std::exception &e) {
    init_error = e.what();
  }

  if (!init_error.empty()) {
    delete job;
    PyErr_SetString(PyExc_RuntimeError, init_error.c_str());
    return nullptr;
  }

  PyObject *capsule = PyCapsule_New(job, kAsyncJobCapsuleName, pass2path_async_capsule_destructor);
  if (capsule == nullptr) {
    delete job;
    return nullptr;
  }
  return capsule;
}

PyObject *pass2path_async_status_py(PyObject * /*self*/, PyObject *capsule)
{
  Pass2PathAsyncJob *job = get_async_job(capsule);
  if (job == nullptr) {
    return nullptr;
  }

  const bool done = job->done.load();
  double prog = done ? 1.0 : 0.0;
  std::string status_str;
  std::string err_str;

  if (!done && job->session) {
    const double raw_prog = job->session->progress.get_progress();
    if (job->is_passes_job && job->capture_hdri) {
      prog = job->in_hdri_stage.load() ? (0.85 + 0.15 * raw_prog) : (0.85 * raw_prog);
    }
    else {
      prog = raw_prog;
    }
    string st, sub;
    job->session->progress.get_status(st, sub);
    if (!sub.empty()) {
      status_str = sub;
    }
    else if (!st.empty()) {
      status_str = st;
    }
  }
  else {
    std::lock_guard<std::mutex> lock(job->result_mutex);
    err_str = job->error_msg;
  }

  PyObject *err_obj = err_str.empty() ? Py_NewRef(Py_None) : PyUnicode_FromString(err_str.c_str());
  PyObject *tup = Py_BuildValue("(OdsN)", done ? Py_True : Py_False, prog, status_str.c_str(), err_obj);
  return tup;
}

PyObject *pass2path_async_cancel_py(PyObject * /*self*/, PyObject *capsule)
{
  Pass2PathAsyncJob *job = get_async_job(capsule);
  if (job == nullptr) {
    return nullptr;
  }
  Py_BEGIN_ALLOW_THREADS;
  job->cancelled.store(true);
  if (job->session) {
    job->session->cancel(true);
  }
  Py_END_ALLOW_THREADS;
  Py_RETURN_NONE;
}

PyObject *pass2path_async_collect_py(PyObject * /*self*/, PyObject *capsule)
{
  Pass2PathAsyncJob *job = get_async_job(capsule);
  if (job == nullptr) {
    return nullptr;
  }

  Py_BEGIN_ALLOW_THREADS;
  if (job->worker.joinable()) {
    job->worker.join();
  }
  if (job->session) {
    job->session->set_output_driver(nullptr);
    job->session.reset();
  }
  Py_END_ALLOW_THREADS;

  std::lock_guard<std::mutex> lock(job->result_mutex);
  if (job->cancelled.load()) {
    Py_RETURN_NONE;
  }
  if (!job->error_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, job->error_msg.c_str());
    return nullptr;
  }
  if (job->is_passes_job) {
    return build_capture_result_dict(job->captured_passes, job->captured_hdri, job->has_hdri);
  }
  return captured_pass_to_pytuple(job->captured_combined);
}

CCL_NAMESPACE_END
