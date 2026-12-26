/* SPDX-FileCopyrightText: 2026 Pass2Path Team
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "blender/pass2path_capture.h"
#include "blender/pass2path_material.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DNA_camera_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"
#include "DNA_userdef_types.h"
#include "DNA_view3d_types.h"

#include "BKE_callbacks.hh"
#include "BKE_scene.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_build.hh"
#include "DEG_depsgraph_query.hh"

#include "RE_engine.h"

#include "RNA_prototypes.hh"
#include "RNA_access.hh"

#include "bpy_rna.hh"

#include "blender/device.h"
#include "blender/session.h"
#include "blender/sync.h"
#include "blender/util.h"

#include "device/device.h"
#include "integrator/path_trace.h"
#include "integrator/path_trace_tile.h"
#include "kernel/types.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/image.h"
#include "scene/integrator.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "session/output_driver.h"
#include "session/session.h"

#include "util/math.h"
#include "util/scoped_defer.h"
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

enum CaptureSchemaMode {
  CAPTURE_SCHEMA_LEGACY_V6 = 0,
  CAPTURE_SCHEMA_V7_BSDF = 1,
  CAPTURE_SCHEMA_V8_SYM121 = 2,
  CAPTURE_SCHEMA_V12 = 3,
};

class MemoryOutputDriver : public OutputDriver {
 public:
  explicit MemoryOutputDriver(std::vector<Pass2PathPass> requests) : requests_(std::move(requests)) {}

  void write_render_tile(const Tile &tile) override
  {
    const int w = tile.size.x;
    const int h = tile.size.y;
    if (w <= 0 || h <= 0) {
      return;
    }
    for (const Pass2PathPass &req : requests_) {
      CapturedPass &dst = captured[req.name];
      dst.width = w;
      dst.height = h;
      dst.channels = req.channels;
      dst.pixels.assign(size_t(w) * size_t(h) * size_t(req.channels), 0.0f);
      if (!tile.get_pass_pixels(req.name, req.channels, dst.pixels.data())) {
        captured.erase(req.name);
      }
    }
  }

  std::unordered_map<std::string, CapturedPass> captured;

 private:
  std::vector<Pass2PathPass> requests_;
};

bool use_sdpb(blender::Scene *scene, blender::ViewLayer *layer)
{
  blender::PointerRNA ptr = RNA_pointer_create_id_subdata(scene->id, blender::RNA_ViewLayer, layer);
  blender::PointerRNA cycles = RNA_pointer_get(&ptr, "cycles");
  return RNA_boolean_get(&cycles, "use_pass_sdpb");
}

std::vector<Pass2PathPass> build_pass2path_requests(const bool sdpb, const int schema_mode = 0)
{
  const bool need_v7_bsdf = (schema_mode >= CAPTURE_SCHEMA_V7_BSDF);
  const bool need_v8_sym121 = (schema_mode >= CAPTURE_SCHEMA_V8_SYM121);
  const bool need_v12 = (schema_mode >= CAPTURE_SCHEMA_V12);
  std::vector<Pass2PathPass> requests = {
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
  };
  pass2path_add_material_passes(requests, need_v7_bsdf);
  if (need_v8_sym121) {
    requests.insert(requests.end(), {
      {"Refraction Transport", PASS_REFRACTION_TRANSPORT, 3},
      {"Reflection Roughness", PASS_REFLECTION_ROUGHNESS, 1},
      {"Reflection Metallic", PASS_REFLECTION_METALLIC, 1},
      {"Reflection Position", PASS_REFLECTION_POSITION, 3},
      {"Reflection Transport", PASS_REFLECTION_TRANSPORT, 3},
    });
  }
  if (need_v12) {
    requests.push_back({"Sky Transmittance", PASS_SKY_TRANSMITTANCE, 3});
  }
  /* SDPB is a legacy layout. Never let a stale layer toggle register native
   * Emission under the same name as the compressed v7/v8 material AOV. */
  if (sdpb && !need_v7_bsdf) {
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

void set_scene_passes(Scene *scene, const std::vector<Pass2PathPass> &requests)
{
  const vector<Pass *> old_passes = scene->passes;
  scene->delete_nodes(set<Pass *>(old_passes.begin(), old_passes.end()));

  for (const Pass2PathPass &req : requests) {
    Pass *pass = scene->create_node<Pass>();
    pass->set_type(req.type);
    pass->set_name(ustring(req.name));
    pass->set_mode(PassMode::NOISY);
  }
  scene->film->tag_modified();
}

/* Configure the film before sync_materials, which resolves AOV slots, prunes
 * the graph and collects the attributes needed during geometry sync. */
void install_material_passes(Scene *scene, const std::vector<Pass2PathPass> &requests)
{
  scene->film->set_use_pass2path_materials(true);
  set_scene_passes(scene, requests);
}

void apply_pass2path_integrator_settings(Scene *scene,
                                         const blender::ViewLayer &view_layer,
                                         const int refraction_samples,
                                         const int aux_fork_depth,
                                         const float ao_distance,
                                         const int schema_mode = CAPTURE_SCHEMA_LEGACY_V6)
{
  /* Match render_dataset.py. Transparent traversal (including shadow rays)
   * has its own scene budget, independent of the indirect bounce limit. */
  Integrator *integrator = scene->integrator;
  integrator->set_max_bounce(0);
  integrator->set_max_diffuse_bounce(0);
  integrator->set_max_glossy_bounce(0);
  integrator->set_max_transmission_bounce(0);
  integrator->set_max_volume_bounce(0);
  integrator->set_transparent_min_bounce(integrator->get_transparent_max_bounce());
  integrator->set_refraction_samples(max(refraction_samples, 1));
  integrator->set_aux_fork_depth(clamp(aux_fork_depth, 1, 4));
  integrator->set_aux_radiance_merge(aux_fork_depth > 1);
  integrator->set_use_adaptive_sampling(false);
  integrator->set_use_denoise(false);
  integrator->set_ao_bounces(0);
  integrator->set_ao_factor(0.0f);
  integrator->set_ao_distance(max(ao_distance, 1e-4f));
  if (integrator->is_modified()) {
    integrator->tag_update(scene, Integrator::UPDATE_ALL);
  }

  /* Inference inputs share one scene-linear scale. The addon applies film
   * exposure to the finished prediction, as Cycles does to Combined.
   * For v12+, pass_alpha_threshold=0 eliminates the 0.50 alpha cliff so every
   * non-cutout primary layer writes a clean front G-buffer while the aux
   * refraction branch carries behind-surface geometry and Sky Transmittance. */
  scene->film->set_pass_alpha_threshold(
      (schema_mode >= CAPTURE_SCHEMA_V12) ? 0.0f : view_layer.pass_alpha_threshold);
  scene->film->set_exposure(1.0f);
  if (scene->background->get_transparent()) {
    scene->background->set_transparent(false);
    scene->background->tag_update(scene);
  }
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

constexpr const char *kIpcSessionOwnerCapsuleName = "pass2path.ipc_session_owner";

void pass2path_ipc_session_owner_destructor(PyObject *capsule)
{
  auto *session = static_cast<Session *>(
      PyCapsule_GetPointer(capsule, kIpcSessionOwnerCapsuleName));
  if (session != nullptr) {
    session->set_output_driver(nullptr);
    delete session;
  }
}

bool device_supports_gpu_ipc(const Device *dev)
{
  if (dev == nullptr) {
    return false;
  }
  return dev->info.type == DEVICE_CUDA || dev->info.type == DEVICE_OPTIX;
}

/* After the one-shot render and its BlenderSync have finished, the consumer
 * needs the device and RenderBuffers, but no geometry, BVH or textures. Free
 * those before loading the neural model. Session::device_free() would also
 * invalidate the exported allocation. Persistent viewports reuse their scene. */
void release_rendered_scene_for_ipc(Session &session)
{
  Scene *scene = session.scene.get();
  scene->device_free();
  scene->image_manager->device_free(scene);
}

void extract_passes_from_path_trace(PathTrace *pt,
                                    const std::vector<Pass2PathPass> &requests,
                                    std::unordered_map<std::string, CapturedPass> &out)
{
  if (pt == nullptr) {
    return;
  }
  PathTraceTile tile(*pt);
  MemoryOutputDriver driver(requests);
  driver.write_render_tile(tile);
  out = std::move(driver.captured);
}

PyObject *build_gpu_ipc_pydict(const PathTrace::GpuRenderBufferExport &exp,
                               const std::vector<Pass2PathPass> &requests,
                               unique_ptr<Session> owner_session)
{
  if (!exp.valid) {
    Py_RETURN_NONE;
  }

  PyObject *handle_bytes = PyBytes_FromStringAndSize(
      reinterpret_cast<const char *>(exp.ipc_handle), 64);
  if (handle_bytes == nullptr) {
    return nullptr;
  }

  PyObject *passes_meta = PyDict_New();
  if (passes_meta == nullptr) {
    Py_DECREF(handle_bytes);
    return nullptr;
  }

  const BufferParams &bp = exp.buffer_params;
  const int num_samples = exp.num_samples;
  const int aa_samples = max(bp.samples, 0);
  const int refr_samples_cfg = max(bp.refraction_samples, 1);

  for (const Pass2PathPass &req : requests) {
    const BufferPass *pass = bp.find_pass(req.name);
    if (pass == nullptr || pass->offset == PASS_UNUSED) {
      Py_DECREF(passes_meta);
      Py_DECREF(handle_bytes);
      PyErr_Format(PyExc_RuntimeError, "Missing GPU render pass '%s'", req.name);
      return nullptr;
    }
    const PassInfo info = pass->get_info();
    const bool is_aux = is_refraction_pass(pass->type) || is_reflection_pass(pass->type);
    const int mask_offset =
        is_refraction_surface_pass(pass->type) ?
            bp.get_pass_offset(PASS_REFRACTION_MASK) :
            (is_reflection_surface_pass(pass->type) ? bp.get_pass_offset(PASS_REFLECTION_MASK) :
                                                      PASS_UNUSED);
    const int divide_offset = bp.get_pass_offset(info.divide_type);

    float scale = info.scale;
    if (mask_offset != PASS_UNUSED) {
      scale = info.scale;
    }
    else if (info.use_filter) {
      if (is_aux) {
        const uint refr_n = film_refraction_sample_count(
            uint(max(num_samples, 0)), uint(aa_samples), uint(refr_samples_cfg));
        scale = (refr_n != 0) ? (info.scale / float(refr_n)) : 0.0f;
      }
      else {
        scale = (num_samples != 0) ? (info.scale / float(num_samples)) : 0.0f;
      }
    }
    const float exposure = info.use_exposure ? bp.exposure : 1.0f;
    const float scale_exposure = scale * exposure;
    const bool is_depth = (pass->type == PASS_DEPTH);

    PyObject *entry = Py_BuildValue(
        "{s:i,s:i,s:d,s:d,s:i,s:i,s:O}",
        "offset",
        pass->offset,
        "channels",
        req.channels,
        "scale_exposure",
        double(scale_exposure),
        "exposure",
        double(exposure),
        "mask_offset",
        mask_offset,
        "divide_offset",
        divide_offset,
        "is_depth",
        is_depth ? Py_True : Py_False);
    if (entry == nullptr) {
      Py_DECREF(passes_meta);
      Py_DECREF(handle_bytes);
      return nullptr;
    }
    PyDict_SetItemString(passes_meta, req.name, entry);
    Py_DECREF(entry);
  }

  PyObject *owner_obj = nullptr;
  if (owner_session) {
    Session *raw_sess = owner_session.release();
    owner_obj = PyCapsule_New(
        raw_sess, kIpcSessionOwnerCapsuleName, pass2path_ipc_session_owner_destructor);
    if (owner_obj == nullptr) {
      delete raw_sess;
      Py_DECREF(passes_meta);
      Py_DECREF(handle_bytes);
      return nullptr;
    }
  }
  else {
    Py_INCREF(Py_None);
    owner_obj = Py_None;
  }

  PyObject *ipc_dict = Py_BuildValue(
      "{s:N,s:i,s:i,s:i,s:i,s:i,s:i,s:i,s:K,s:N,s:N}",
      "handle",
      handle_bytes,
      "cuda_device",
      exp.cuda_device,
      "width",
      exp.width,
      "height",
      exp.height,
      "window_x",
      exp.window_x,
      "window_y",
      exp.window_y,
      "stride",
      exp.stride,
      "pass_stride",
      exp.pass_stride,
      "num_floats",
      static_cast<unsigned long long>(exp.num_floats),
      "passes",
      passes_meta,
      "owner",
      owner_obj);
  return ipc_dict;
}

PyObject *build_capture_result_dict(
    const std::unordered_map<std::string, CapturedPass> &captured_passes,
    const CapturedPass &captured_hdri,
    bool has_hdri,
    const PathTrace::GpuRenderBufferExport &gpu_ipc,
    const std::vector<Pass2PathPass> &requests,
    unique_ptr<Session> owner_session = nullptr)
{
  /* Never present a failed read as a physically valid all-zero pass. */
  if (!gpu_ipc.valid || !captured_passes.empty()) {
    for (const Pass2PathPass &pass : requests) {
      if (captured_passes.find(pass.name) == captured_passes.end()) {
        PyErr_Format(PyExc_RuntimeError, "Missing Cycles render pass '%s'", pass.name);
        return nullptr;
      }
    }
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

  PyObject *ipc_obj = nullptr;
  if (gpu_ipc.valid) {
    ipc_obj = build_gpu_ipc_pydict(gpu_ipc, requests, std::move(owner_session));
    if (ipc_obj == nullptr) {
      Py_DECREF(passes_dict);
      Py_DECREF(hdri_obj);
      return nullptr;
    }
  }
  else {
    Py_INCREF(Py_None);
    ipc_obj = Py_None;
  }

  PyObject *result = PyDict_New();
  if (result == nullptr) {
    Py_DECREF(passes_dict);
    Py_DECREF(hdri_obj);
    Py_DECREF(ipc_obj);
    return nullptr;
  }
  PyDict_SetItemString(result, "passes", passes_dict);
  PyDict_SetItemString(result, "hdri", hdri_obj);
  PyDict_SetItemString(result, "gpu_ipc", ipc_obj);
  Py_DECREF(passes_dict);
  Py_DECREF(hdri_obj);
  Py_DECREF(ipc_obj);
  return result;
}

void capture_world_hdri_in_session(Session *session,
                                   Scene *scene,
                                   const SessionParams &base_session_params,
                                   const std::vector<Pass2PathPass> &main_passes,
                                   const std::string &layer_name,
                                   int hdri_width,
                                   int hdri_height,
                                   int hdri_samples,
                                   CapturedPass &captured_hdri,
                                   bool &has_hdri,
                                   std::string &error_msg)
{
  /* Only replace camera inputs. Keep runtime state (device buffers and shutter
   * table ownership) on the live camera. Restore on cancellation and errors too. */
  Camera *cam = scene->camera;
  Camera saved;
  for (const SocketType &socket : cam->type->inputs) {
    saved.copy_value(socket, *cam, socket);
  }
  const auto restore = make_scoped_defer([&]() {
    session->set_output_driver(nullptr);
    for (const SocketType &socket : cam->type->inputs) {
      if (!cam->equals_value(saved, socket)) {
        cam->copy_value(socket, saved, socket);
      }
    }
    cam->tag_modified();
    scene->film->set_background_only(false);
    set_scene_passes(scene, main_passes);
  });

  /* No object visibility edits. The dicing camera remains the real camera. */
  scene->film->set_background_only(true);
  cam->set_camera_type(CAMERA_PANORAMA);
  cam->set_panorama_type(PANORAMA_EQUIRECTANGULAR);
  cam->set_latitude_min(-M_PI_2_F);
  cam->set_latitude_max(M_PI_2_F);
  cam->set_longitude_min(-M_PI_F);
  cam->set_longitude_max(M_PI_F);
  cam->set_use_spherical_stereo(false);
  cam->set_stereo_eye(Camera::STEREO_NONE);
  cam->set_use_perspective_motion(false);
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

  const std::vector<Pass2PathPass> hdri_requests = {{"Combined", PASS_COMBINED, 4}};
  set_scene_passes(scene, hdri_requests);

  SessionParams hdri_session_params = base_session_params;
  hdri_session_params.samples = max(hdri_samples, 1);

  BufferParams hdri_buf;
  hdri_buf.width = hdri_width;
  hdri_buf.height = hdri_height;
  hdri_buf.full_x = 0;
  hdri_buf.full_y = 0;
  hdri_buf.full_width = hdri_width;
  hdri_buf.full_height = hdri_height;
  hdri_buf.layer = layer_name;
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

}

/* A reference in a Python traceback can outlive the .blend file and even the
 * node type registry during shutdown. Release evaluated IDs while Blender can
 * still free them, and invalidate the RNA object if a caller kept a reference.
 * Use one stable callback per event: the add-on's Python handlers can finish
 * and release individual jobs during the same event dispatch. */
struct RenderSnapshot {
  blender::Depsgraph *graph;
  PyObject *rna;

  void release()
  {
    if (graph) {
      blender::pyrna_invalidate(reinterpret_cast<blender::BPy_DummyPointerRNA *>(rna));
      DEG_graph_free(graph);
      graph = nullptr;
    }
  }
};

struct RenderSnapshots {
  std::unordered_set<RenderSnapshot *> live;
  static constexpr blender::eCbEvent events[] = {blender::BKE_CB_EVT_LOAD_PRE,
                                                 blender::BKE_CB_EVT_UNDO_PRE,
                                                 blender::BKE_CB_EVT_REDO_PRE,
                                                 blender::BKE_CB_EVT_EXIT_PRE};
  blender::bCallbackFuncStore callbacks[std::size(events)] = {};

  RenderSnapshots()
  {
    for (size_t i = 0; i < std::size(events); i++) {
      callbacks[i].arg = this;
      callbacks[i].func = [](blender::Main *, blender::PointerRNA **, int, void *arg) {
        const PyGILState_STATE gil = PyGILState_Ensure();
        auto &live = static_cast<RenderSnapshots *>(arg)->live;
        for (RenderSnapshot *snapshot : live) {
          snapshot->release();
        }
        live.clear();
        PyGILState_Release(gil);
      };
      BKE_callback_add(&callbacks[i], events[i]);
    }
  }
};

}  // namespace

PyObject *pass2path_render_depsgraph_py(PyObject * /*self*/, PyObject *py_depsgraph)
{
  const auto *source = static_cast<blender::Depsgraph *>(pylong_as_ptr_or_null(py_depsgraph));
  if (source == nullptr) {
    PyErr_SetString(PyExc_ValueError, "Expected an evaluated dependency graph");
    return nullptr;
  }

  /* The UI graph can omit render-only objects and use different modifiers and
   * subdivision levels. Build a separate graph without changing the active
   * scene, frame, viewport flags, or the user's Render Result. */
  blender::Scene *scene = DEG_get_input_scene(source);
  blender::Depsgraph *graph = DEG_graph_new(
      DEG_get_bmain(source), scene, DEG_get_input_view_layer(source), blender::DAG_EVAL_RENDER);
  Py_BEGIN_ALLOW_THREADS;
  DEG_graph_build_from_view_layer(graph);
  DEG_evaluate_on_framechange(graph, BKE_scene_frame_get(scene));
  Py_END_ALLOW_THREADS;

  blender::PointerRNA ptr = blender::RNA_pointer_create_discrete(
      nullptr, blender::RNA_Depsgraph, graph);
  PyObject *rna_graph = blender::pyrna_struct_CreatePyObject(&ptr);
  if (rna_graph == nullptr) {
    DEG_graph_free(graph);
    return nullptr;
  }
  static RenderSnapshots snapshots;
  static constexpr const char *name = "pass2path.render_depsgraph";
  auto *snapshot = new RenderSnapshot{graph, rna_graph};
  PyObject *owner = PyCapsule_New(snapshot, name, [](PyObject *capsule) {
    auto *snapshot = static_cast<RenderSnapshot *>(PyCapsule_GetPointer(capsule, name));
    snapshots.live.erase(snapshot);
    snapshot->release();
    Py_DECREF(snapshot->rna);
    delete snapshot;
  });
  if (owner == nullptr) {
    snapshot->release();
    Py_DECREF(rna_graph);
    delete snapshot;
    return nullptr;
  }
  snapshots.live.insert(snapshot);
  return Py_BuildValue("(NO)", owner, rna_graph);
}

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
  int use_gpu_ipc = 0;
  int verify_readback = 0;
  int schema_mode = CAPTURE_SCHEMA_LEGACY_V6;
  int aux_fork_depth = 1;

  if (!PyArg_ParseTuple(args,
                        "OOOOOOOiiiiiiiif|iiip",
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
                        &ao_distance,
                        &use_gpu_ipc,
                        &schema_mode,
                        &aux_fork_depth,
                        &verify_readback))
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
  PathTrace::GpuRenderBufferExport gpu_ipc_export;
  const std::vector<Pass2PathPass> pass_requests = build_pass2path_requests(
      use_sdpb(b_scene, b_view_layer), schema_mode);
  unique_ptr<Session> owned_ipc_session;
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

    install_material_passes(scene, pass_requests);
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

    apply_pass2path_integrator_settings(
        scene, *b_view_layer, refraction_samples, aux_fork_depth, ao_distance, schema_mode);

    if (capture_hdri) {
      capture_world_hdri_in_session(session.get(),
                                    scene,
                                    session_params,
                                    pass_requests,
                                    b_view_layer->name,
                                    hdri_width,
                                    hdri_height,
                                    hdri_samples,
                                    captured_hdri,
                                    has_hdri,
                                    error_msg);
    }

    if (error_msg.empty()) {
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

      const bool try_gpu_ipc = (use_gpu_ipc != 0) && device_supports_gpu_ipc(session->device.get());
      MemoryOutputDriver *driver_ptr = nullptr;
      if (try_gpu_ipc) {
        session->set_output_driver(nullptr);
      }
      else {
        auto driver = make_unique<MemoryOutputDriver>(pass_requests);
        driver_ptr = driver.get();
        session->set_output_driver(std::move(driver));
      }

      session->progress.reset();
      session->reset(session_params, buffer_params);
      session->start();
      session->wait();

      if (session->progress.get_error()) {
        error_msg = session->progress.get_error_message();
      }
      else if (try_gpu_ipc) {
        PathTrace *pt = session->get_path_trace();
        if (pt != nullptr && pt->export_gpu_render_buffers_ipc(gpu_ipc_export) &&
            gpu_ipc_export.valid)
        {
          /* Diagnostics can compare CPU and IPC conversion on one realization
           * of the Monte Carlo samples without perturbing the production path. */
          if (verify_readback) {
            extract_passes_from_path_trace(pt, pass_requests, captured_passes);
          }
          sync.reset();
          release_rendered_scene_for_ipc(*session);
          owned_ipc_session = std::move(session);
        }
        else {
          extract_passes_from_path_trace(pt, pass_requests, captured_passes);
        }
      }
      else if (driver_ptr != nullptr) {
        captured_passes = std::move(driver_ptr->captured);
      }
    }

    if (session) {
      session->set_output_driver(nullptr);
    }
  }
  catch (const std::exception &e) {
    error_msg = e.what();
  }
  Py_END_ALLOW_THREADS;

  if (!error_msg.empty()) {
    PyErr_SetString(PyExc_RuntimeError, error_msg.c_str());
    return nullptr;
  }

  return build_capture_result_dict(captured_passes,
                                   captured_hdri,
                                   has_hdri,
                                   gpu_ipc_export,
                                   pass_requests,
                                   std::move(owned_ipc_session));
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

    const std::vector<Pass2PathPass> requests = {{"Combined", PASS_COMBINED, 4}};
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
  int schema_mode = CAPTURE_SCHEMA_LEGACY_V6;
  std::vector<Pass2PathPass> pass_requests;

  const blender::UserDef *bound_userpref = nullptr;
  const blender::Main *bound_data = nullptr;
  const blender::Scene *bound_scene = nullptr;

  bool initialized = false;
  bool needs_sync = true;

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
  int use_gpu_ipc = 0;
  int schema_mode = CAPTURE_SCHEMA_LEGACY_V6;
  int aux_fork_depth = 1;

  if (!PyArg_ParseTuple(args,
                        "OOOOOOOiiiiiiiif|iii",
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
                        &ao_distance,
                        &use_gpu_ipc,
                        &schema_mode,
                        &aux_fork_depth))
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
  PathTrace::GpuRenderBufferExport gpu_ipc_export;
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
    const bool ptrs_changed = (vp->sdpb != sdpb || vp->schema_mode != schema_mode ||
                               vp->bound_userpref != b_userpref || vp->bound_data != b_data ||
                               vp->bound_scene != b_scene);
    const bool params_changed =
        (!vp->initialized || vp->session == nullptr || vp->sync == nullptr || ptrs_changed ||
         vp->base_scene_params.modified(scene_params) ||
         vp->base_session_params.device != session_params.device);

    if (params_changed) {
      vp->reset_session();
      vp->sdpb = sdpb;
      vp->schema_mode = schema_mode;
      vp->pass_requests = build_pass2path_requests(sdpb, schema_mode);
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
      install_material_passes(vp->session->scene.get(), vp->pass_requests);
    }

    Session *session = vp->session.get();
    Scene *scene = session->scene.get();
    BlenderSync *sync = vp->sync.get();

    if (vp->needs_sync) {
      sync->reset(*b_data, *b_scene);
      sync->sync_view_layer(*b_view_layer);
    }
    if (is_viewport) {
      sync->sync_view(b_depsgraph, b_v3d, b_rv3d, width, height);
    }
    else {
      sync->sync_camera(b_scene->r, width, height, "");
    }
    if (vp->needs_sync) {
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

      vp->needs_sync = false;
    }
    apply_pass2path_integrator_settings(
        scene, *b_view_layer, refraction_samples, aux_fork_depth, ao_distance, schema_mode);

    /* Optional equirectangular World HDRI capture runs BEFORE the main pass so the main
     * Pass2Path GPU RenderBuffers remain resident at exit for zero-copy CUDA IPC export. */
    if (capture_hdri) {
      capture_world_hdri_in_session(session,
                                    scene,
                                    session_params,
                                    vp->pass_requests,
                                    b_view_layer->name,
                                    hdri_width,
                                    hdri_height,
                                    hdri_samples,
                                    captured_hdri,
                                    has_hdri,
                                    error_msg);
    }

    if (error_msg.empty()) {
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

      const bool try_gpu_ipc = (use_gpu_ipc != 0) && device_supports_gpu_ipc(session->device.get());
      MemoryOutputDriver *driver_ptr = nullptr;
      if (try_gpu_ipc) {
        session->set_output_driver(nullptr);
      }
      else {
        auto driver = make_unique<MemoryOutputDriver>(vp->pass_requests);
        driver_ptr = driver.get();
        session->set_output_driver(std::move(driver));
      }

      session->progress.reset();
      session->reset(session_params, buffer_params);
      session->start();
      session->wait();

      if (session->progress.get_error()) {
        error_msg = session->progress.get_error_message();
      }
      else if (try_gpu_ipc) {
        PathTrace *pt = session->get_path_trace();
        if (pt == nullptr || !pt->export_gpu_render_buffers_ipc(gpu_ipc_export) ||
            !gpu_ipc_export.valid)
        {
          extract_passes_from_path_trace(pt, vp->pass_requests, captured_passes);
        }
      }
      else if (driver_ptr != nullptr) {
        captured_passes = std::move(driver_ptr->captured);
      }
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

  return build_capture_result_dict(
      captured_passes, captured_hdri, has_hdri, gpu_ipc_export, vp->pass_requests, nullptr);
}

/* ---------------------------------------------------------------------------
 * Non-Blocking Async Cycles & Pass2Path Capture Jobs (for Render & Compare UI)
 * --------------------------------------------------------------------------- */

namespace {

constexpr const char *kAsyncJobCapsuleName = "pass2path.async_job";

struct Pass2PathAsyncJob {
  blender::RenderEngine dummy_engine{};
  unique_ptr<Session> session;
  /* Must stay alive for the duration of rendering: ~BlenderSync() destroys its id_maps,
   * which call scene->delete_nodes() on all synced objects, geometries, lights, and shaders.
   * Must be destroyed before `session` so `session->scene` is still valid during teardown. */
  unique_ptr<BlenderSync> sync;
  MemoryOutputDriver *driver_ptr = nullptr;
  std::thread worker;
  std::mutex result_mutex;

  bool is_passes_job = false;
  bool capture_hdri = false;
  bool use_gpu_ipc = false;
  int hdri_width = 1024;
  int hdri_height = 512;
  int hdri_samples = 16;
  std::string layer_name;
  SessionParams main_session_params;
  BufferParams main_buffer_params;
  std::vector<Pass2PathPass> pass_requests;

  std::atomic<bool> done{false};
  std::atomic<bool> cancelled{false};
  std::atomic<bool> in_hdri_stage{false};

  std::string error_msg;
  std::unordered_map<std::string, CapturedPass> captured_passes;
  CapturedPass captured_hdri;
  CapturedPass captured_combined;
  PathTrace::GpuRenderBufferExport gpu_ipc_export;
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
    sync.reset();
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

    job->sync = make_unique<BlenderSync>(
        job->dummy_engine, *b_data, *b_scene, scene, false, false, job->session->progress);
    job->sync->sync_view_layer(*b_view_layer);
    job->sync->sync_camera(b_scene->r, width, height, "");
    job->sync->sync_data(b_scene->r,
                         *b_depsgraph,
                         nullptr,
                         nullptr,
                         nullptr,
                         width,
                         height,
                         session_params.denoise_device);

    scene->image_manager->device_load_builtin(
        job->session->device.get(), scene, job->session->progress);

    const std::vector<Pass2PathPass> requests = {{"Combined", PASS_COMBINED, 4}};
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
  int use_gpu_ipc = 0;
  int schema_mode = CAPTURE_SCHEMA_LEGACY_V6;
  int aux_fork_depth = 1;

  if (!PyArg_ParseTuple(args,
                        "OOOiiiiiiiif|iii",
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
                        &ao_distance,
                        &use_gpu_ipc,
                        &schema_mode,
                        &aux_fork_depth))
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
  job->use_gpu_ipc = (use_gpu_ipc != 0);
  job->hdri_width = hdri_width;
  job->hdri_height = hdri_height;
  job->hdri_samples = max(hdri_samples, 1);
  job->layer_name = b_view_layer->name;
  job->pass_requests = build_pass2path_requests(use_sdpb(b_scene, b_view_layer), schema_mode);
  std::string init_error;

  try {
    SessionParams session_params = BlenderSync::get_session_params(
        job->dummy_engine, *b_userpref, *b_scene, true, 1.0f);
    configure_session_params_for_capture(session_params, feature_samples);
    job->main_session_params = session_params;

    SceneParams scene_params = BlenderSync::get_scene_params(
        *b_userpref, *b_data, *b_scene, true, false);
    scene_params.background = true;

    job->session = make_unique<Session>(session_params, scene_params);
    Scene *scene = job->session->scene.get();

    job->sync = make_unique<BlenderSync>(
        job->dummy_engine, *b_data, *b_scene, scene, false, false, job->session->progress);
    install_material_passes(scene, job->pass_requests);
    job->sync->sync_view_layer(*b_view_layer);
    job->sync->sync_camera(b_scene->r, width, height, "");
    job->sync->sync_data(b_scene->r,
                         *b_depsgraph,
                         nullptr,
                         nullptr,
                         nullptr,
                         width,
                         height,
                         session_params.denoise_device);

    scene->image_manager->device_load_builtin(
        job->session->device.get(), scene, job->session->progress);

    apply_pass2path_integrator_settings(
        scene, *b_view_layer, refraction_samples, aux_fork_depth, ao_distance, schema_mode);

    BufferParams buffer_params;
    buffer_params.width = width;
    buffer_params.height = height;
    buffer_params.full_x = 0;
    buffer_params.full_y = 0;
    buffer_params.full_width = width;
    buffer_params.full_height = height;
    buffer_params.layer = job->layer_name;
    buffer_params.view = "";
    job->main_buffer_params = buffer_params;

    scene->camera->set_full_width(width);
    scene->camera->set_full_height(height);
    scene->camera->set_border_left(0.0f);
    scene->camera->set_border_right(1.0f);
    scene->camera->set_border_bottom(0.0f);
    scene->camera->set_border_top(1.0f);
    scene->camera->tag_modified();

    job->worker = std::thread([job]() {
      try {
        Scene *scene = job->session->scene.get();
        std::string err;

        /* Capture HDRI FIRST (saving & restoring synced Camera state) so the main Pass2Path GPU
         * RenderBuffers remain resident for zero-copy CUDA IPC export at the end. */
        if (job->capture_hdri && !job->cancelled.load()) {
          job->in_hdri_stage.store(true);
          CapturedPass hdri_tmp;
          bool hdri_ok = false;
          capture_world_hdri_in_session(job->session.get(),
                                        scene,
                                        job->main_session_params,
                                        job->pass_requests,
                                        job->layer_name,
                                        job->hdri_width,
                                        job->hdri_height,
                                        job->hdri_samples,
                                        hdri_tmp,
                                        hdri_ok,
                                        err);
          {
            std::lock_guard<std::mutex> lock(job->result_mutex);
            if (!err.empty()) {
              job->error_msg = err;
            }
            else if (hdri_ok) {
              job->captured_hdri = std::move(hdri_tmp);
              job->has_hdri = true;
            }
          }

          job->in_hdri_stage.store(false);
        }

        if (err.empty() && !job->cancelled.load()) {
          const bool try_gpu_ipc =
              job->use_gpu_ipc && device_supports_gpu_ipc(job->session->device.get());
          MemoryOutputDriver *driver_ptr = nullptr;
          if (try_gpu_ipc) {
            job->session->set_output_driver(nullptr);
            job->driver_ptr = nullptr;
          }
          else {
            auto driver = make_unique<MemoryOutputDriver>(job->pass_requests);
            driver_ptr = driver.get();
            job->driver_ptr = driver_ptr;
            job->session->set_output_driver(std::move(driver));
          }

          job->session->progress.reset();
          job->session->reset(job->main_session_params, job->main_buffer_params);
          job->session->start();
          job->session->wait();

          std::lock_guard<std::mutex> lock(job->result_mutex);
          if (job->cancelled.load()) {
            /* Cancelled. */
          }
          else if (job->session->progress.get_error()) {
            job->error_msg = job->session->progress.get_error_message();
          }
          else if (try_gpu_ipc) {
            PathTrace *pt = job->session->get_path_trace();
            if (pt == nullptr || !pt->export_gpu_render_buffers_ipc(job->gpu_ipc_export) ||
                !job->gpu_ipc_export.valid)
            {
              extract_passes_from_path_trace(pt, job->pass_requests, job->captured_passes);
            }
          }
          else if (driver_ptr != nullptr) {
            job->captured_passes = std::move(driver_ptr->captured);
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
      prog = job->in_hdri_stage.load() ? (0.15 * raw_prog) : (0.15 + 0.85 * raw_prog);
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

  bool keep_session_for_ipc = false;
  Py_BEGIN_ALLOW_THREADS;
  if (job->worker.joinable()) {
    job->worker.join();
  }
  job->sync.reset();
  keep_session_for_ipc = job->is_passes_job && job->gpu_ipc_export.valid &&
                         !job->cancelled.load() && job->error_msg.empty();
  if (job->session) {
    job->session->set_output_driver(nullptr);
    if (keep_session_for_ipc) {
      release_rendered_scene_for_ipc(*job->session);
    }
    else {
      job->session.reset();
    }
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
    return build_capture_result_dict(job->captured_passes,
                                     job->captured_hdri,
                                     job->has_hdri,
                                     job->gpu_ipc_export,
                                     job->pass_requests,
                                     keep_session_for_ipc ? std::move(job->session) : nullptr);
  }
  return captured_pass_to_pytuple(job->captured_combined);
}

CCL_NAMESPACE_END
