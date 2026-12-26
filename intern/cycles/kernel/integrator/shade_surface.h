/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/path_state.h"
#include "kernel/integrator/surface_shader.h"

#include "kernel/film/data_passes.h"
#include "kernel/film/denoising_passes.h"
#include "kernel/film/light_passes.h"
#include "kernel/film/refraction_passes.h"

#include "kernel/light/sample.h"

#include "kernel/geom/motion_triangle.h"
#include "kernel/geom/triangle.h"

#include "kernel/integrator/guiding.h"
#include "kernel/integrator/shadow_linking.h"
#include "kernel/integrator/subsurface.h"
#include "kernel/integrator/volume_stack.h"

#include "kernel/types.h"
#include "util/math_intersect.h"

CCL_NAMESPACE_BEGIN

ccl_device_forceinline void integrate_surface_shader_setup(KernelGlobals kg,
                                                           ConstIntegratorState state,
                                                           ccl_private ShaderData *sd)
{
  Intersection isect ccl_optional_struct_init;
  integrator_state_read_isect(state, &isect);

  Ray ray ccl_optional_struct_init;
  integrator_state_read_ray(state, &ray);

  shader_setup_from_ray(kg, sd, &ray, &isect);

#ifdef __SPECTRAL__
  shader_setup_wavelength(kg, sd, state);
#endif
}

ccl_device_forceinline float3 integrate_surface_ray_offset(KernelGlobals kg,
                                                           const ccl_private ShaderData *sd,
                                                           const float3 ray_P,
                                                           const float3 ray_D)
{
  /* No ray offset needed for other primitive types. */
  if (!(sd->type & PRIMITIVE_TRIANGLE)) {
    return ray_P;
  }

  /* Self intersection tests already account for the case where a ray hits the
   * same primitive. However precision issues can still cause neighboring
   * triangles to be hit. Here we test if the ray-triangle intersection with
   * the same primitive would miss, implying that a neighboring triangle would
   * be hit instead.
   *
   * This relies on triangle intersection to be watertight, and the object inverse
   * object transform to match the one used by ray intersection exactly.
   *
   * Potential improvements:
   * - It appears this happens when either barycentric coordinates are small,
   *   or dot(sd->Ng, ray_D)  is small. Detect such cases and skip test?
   * - Instead of ray offset, can we tweak P to lie within the triangle?
   */

  /* TODO: Investigate if there are better ray offsetting algorithms for each BVH.
   * Cycles and Custom BVH triangle tests aren't numerically identical, meaning
   * this method isn't ideal for them. */

  float3 verts[3];
  if (sd->type == PRIMITIVE_TRIANGLE) {
    triangle_vertices(kg, sd->object, sd->prim, verts);
  }
  else {
    kernel_assert(sd->type == PRIMITIVE_MOTION_TRIANGLE);
    motion_triangle_vertices(kg, sd->object, sd->prim, sd->time, verts);
  }

  float3 local_ray_P = ray_P;
  float3 local_ray_D = ray_D;

  if (!(sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform itfm = object_get_inverse_transform(kg, sd);
    local_ray_P = transform_point(&itfm, local_ray_P);
    local_ray_D = transform_direction(&itfm, local_ray_D);
  }

  if (ray_triangle_intersect_self(local_ray_P, local_ray_D, verts)) {
    return ray_P;
  }
  return ray_offset(ray_P, (dot(ray_D, sd->Ng) < 0.0f) ? -sd->Ng : sd->Ng);
}

ccl_device_forceinline bool integrate_surface_holdout(KernelGlobals kg,
                                                      ConstIntegratorState state,
                                                      ccl_private ShaderData *sd,
                                                      ccl_global float *ccl_restrict render_buffer)
{
  /* Write holdout transparency to render buffer and stop if fully holdout. */
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  if (((sd->runtime_flag & SR_HOLDOUT) || (sd->object_flag & SD_OBJECT_HOLDOUT_MASK)) &&
      (path_flag & PATH_RAY_TRANSPARENT_BACKGROUND))
  {
    const Spectrum holdout_weight = surface_shader_apply_holdout(sd);
    const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
    const float transparent = average(holdout_weight * throughput);
    film_write_holdout(kg, state, path_flag, transparent, render_buffer);
    if (isequal(holdout_weight, one_spectrum())) {
      return false;
    }
  }

  return true;
}

ccl_device_forceinline void integrate_surface_emission(KernelGlobals kg,
                                                       IntegratorState state,
                                                       const ccl_private ShaderData *sd,
                                                       ccl_global float *ccl_restrict
                                                           render_buffer)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

#ifdef __LIGHT_LINKING__
  if (!(path_visibility & PATH_RAY_VISIBILITY_CAMERA) &&
      !light_link_object_match(kg, light_link_receiver_forward(kg, state), sd->object))
  {
    return;
  }
#endif

#ifdef __SHADOW_LINKING__
  /* Indirect emission of shadow-linked emissive surfaces is done via shadow rays to dedicated
   * light sources. */
  if (kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING) {
    if (!(path_visibility & PATH_RAY_VISIBILITY_CAMERA) &&
        kernel_data_fetch(objects, sd->object).shadow_set_membership != LIGHT_LINK_MASK_ALL)
    {
      return;
    }
  }
#endif

  /* Evaluate emissive closure. */
  const Spectrum L = surface_shader_emission(sd);

  const float mis_weight = light_sample_mis_weight_forward_surface(
      kg, state, path_visibility, path_flag, sd);

  guiding_record_surface_emission(kg, state, L, mis_weight);
  film_write_surface_emission(
      kg, state, L, mis_weight, render_buffer, object_lightgroup(kg, sd->object));
}

ccl_device int integrate_surface_ray_portal(KernelGlobals kg,
                                            IntegratorState state,
                                            ccl_private ShaderData *sd,
                                            const ccl_private ShaderClosure *sc)
{
  const ccl_private RayPortalClosure *pc = (const ccl_private RayPortalClosure *)sc;

  float sum_sample_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      sum_sample_weight += sc->sample_weight;
    }
  }
  if (sum_sample_weight <= 0.0f) {
    return LABEL_NONE;
  }

  if (len_squared(sd->P - pc->P) > 1e-9f) {
    /* if the ray origin is changed, unset the current object,
     * so we can potentially hit the same polygon again */
    INTEGRATOR_STATE_WRITE(state, isect, object) = OBJECT_NONE;
    INTEGRATOR_STATE_WRITE(state, ray, P) = pc->P;
  }
  else {
    INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, pc->P, pc->D);
  }
  INTEGRATOR_STATE_WRITE(state, ray, D) = pc->D;
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
  INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
#endif

  const float pick_pdf = pc->sample_weight / sum_sample_weight;
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= pc->weight / pick_pdf;

  const int label = LABEL_TRANSMIT | LABEL_RAY_PORTAL;
  path_state_next(kg, state, label, sd->runtime_flag);

  return label;
}

/* Branch off a shadow path and initialize common part of it.
 * THe common is between the surface shading and configuration of a special shadow ray for the
 * shadow linking. */
ccl_device_inline IntegratorShadowState
integrate_direct_light_shadow_init_common(KernelGlobals kg,
                                          IntegratorState state,
                                          const ccl_private Ray *ccl_restrict ray,
                                          const Spectrum bsdf_spectrum,
                                          const int light_group,
                                          const int mnee_vertex_count,
                                          const bool constant_light_shader)
{
  const DeviceKernel next_kernel = (constant_light_shader) ?
                                       DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW :
                                       DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE;

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state;
#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    /* Reuse shadow path that was already allocated by intersect_mnee. */
    shadow_state = integrator_state_get_mnee_shadow_state(state);
    integrator_shadow_path_next(
        shadow_state, DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING, next_kernel);
  }
  else
#endif
  {
    shadow_state = integrator_shadow_path_init(kg, state, next_kernel, false);
  }

#ifdef __VOLUME__
  /* Copy volume stack and enter/exit volume. */
  integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
#endif

  /* Write shadow ray and associated state to global memory. */
  integrator_state_write_shadow_ray(shadow_state, ray);
  integrator_state_write_shadow_ray_self(shadow_state, ray);

  /* Copy state from main path to shadow path. */
  const Spectrum unlit_throughput = INTEGRATOR_STATE(state, path, throughput);
  /* Keep the existing Direct pass local (or Fresnel-weighted for secondary fork branches).
   * Carry the exact physical optical throughput on the same shadow ray for joint Transport. */
  const bool auxiliary = (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_AUX_PASS) != 0;
  const bool aux_secondary = auxiliary && aux_path_is_secondary(state);
  const float aux_rad_w = aux_secondary ? INTEGRATOR_STATE(state, path, aux_radiance_weight) : 1.0f;
  const Spectrum throughput = auxiliary ? (aux_secondary ? (bsdf_spectrum * aux_rad_w) : bsdf_spectrum) :
                                          (unlit_throughput * bsdf_spectrum);
  if (auxiliary && (kernel_data.kernel_features & KERNEL_FEATURE_AUX_TRANSPORT)) {
    const Spectrum safe_beta = max(unlit_throughput, zero_spectrum());
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, unshadowed_throughput) =
        aux_secondary ? (safe_beta / fmaxf(aux_rad_w, 1e-6f)) : safe_beta;
  }

  if (!(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bsdf_eval_average) = average(bsdf_spectrum);
  }

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_pixel) = INTEGRATOR_STATE(
      state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, sample) = INTEGRATOR_STATE(
      state, path, sample);

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transparent_bounce) = INTEGRATOR_STATE(
      state, path, transparent_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, glossy_bounce) = INTEGRATOR_STATE(
      state, path, glossy_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = throughput;

  if ((kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, portal_bounce) = INTEGRATOR_STATE(
        state, path, portal_bounce);
  }

#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transmission_bounce) =
        INTEGRATOR_STATE(state, path, transmission_bounce) + mnee_vertex_count - 1;
    INTEGRATOR_STATE_WRITE(shadow_state,
                           shadow_path,
                           diffuse_bounce) = INTEGRATOR_STATE(state, path, diffuse_bounce) + 1;
    INTEGRATOR_STATE_WRITE(shadow_state,
                           shadow_path,
                           bounce) = INTEGRATOR_STATE(state, path, bounce) + mnee_vertex_count;
  }
  else
#endif
  {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transmission_bounce) = INTEGRATOR_STATE(
        state, path, transmission_bounce);
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, diffuse_bounce) = INTEGRATOR_STATE(
        state, path, diffuse_bounce);
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bounce) = INTEGRATOR_STATE(
        state, path, bounce);
  }

  /* Write Light-group, +1 as light-group is int but we need to encode into a uint8_t. */
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, lightgroup) = light_group + 1;

#if defined(__PATH_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, unlit_throughput) = unlit_throughput;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, path_segment) = INTEGRATOR_STATE(
        state, guiding, path_segment);
    INTEGRATOR_STATE(shadow_state, shadow_path, guiding_light_linking_mis_weight) = 0.0f;
  }
#endif

  return shadow_state;
}

/* Path tracing: sample point on light and evaluate light shader, then
 * queue shadow ray to be traced. */
template<uint64_t node_feature_mask>
#if defined(__KERNEL_HIP__) || defined(__KERNEL_OPTIX__)
/* Inlining the function makes gfx1102 crash rendering principled_bsdf_bevel_emission_137420.blend
 * using SDK 7.2.1, and causes severe PTX bloat / optixModuleCreate stalls on OptiX when also
 * called from Pass2Path auxiliary continuation paths. */
ccl_device_noinline
#elif defined(__KERNEL_GPU__)
ccl_device_forceinline
#else
/* MSVC has very long compilation time (x20) if we force inline this function */
ccl_device
#endif
    ShaderEvalResult integrate_surface_direct_light(KernelGlobals kg,
                                                    IntegratorState state,
                                                    ccl_private ShaderData *sd,
                                                    const ccl_private RNGState *rng_state)
{
  /* Test if there is a light or BSDF that needs direct light. */
  if (!(kernel_data.integrator.use_direct_light && (sd->runtime_flag & SR_BSDF_HAS_EVAL))) {
    return SHADER_EVAL_EMPTY;
  }

  LightSample ls ccl_optional_struct_init;
  int mnee_vertex_count = 0;  // NOLINT

#ifdef __MNEE__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    /* MNEE already sampled a light and caustics casters. */
    integrator_state_read_mnee(state, &ls, &mnee_vertex_count);
  }
  else
#endif
  {
    /* Sample position on a light. */
    const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
    const uint bounce = INTEGRATOR_STATE(state, path, bounce);
    const float3 rand_light = path_state_rng_3D(kg, rng_state, PRNG_LIGHT);

    if (!light_sample_from_position(kg,
                                    rand_light,
                                    sd->time,
                                    sd->P,
                                    sd->N,
                                    light_link_receiver_nee(kg, sd),
                                    sd->runtime_flag,
                                    bounce,
                                    path_flag,
                                    &ls))
    {
      return SHADER_EVAL_EMPTY;
    }
  }

  kernel_assert(ls.pdf != 0.0f);

  const bool is_transmission = dot(ls.D, sd->N) < 0.0f;

  if (ls.prim != PRIM_NONE && ls.prim == sd->prim && ls.object == sd->object) {
    /* Skip self intersection if light direction lies in the same hemisphere as the geometric
     * normal. */
    if (dot(ls.D, is_transmission ? -sd->Ng : sd->Ng) > 0.0f) {
      return SHADER_EVAL_EMPTY;
    }
  }

#ifdef __MNEE__
  /* On a caustic caster, a caustic light's contribution is delivered to receivers by
   * MNEE and does not need to be computed again here. */
  if (kernel_data.kernel_features & KERNEL_FEATURE_MNEE) {
    if (mnee_vertex_count == 0 && is_transmission &&
        (sd->object_flag & SD_OBJECT_CAUSTICS_CASTER) && ls.type != LIGHT_TRIANGLE &&
        kernel_data_fetch(lights, ls.prim).use_caustics)
    {
      return SHADER_EVAL_EMPTY;
    }
  }
#endif

  /* Evaluate constant part of light shader, rest will optionally be done in another kernel. */
  Spectrum light_shader_eval ccl_optional_struct_init;
  const bool is_constant_light_shader = light_sample_shader_eval_nee_constant(
      kg, ls.shader, ls.prim, ls.type != LIGHT_TRIANGLE, light_shader_eval);

  /* Evaluate BSDF. */
  BsdfEval bsdf_eval ccl_optional_struct_init;
  float avg_roughness_squared = 0.0f;
  const float bsdf_pdf = surface_shader_bsdf_eval(
      kg, state, sd, ls.D, &bsdf_eval, ls.shader, avg_roughness_squared);

  Ray ray ccl_optional_struct_init;

#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    light_shader_eval *= integrator_state_read_mnee_throughput(state);
    bsdf_eval_mul(&bsdf_eval, light_shader_eval);

    if (bsdf_eval_is_zero(&bsdf_eval)) {
      return SHADER_EVAL_EMPTY;
    }

    integrator_state_read_mnee_ray(state, &ls, &ray);
  }
  else
#endif /* __MNEE__ */
  {
    const float mis_weight = (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_AUX_PASS) ?
                                 1.0f :
                                 light_sample_mis_weight_nee(kg, ls.pdf, bsdf_pdf);
    bsdf_eval_mul(&bsdf_eval, light_shader_eval * ls.eval_fac / ls.pdf * mis_weight);

    /* Path termination for constant light shader. */
    if (is_constant_light_shader && !(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
      const float terminate = path_state_rng_light_termination(kg, rng_state);
      if (light_sample_terminate(kg, &bsdf_eval, terminate)) {
        return SHADER_EVAL_EMPTY;
      }
    }
    /* For non-constant light shader, probabilistic termination happens in
     * SHADE_LIGHT_NEE when the full contribution is known. */
    else if (bsdf_eval_is_zero(&bsdf_eval)) {
      return SHADER_EVAL_EMPTY;
    }

    /* Create shadow ray. */
    light_sample_to_surface_shadow_ray(kg, sd, &ls, &ray);

#ifdef __RAY_DIFFERENTIALS__
    /* Widen ray differences, with same logic as forward sampling to ensure
     * both MIS strategies converge to the same result. */
    ray.dD = bsdf_widen_dD(kg, INTEGRATOR_STATE(state, ray, dD), avg_roughness_squared);
#endif
  }

  if (ray.self.object != OBJECT_NONE) {
    ray.P = integrate_surface_ray_offset(kg, sd, ray.P, ray.D);
  }

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state = integrate_direct_light_shadow_init_common(
      kg,
      state,
      &ray,
      bsdf_eval_sum(&bsdf_eval),
      ls.group,
      mnee_vertex_count,
      is_constant_light_shader);

  if (is_transmission) {
#ifdef __VOLUME__
    volume_stack_enter_exit<true>(kg, shadow_state, sd);
#endif
  }

  uint32_t shadow_flag = INTEGRATOR_STATE(state, path, flag);

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    PackedSpectrum pass_diffuse_weight;
    PackedSpectrum pass_glossy_weight;

    if (shadow_flag & PATH_RAY_ANY_PASS) {
      /* Indirect bounce, use weights from earlier surface or volume bounce. */
      pass_diffuse_weight = INTEGRATOR_STATE(state, path, pass_diffuse_weight);
      pass_glossy_weight = INTEGRATOR_STATE(state, path, pass_glossy_weight);
    }
    else {
      /* Direct light, use BSDFs at this bounce. */
      shadow_flag |= PATH_RAY_SURFACE_PASS;
      pass_diffuse_weight = PackedSpectrum(bsdf_eval_pass_diffuse_weight(&bsdf_eval));
      pass_glossy_weight = PackedSpectrum(bsdf_eval_pass_glossy_weight(&bsdf_eval));
    }

    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_diffuse_weight) = pass_diffuse_weight;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_glossy_weight) = pass_glossy_weight;
  }

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, visibility) = INTEGRATOR_STATE(
      state, path, visibility);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, flag) = shadow_flag;

  return SHADER_EVAL_OK;
}

/* Path tracing: bounce off or through surface with new direction. */
ccl_device_forceinline int integrate_surface_bsdf_bssrdf_bounce(
    KernelGlobals kg,
    IntegratorState state,
    ccl_private ShaderData *sd,
    const ccl_private RNGState *rng_state)
{
  /* Sample BSDF or BSSRDF. */
  if (!(sd->runtime_flag & (SR_BSDF | SR_BSSRDF))) {
    return LABEL_NONE;
  }

  float3 rand_bsdf = path_state_rng_3D(kg, rng_state, PRNG_SURFACE_BSDF);
  const ccl_private ShaderClosure *sc = surface_shader_bsdf_bssrdf_pick(sd, &rand_bsdf);

#ifdef __SUBSURFACE__
  /* BSSRDF closure, we schedule subsurface intersection kernel. */
  if (CLOSURE_IS_BSSRDF(sc->type)) {
    return subsurface_bounce(kg, state, sd, sc);
  }
#endif
  if (CLOSURE_IS_RAY_PORTAL(sc->type)) {
    return integrate_surface_ray_portal(kg, state, sd, sc);
  }

  /* BSDF closure, sample direction. */
  float bsdf_pdf = 0.0f;
  float unguided_bsdf_pdf = 0.0f;
  BsdfEval bsdf_eval ccl_optional_struct_init;
  float3 bsdf_wo ccl_optional_struct_init;
  int label;

  float2 bsdf_sampled_roughness = make_float2(1.0f, 1.0f);
  float bsdf_eta = 1.0f;
  float mis_pdf = 1.0f;

  float bsdf_avg_roughness_squared = 0.0f;

#if defined(__PATH_GUIDING__) && PATH_GUIDING_LEVEL >= 4
  if (kernel_data.integrator.use_surface_guiding &&
      (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING))
  {
    label = surface_shader_bsdf_guided_sample_closure(kg,
                                                      state,
                                                      sd,
                                                      sc,
                                                      rand_bsdf,
                                                      &bsdf_eval,
                                                      &bsdf_wo,
                                                      &bsdf_pdf,
                                                      &mis_pdf,
                                                      &unguided_bsdf_pdf,
                                                      &bsdf_sampled_roughness,
                                                      &bsdf_eta,
                                                      rng_state,
                                                      bsdf_avg_roughness_squared);

    if (bsdf_pdf == 0.0f || bsdf_eval_is_zero(&bsdf_eval)) {
      return LABEL_NONE;
    }

    INTEGRATOR_STATE_WRITE(state, path, unguided_throughput) *= bsdf_pdf / unguided_bsdf_pdf;
  }
  else
#endif
  {
    label = surface_shader_bsdf_sample_closure(kg,
                                               sd,
                                               sc,
                                               rand_bsdf,
                                               &bsdf_eval,
                                               &bsdf_wo,
                                               &bsdf_pdf,
                                               &bsdf_sampled_roughness,
                                               &bsdf_eta,
                                               bsdf_avg_roughness_squared);

    if (bsdf_pdf == 0.0f || bsdf_eval_is_zero(&bsdf_eval)) {
      return LABEL_NONE;
    }
    mis_pdf = bsdf_pdf;
    unguided_bsdf_pdf = bsdf_pdf;
  }

  if (label & LABEL_TRANSPARENT) {
    /* Only need to modify start distance for transparent. */
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);
  }
  else {
    /* Setup ray with changed origin and direction. */
    const float3 D = normalize(bsdf_wo);
    INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, sd->P, D);
    INTEGRATOR_STATE_WRITE(state, ray, D) = D;
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
    INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);

    /* Widen ray differences, with same logic as NEE sampling to ensure
     * both MIS strategies converge to the same result. */
    const float dD = bsdf_widen_dD(
        kg, INTEGRATOR_STATE(state, ray, dD), bsdf_avg_roughness_squared);
    INTEGRATOR_STATE_WRITE(state, ray, dD) = dD;
#endif
  }

  /* Update throughput. */
  const Spectrum bsdf_weight = bsdf_eval_sum(&bsdf_eval) / bsdf_pdf;
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= bsdf_weight;

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    if (INTEGRATOR_STATE(state, path, bounce) == 0) {
      INTEGRATOR_STATE_WRITE(state, path, pass_diffuse_weight) = bsdf_eval_pass_diffuse_weight(
          &bsdf_eval);
      INTEGRATOR_STATE_WRITE(state, path, pass_glossy_weight) = bsdf_eval_pass_glossy_weight(
          &bsdf_eval);
    }
  }

  /* Update path state */
  if (!(label & LABEL_TRANSPARENT)) {
    const float min_ray_pdf = INTEGRATOR_STATE(state, path, min_ray_pdf);
    INTEGRATOR_STATE_WRITE(state, path, mis_ray_pdf) = mis_pdf;
    INTEGRATOR_STATE_WRITE(state, path, mis_origin_n) = sd->N;
    INTEGRATOR_STATE_WRITE(state, path, min_ray_pdf) = fminf(unguided_bsdf_pdf, min_ray_pdf);

#ifdef __LIGHT_LINKING__
    if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) {
      INTEGRATOR_STATE_WRITE(state, path, mis_ray_object) = sd->object;
    }
#endif
  }

  path_state_next(kg, state, label, sd->runtime_flag);

  guiding_record_surface_bounce(kg,
                                state,
                                bsdf_weight,
                                bsdf_pdf,
                                sd->N,
                                normalize(bsdf_wo),
                                bsdf_sampled_roughness,
                                bsdf_eta);

  return label;
}

#ifdef __VOLUME__
ccl_device_forceinline int integrate_surface_volume_only_bounce(IntegratorState state,
                                                                ccl_private ShaderData *sd)
{
  if (!path_state_volume_next(state)) {
    return LABEL_NONE;
  }

  /* Only modify start distance. */
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);

  return LABEL_TRANSMIT | LABEL_TRANSPARENT;
}
#endif

ccl_device_forceinline bool integrate_surface_terminate(IntegratorState state,
                                                        const uint32_t path_flag)
{
  const float continuation_probability = (path_flag & PATH_RAY_TERMINATE_ON_NEXT_SURFACE) ?
                                             0.0f :
                                             float(INTEGRATOR_STATE(
                                                 state, path, continuation_probability));
  if (continuation_probability == 0.0f) {
    return true;
  }
  if (continuation_probability != 1.0f) {
    INTEGRATOR_STATE_WRITE(state, path, throughput) /= continuation_probability;
  }

  return false;
}

#if defined(__AO__)
ccl_device_forceinline void integrate_surface_ao(KernelGlobals kg,
                                                 IntegratorState state,
                                                 const ccl_private ShaderData *ccl_restrict sd,
                                                 const ccl_private RNGState *ccl_restrict
                                                     rng_state)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  if (!(kernel_data.kernel_features & KERNEL_FEATURE_AO_ADDITIVE) &&
      !(path_visibility & PATH_RAY_VISIBILITY_CAMERA))
  {
    return;
  }

  /* Skip AO for paths that were split off for shadow catchers to avoid double-counting. */
  if (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) {
    return;
  }

  const float2 rand_bsdf = path_state_rng_2D(kg, rng_state, PRNG_SURFACE_BSDF);

  float3 ao_N;
  const Spectrum ao_weight = surface_shader_ao(
      sd, kernel_data.integrator.ao_additive_factor, &ao_N);

  float3 ao_D;
  float ao_pdf;
  sample_cos_hemisphere(ao_N, rand_bsdf, &ao_D, &ao_pdf);

  bool skip_self = true;

  Ray ray ccl_optional_struct_init;
  ray.P = shadow_ray_offset(kg, sd, ao_D, &skip_self);
  ray.D = ao_D;
  if (skip_self) {
    ray.P = integrate_surface_ray_offset(kg, sd, ray.P, ray.D);
  }
  ray.tmin = 0.0f;
  ray.tmax = kernel_data.integrator.ao_bounces_distance;
  ray.time = sd->time;
  ray.self.object = (skip_self) ? sd->object : OBJECT_NONE;
  ray.self.prim = (skip_self) ? sd->prim : PRIM_NONE;
  ray.self.light_object = OBJECT_NONE;
  ray.self.light_prim = PRIM_NONE;
  ray.dP = differential_zero_compact();
  ray.dD = differential_zero_compact();

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state = integrator_shadow_path_init(
      kg, state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, true);

#  ifdef __VOLUME__
  /* Copy volume stack and enter/exit volume. */
  integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
#  endif

  /* Write shadow ray and associated state to global memory. */
  integrator_state_write_shadow_ray(shadow_state, &ray);
  integrator_state_write_shadow_ray_self(shadow_state, &ray);

  /* Copy state from main path to shadow path. */
  const uint16_t bounce = INTEGRATOR_STATE(state, path, bounce);
  const uint16_t transparent_bounce = INTEGRATOR_STATE(state, path, transparent_bounce);
  const uint32_t shadow_flag = INTEGRATOR_STATE(state, path, flag) | PATH_RAY_SHADOW_FOR_AO;
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput) * surface_shader_alpha(sd);

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_pixel) = INTEGRATOR_STATE(
      state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, sample) = INTEGRATOR_STATE(
      state, path, sample);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, visibility) = INTEGRATOR_STATE(
      state, path, visibility);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, flag) = shadow_flag;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bounce) = bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transparent_bounce) = transparent_bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = throughput;

  if (kernel_data.kernel_features & KERNEL_FEATURE_AO_ADDITIVE) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, unshadowed_throughput) = ao_weight;
  }
}
#endif /* defined(__AO__) */

/* Split auxiliary path(s) at the primary transparent/refractive surface for 1-time refraction
 * passes. */
ccl_device_inline void integrator_split_refraction_pass(KernelGlobals kg,
                                                        IntegratorState state,
                                                        const ccl_private ShaderData *sd)
{
  const int R = kernel_data.integrator.refraction_samples;
  const int S = kernel_data.integrator.aa_samples;
  const int sample = INTEGRATOR_STATE(state, path, sample);
  if (sample >= R) {
    return;
  }

  const int shader_id = sd->shader & SHADER_MASK;
  const int shader_flags = kernel_data_fetch(shaders, shader_id).flags;
  const DeviceKernel next_kernel = (shader_flags & SD_HAS_RAYTRACE) ?
                                       DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE :
                                       DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE;
  const float initial_depth = camera_distance(kg, sd->P);
  const uint32_t split_flag =
      (INTEGRATOR_STATE(state, path, flag) | PATH_RAY_REFRACTION_PASS |
       PATH_RAY_REFRACTION_SPLIT_DONE) &
      ~(PATH_RAY_TERMINATE | PATH_RAY_DENOISING_FEATURES | PATH_RAY_VOLUME_PRIMARY_TRANSMIT |
        PATH_RAY_SHADOW_CATCHER_BACKGROUND | PATH_RAY_SUBSURFACE | PATH_RAY_SPECTRAL);

#if defined(__KERNEL_GPU__)
  const int r_step = (S > 0 && S < R) ? S : R;
  for (int r = sample; r < R; r += r_step) {
    IntegratorState to_state = integrator_state_refraction_split(kg, state);
    INTEGRATOR_STATE_WRITE(to_state, path, sample) = r;
    INTEGRATOR_STATE_WRITE(to_state, path, bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, glossy_bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, transmission_bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, transparent_bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, refraction_depth) = initial_depth;
    INTEGRATOR_STATE_WRITE(to_state, path, aux_fork_flags) = aux_path_pack_flags(1, 0, false);
    INTEGRATOR_STATE_WRITE(to_state, path, aux_radiance_weight) = 1.0f;
    INTEGRATOR_STATE_WRITE(to_state, path, flag) = split_flag;
#  ifdef __PATH_GUIDING__
    INTEGRATOR_STATE_WRITE(to_state, guiding, path_segment) = nullptr;
#  endif
#  ifdef __MNEE__
    INTEGRATOR_STATE_WRITE(to_state, path, mnee) = 0;
#  endif
    integrator_path_init_sorted(kg, to_state, next_kernel, shader_id);
  }
#else
  (void)S;
  IntegratorState to_state = integrator_state_refraction_split(kg, state);
  INTEGRATOR_STATE_WRITE(to_state, path, bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, glossy_bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, transmission_bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, transparent_bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, refraction_depth) = initial_depth;
  INTEGRATOR_STATE_WRITE(to_state, path, aux_fork_flags) = aux_path_pack_flags(1, 0, false);
  INTEGRATOR_STATE_WRITE(to_state, path, aux_radiance_weight) = 1.0f;
  INTEGRATOR_STATE_WRITE(to_state, path, flag) = split_flag;
#  ifdef __PATH_GUIDING__
  INTEGRATOR_STATE_WRITE(to_state, guiding, path_segment) = nullptr;
#  endif
#  ifdef __MNEE__
  INTEGRATOR_STATE_WRITE(to_state, path, mnee) = 0;
#  endif
  integrator_path_init_sorted(kg, to_state, next_kernel, shader_id);
#endif
}

ccl_device_inline int integrate_refraction_surface_bounce(KernelGlobals kg,
                                                          IntegratorState state,
                                                          ccl_private ShaderData *sd)
{
  RNGState rng_state;
  path_state_rng_load(state, &rng_state);
  const float3 rand_bsdf = path_state_rng_3D(kg, &rng_state, PRNG_SURFACE_BSDF);

  const uint16_t transmission_bounce = INTEGRATOR_STATE(state, path, transmission_bounce);
  const uint16_t transparent_bounce = INTEGRATOR_STATE(state, path, transparent_bounce);
  const bool allow_tir = (transmission_bounce > 0) || ((sd->runtime_flag & SR_BACKFACING) != 0);

  float sum_pick_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    sum_pick_weight += refraction_closure_pick_weight(kg, sd, &sd->closure[i], allow_tir);
  }
  if (sum_pick_weight <= 0.0f) {
    return LABEL_NONE;
  }

  float r_pick = rand_bsdf.z * sum_pick_weight;
  const ccl_private ShaderClosure *picked_sc = nullptr;
  float picked_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    const float w = refraction_closure_pick_weight(kg, sd, sc, allow_tir);
    if (w <= 0.0f) {
      continue;
    }
    picked_sc = sc;
    picked_weight = w;
    if (r_pick <= w) {
      break;
    }
    r_pick -= w;
  }
  if (picked_sc == nullptr || picked_weight <= 0.0f) {
    return LABEL_NONE;
  }

  const float pick_pdf = picked_weight / sum_pick_weight;
  const int max_trans_bounces = max(
      min(kernel_data.integrator.max_bounce, kernel_data.integrator.max_transmission_bounce), 12);
  const int max_transparent_bounces = kernel_data.integrator.transparent_max_bounce;

  if (CLOSURE_IS_BSDF_TRANSPARENT(picked_sc->type)) {
    if (transparent_bounce >= max_transparent_bounces) {
      return LABEL_NONE;
    }
    const Spectrum weight = picked_sc->weight / pick_pdf;
    if (is_zero(weight)) {
      return LABEL_NONE;
    }
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);
    INTEGRATOR_STATE_WRITE(state, path, throughput) *= weight;
    INTEGRATOR_STATE_WRITE(state, path, transparent_bounce) = transparent_bounce + 1;
    INTEGRATOR_STATE_WRITE(state, path, bounce) = INTEGRATOR_STATE(state, path, bounce) + 1;
    INTEGRATOR_STATE_WRITE(state, path, rng_offset) += PRNG_BOUNCE_NUM;
    return LABEL_TRANSMIT | LABEL_TRANSPARENT;
  }

  if (transmission_bounce >= max_trans_bounces) {
    return LABEL_NONE;
  }

  if (CLOSURE_IS_RAY_PORTAL(picked_sc->type)) {
    const ccl_private RayPortalClosure *pc = (const ccl_private RayPortalClosure *)picked_sc;
    const Spectrum weight = pc->weight / pick_pdf;
    if (is_zero(weight)) {
      return LABEL_NONE;
    }
    if (len_squared(sd->P - pc->P) > 1e-9f) {
      INTEGRATOR_STATE_WRITE(state, isect, object) = OBJECT_NONE;
      INTEGRATOR_STATE_WRITE(state, ray, P) = pc->P;
    }
    else {
      INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, pc->P, pc->D);
    }
    INTEGRATOR_STATE_WRITE(state, ray, D) = normalize(pc->D);
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
    INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
#endif
    INTEGRATOR_STATE_WRITE(state, path, throughput) *= weight;
    INTEGRATOR_STATE_WRITE(state, path, transmission_bounce) = transmission_bounce + 1;
    INTEGRATOR_STATE_WRITE(state, path, bounce) = INTEGRATOR_STATE(state, path, bounce) + 1;
    if (kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL) {
      INTEGRATOR_STATE_WRITE(state, path, portal_bounce) =
          INTEGRATOR_STATE(state, path, portal_bounce) + 1;
    }
    INTEGRATOR_STATE_WRITE(state, path, visibility) = PATH_RAY_VISIBILITY_TRANSMIT;
    INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_TRANSPARENT_BACKGROUND;
    INTEGRATOR_STATE_WRITE(state, path, rng_offset) += PRNG_BOUNCE_NUM;
    return LABEL_TRANSMIT | LABEL_RAY_PORTAL;
  }

  Spectrum closure_throughput = zero_spectrum();
  float3 wo = zero_float3();
  float avg_roughness_sq = 0.0f;
  int label = LABEL_NONE;

  if (picked_sc->type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID ||
      picked_sc->type == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID)
  {
    label = refraction_microfacet_sample<MicrofacetType::GGX>(
        kg,
        sd,
        (const ccl_private MicrofacetBsdf *)picked_sc,
        make_float2(rand_bsdf.x, rand_bsdf.y),
        allow_tir,
        &closure_throughput,
        &wo,
        &avg_roughness_sq);
  }
  else if (picked_sc->type == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID ||
           picked_sc->type == CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID)
  {
    label = refraction_microfacet_sample<MicrofacetType::BECKMANN>(
        kg,
        sd,
        (const ccl_private MicrofacetBsdf *)picked_sc,
        make_float2(rand_bsdf.x, rand_bsdf.y),
        allow_tir,
        &closure_throughput,
        &wo,
        &avg_roughness_sq);
  }
  else {
    Spectrum eval = zero_spectrum();
    float pdf = 0.0f;
    float2 sampled_roughness = zero_float2();
    float eta = 1.0f;
    label = bsdf_sample(
        kg, sd, picked_sc, rand_bsdf, &eval, &wo, &pdf, &sampled_roughness, &eta);
    if (pdf <= 0.0f || !(label & LABEL_TRANSMIT)) {
      return LABEL_NONE;
    }
    closure_throughput = picked_sc->weight * (eval / pdf);
    avg_roughness_sq = sampled_roughness.x * sampled_roughness.y;
  }

  if (label == LABEL_NONE || is_zero(closure_throughput)) {
    return LABEL_NONE;
  }

  const float3 D = normalize(wo);
  INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, sd->P, D);
  INTEGRATOR_STATE_WRITE(state, ray, D) = D;
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
  INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
  INTEGRATOR_STATE_WRITE(state, ray, dD) = bsdf_widen_dD(
      kg, INTEGRATOR_STATE(state, ray, dD), avg_roughness_sq);
#endif

  INTEGRATOR_STATE_WRITE(state, path, throughput) *= (closure_throughput / pick_pdf);
  INTEGRATOR_STATE_WRITE(state, path, transmission_bounce) = transmission_bounce + 1;
  INTEGRATOR_STATE_WRITE(state, path, bounce) = INTEGRATOR_STATE(state, path, bounce) + 1;
  INTEGRATOR_STATE_WRITE(state, path, visibility) = PATH_RAY_VISIBILITY_TRANSMIT;
  INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_TRANSPARENT_BACKGROUND;
  INTEGRATOR_STATE_WRITE(state, path, rng_offset) += PRNG_BOUNCE_NUM;

  return label;
}

template<uint64_t node_feature_mask>
#if defined(__KERNEL_OPTIX__)
ccl_device_noinline
#else
ccl_device
#endif
    int integrate_aux_unified_continuation(KernelGlobals kg,
                                           IntegratorState state,
                                           ccl_private ShaderData *sd,
                                           ccl_global float *ccl_restrict render_buffer,
                                           const bool is_reflection_pass);

template<uint64_t node_feature_mask>
#if defined(__KERNEL_OPTIX__)
ccl_device_noinline
#else
ccl_device
#endif
    int integrate_refraction_surface(KernelGlobals kg,
                                     IntegratorState state,
                                     ccl_private ShaderData *sd,
                                     ccl_global float *ccl_restrict render_buffer)
{
  const int bounce = INTEGRATOR_STATE(state, path, bounce);
  const float prev_ray_tmin = INTEGRATOR_STATE(state, ray, tmin);
  if (bounce > 0) {
    const float segment_len = fmaxf(sd->ray_length - prev_ray_tmin, 0.0f);
    INTEGRATOR_STATE_WRITE(state, path, refraction_depth) += segment_len;
  }

#ifdef __VOLUME__
  if (sd->shader_flag & SD_HAS_ONLY_VOLUME) {
    const int max_vol_bounds = kernel_data.integrator.transparent_max_bounce +
                               VOLUME_BOUNDS_MAX + 8;
    const uint16_t vol_bounce = INTEGRATOR_STATE(state, path, volume_bounds_bounce);
    if (vol_bounce >= max_vol_bounds) {
      return LABEL_NONE;
    }
    INTEGRATOR_STATE_WRITE(state, path, volume_bounds_bounce) = vol_bounce + 1;
    INTEGRATOR_STATE_WRITE(state, path, bounce) = bounce + 1;
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);
    volume_stack_enter_exit<false>(kg, state, sd);
    return LABEL_TRANSMIT | LABEL_TRANSPARENT;
  }
#endif

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  /* Trace auxiliary passes cleanly at center Fraunhofer d-line (nominal IOR). */
  sd->shader_flag &= ~SD_REQUIRES_WAVELENGTH;

  surface_shader_eval<node_feature_mask>(
      kg, state, sd, render_buffer, path_visibility, path_flag);

  if (sd->runtime_flag & SR_CACHE_MISS) {
    /* Undo segment_len addition so re-execution after cache miss does not double-count depth. */
    if (bounce > 0) {
      const float segment_len = fmaxf(sd->ray_length - prev_ray_tmin, 0.0f);
      INTEGRATOR_STATE_WRITE(state, path, refraction_depth) -= segment_len;
    }
    return LABEL_CACHE_MISS;
  }

  if ((sd->runtime_flag & SR_HOLDOUT) || (sd->object_flag & SD_OBJECT_HOLDOUT_MASK)) {
    const Spectrum holdout_weight = surface_shader_apply_holdout(sd);
    if (isequal(holdout_weight, one_spectrum())) {
      return LABEL_NONE;
    }
  }

  if (bounce == 0) {
    if (!surface_shader_has_refraction_or_transparency(sd)) {
      return LABEL_NONE;
    }
    const int continue_label = integrate_refraction_surface_bounce(kg, state, sd);
#ifdef __VOLUME__
    if (continue_label & LABEL_TRANSMIT) {
      volume_stack_enter_exit<false>(kg, state, sd);
    }
#endif
    return continue_label;
  }

  return integrate_aux_unified_continuation<node_feature_mask>(
      kg, state, sd, render_buffer, false);
}

/* Split auxiliary path(s) at primary reflective/metallic/glass surface for 1-bounce reflection passes. */
ccl_device_inline void integrator_split_reflection_pass(KernelGlobals kg,
                                                        IntegratorState state,
                                                        const ccl_private ShaderData *sd)
{
  const int R = kernel_data.integrator.refraction_samples;
  const int S = kernel_data.integrator.aa_samples;
  const int sample = INTEGRATOR_STATE(state, path, sample);
  if (sample >= R) {
    return;
  }

  const int shader_id = sd->shader & SHADER_MASK;
  const int shader_flags = kernel_data_fetch(shaders, shader_id).flags;
  const DeviceKernel next_kernel = (shader_flags & SD_HAS_RAYTRACE) ?
                                       DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE :
                                       DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE;
  const float initial_depth = camera_distance(kg, sd->P);
  const uint32_t split_flag =
      (INTEGRATOR_STATE(state, path, flag) | PATH_RAY_REFLECTION_PASS |
       PATH_RAY_REFLECTION_SPLIT_DONE) &
      ~(PATH_RAY_TERMINATE | PATH_RAY_DENOISING_FEATURES | PATH_RAY_VOLUME_PRIMARY_TRANSMIT |
        PATH_RAY_SHADOW_CATCHER_BACKGROUND | PATH_RAY_SUBSURFACE | PATH_RAY_SPECTRAL);

#if defined(__KERNEL_GPU__)
  const int r_step = (S > 0 && S < R) ? S : R;
  for (int r = sample; r < R; r += r_step) {
    IntegratorState to_state = integrator_state_reflection_split(kg, state);
    INTEGRATOR_STATE_WRITE(to_state, path, sample) = r;
    INTEGRATOR_STATE_WRITE(to_state, path, bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, glossy_bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, transmission_bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, transparent_bounce) = 0;
    INTEGRATOR_STATE_WRITE(to_state, path, refraction_depth) = initial_depth;
    INTEGRATOR_STATE_WRITE(to_state, path, aux_fork_flags) = aux_path_pack_flags(1, 0, false);
    INTEGRATOR_STATE_WRITE(to_state, path, aux_radiance_weight) = 1.0f;
    INTEGRATOR_STATE_WRITE(to_state, path, flag) = split_flag;
#  ifdef __PATH_GUIDING__
    INTEGRATOR_STATE_WRITE(to_state, guiding, path_segment) = nullptr;
#  endif
#  ifdef __MNEE__
    INTEGRATOR_STATE_WRITE(to_state, path, mnee) = 0;
#  endif
    integrator_path_init_sorted(kg, to_state, next_kernel, shader_id);
  }
#else
  (void)S;
  IntegratorState to_state = integrator_state_reflection_split(kg, state);
  INTEGRATOR_STATE_WRITE(to_state, path, bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, glossy_bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, transmission_bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, transparent_bounce) = 0;
  INTEGRATOR_STATE_WRITE(to_state, path, refraction_depth) = initial_depth;
  INTEGRATOR_STATE_WRITE(to_state, path, aux_fork_flags) = aux_path_pack_flags(1, 0, false);
  INTEGRATOR_STATE_WRITE(to_state, path, aux_radiance_weight) = 1.0f;
  INTEGRATOR_STATE_WRITE(to_state, path, flag) = split_flag;
#  ifdef __PATH_GUIDING__
  INTEGRATOR_STATE_WRITE(to_state, guiding, path_segment) = nullptr;
#  endif
#  ifdef __MNEE__
  INTEGRATOR_STATE_WRITE(to_state, path, mnee) = 0;
#  endif
  integrator_path_init_sorted(kg, to_state, next_kernel, shader_id);
#endif
}

ccl_device_inline int integrate_reflection_surface_bounce(KernelGlobals kg,
                                                          IntegratorState state,
                                                          ccl_private ShaderData *sd)
{
  RNGState rng_state;
  path_state_rng_load(state, &rng_state);
  const float3 rand_bsdf = path_state_rng_3D(kg, &rng_state, PRNG_SURFACE_BSDF);

  float sum_pick_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    sum_pick_weight += reflection_closure_pick_weight(kg, sd, &sd->closure[i]);
  }
  if (sum_pick_weight <= 0.0f) {
    return LABEL_NONE;
  }

  float r_pick = rand_bsdf.z * sum_pick_weight;
  const ccl_private ShaderClosure *picked_sc = nullptr;
  float picked_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    const float w = reflection_closure_pick_weight(kg, sd, sc);
    if (w <= 0.0f) {
      continue;
    }
    picked_sc = sc;
    picked_weight = w;
    if (r_pick <= w) {
      break;
    }
    r_pick -= w;
  }
  if (picked_sc == nullptr || picked_weight <= 0.0f) {
    return LABEL_NONE;
  }

  const float pick_pdf = picked_weight / sum_pick_weight;
  Spectrum closure_throughput = zero_spectrum();
  float3 wo = zero_float3();
  float avg_roughness_sq = 0.0f;
  int label = LABEL_NONE;

  if (picked_sc->type == CLOSURE_BSDF_MICROFACET_GGX_ID ||
      picked_sc->type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID)
  {
    label = reflection_microfacet_sample<MicrofacetType::GGX>(
        kg,
        sd,
        (const ccl_private MicrofacetBsdf *)picked_sc,
        make_float2(rand_bsdf.x, rand_bsdf.y),
        &closure_throughput,
        &wo,
        &avg_roughness_sq);
  }
  else if (picked_sc->type == CLOSURE_BSDF_MICROFACET_BECKMANN_ID ||
           picked_sc->type == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID)
  {
    label = reflection_microfacet_sample<MicrofacetType::BECKMANN>(
        kg,
        sd,
        (const ccl_private MicrofacetBsdf *)picked_sc,
        make_float2(rand_bsdf.x, rand_bsdf.y),
        &closure_throughput,
        &wo,
        &avg_roughness_sq);
  }
  else {
    Spectrum eval = zero_spectrum();
    float pdf = 0.0f;
    float2 sampled_roughness = zero_float2();
    float eta = 1.0f;
    label = bsdf_sample(
        kg, sd, picked_sc, rand_bsdf, &eval, &wo, &pdf, &sampled_roughness, &eta);
    if (pdf <= 0.0f || !(label & LABEL_REFLECT)) {
      return LABEL_NONE;
    }
    closure_throughput = picked_sc->weight * (eval / pdf);
    avg_roughness_sq = sampled_roughness.x * sampled_roughness.y;
  }

  if (label == LABEL_NONE || is_zero(closure_throughput)) {
    return LABEL_NONE;
  }

  const float3 D = normalize(wo);
  INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, sd->P, D);
  INTEGRATOR_STATE_WRITE(state, ray, D) = D;
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
  INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
  INTEGRATOR_STATE_WRITE(state, ray, dD) = bsdf_widen_dD(
      kg, INTEGRATOR_STATE(state, ray, dD), avg_roughness_sq);
#endif

  const Spectrum step_weight = closure_throughput / pick_pdf;
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= step_weight;
  if (aux_path_is_secondary(state)) {
    const float atten = clamp(fabsf(average(step_weight)), 0.0f, 1.0f);
    INTEGRATOR_STATE_WRITE(state, path, aux_radiance_weight) =
        INTEGRATOR_STATE(state, path, aux_radiance_weight) * atten;
  }
  INTEGRATOR_STATE_WRITE(state, path, glossy_bounce) =
      INTEGRATOR_STATE(state, path, glossy_bounce) + 1;
  INTEGRATOR_STATE_WRITE(state, path, bounce) = INTEGRATOR_STATE(state, path, bounce) + 1;
  INTEGRATOR_STATE_WRITE(state, path, visibility) = PATH_RAY_VISIBILITY_GLOSSY;
  INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_TRANSPARENT_BACKGROUND;
  INTEGRATOR_STATE_WRITE(state, path, rng_offset) += PRNG_BOUNCE_NUM;

  return label;
}

/* Unified bounce >= 1 auxiliary path continuation shared by BOTH Reflection and Refraction passes. */
template<uint64_t node_feature_mask>
#if defined(__KERNEL_OPTIX__)
ccl_device_noinline
#else
ccl_device
#endif
    int integrate_aux_unified_continuation(KernelGlobals kg,
                                           IntegratorState state,
                                           ccl_private ShaderData *sd,
                                           ccl_global float *ccl_restrict render_buffer,
                                           const bool is_reflection_pass)
{
  const int bounce = INTEGRATOR_STATE(state, path, bounce);
  const uint16_t transparent_bounce = INTEGRATOR_STATE(state, path, transparent_bounce);
  const uint16_t transmission_bounce = INTEGRATOR_STATE(state, path, transmission_bounce);
  const uint16_t glossy_bounce = INTEGRATOR_STATE(state, path, glossy_bounce);

  /* 1. Pure transparent alpha cutout pass-through. */
  if (pass2path_is_cutout(sd)) {
    if (transparent_bounce >= kernel_data.integrator.transparent_max_bounce) {
      return LABEL_NONE;
    }
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);
    INTEGRATOR_STATE_WRITE(state, path, transparent_bounce) = transparent_bounce + 1;
#ifdef __VOLUME__
    volume_stack_enter_exit<false>(kg, state, sd);
#endif
    return LABEL_TRANSMIT | LABEL_TRANSPARENT;
  }

  const int max_total_bounces = 16;
  const int max_trans_bounces = max(12, kernel_data.integrator.max_transmission_bounce);
  const int max_mirror_bounces = 8;

  /* 2. Refractive / glass / transmissive surface (enables Reflect->Refract and Refract->Refract). */
  if (bounce < max_total_bounces && transmission_bounce < max_trans_bounces &&
      surface_shader_has_refraction_or_transparency(sd))
  {
    RNGState rng_state;
    path_state_rng_load(state, &rng_state);
    const float3 rand_bsdf = path_state_rng_3D(kg, &rng_state, PRNG_SURFACE_BSDF);

    const bool is_backfacing = ((sd->runtime_flag & SR_BACKFACING) != 0);
    const bool allow_tir = (transmission_bounce > 0) || is_backfacing;

    float sum_pick_weight = 0.0f;
    for (int i = 0; i < sd->num_closure; i++) {
      sum_pick_weight += refraction_closure_pick_weight(kg, sd, &sd->closure[i], allow_tir);
    }

    const ccl_private ShaderClosure *picked_sc = nullptr;
    float picked_weight = 0.0f;
    if (sum_pick_weight > 0.0f) {
      float r_pick = rand_bsdf.z * sum_pick_weight;
      for (int i = 0; i < sd->num_closure; i++) {
        const ccl_private ShaderClosure *sc = &sd->closure[i];
        const float w = refraction_closure_pick_weight(kg, sd, sc, allow_tir);
        if (w <= 0.0f) {
          continue;
        }
        picked_sc = sc;
        picked_weight = w;
        if (r_pick <= w) {
          break;
        }
        r_pick -= w;
      }
    }

    if (picked_sc != nullptr && picked_weight > 0.0f &&
        (picked_sc->type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID ||
         picked_sc->type == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID))
    {
      const float pick_pdf = picked_weight / sum_pick_weight;
      bool refl_valid = false;
      bool refr_valid = false;
      float3 refl_wo = zero_float3();
      float3 refr_wo = zero_float3();
      Spectrum refl_w = zero_spectrum();
      Spectrum refr_w = zero_spectrum();
      float avg_roughness_sq = 0.0f;
      bool is_singular = true;

      if (picked_sc->type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID) {
        aux_glass_microfacet_sample_dual<MicrofacetType::GGX>(
            kg,
            sd,
            (const ccl_private MicrofacetBsdf *)picked_sc,
            make_float2(rand_bsdf.x, rand_bsdf.y),
            &refl_valid,
            &refl_wo,
            &refl_w,
            &refr_valid,
            &refr_wo,
            &refr_w,
            &avg_roughness_sq,
            &is_singular);
      }
      else {
        aux_glass_microfacet_sample_dual<MicrofacetType::BECKMANN>(
            kg,
            sd,
            (const ccl_private MicrofacetBsdf *)picked_sc,
            make_float2(rand_bsdf.x, rand_bsdf.y),
            &refl_valid,
            &refl_wo,
            &refl_w,
            &refr_valid,
            &refr_wo,
            &refr_w,
            &avg_roughness_sq,
            &is_singular);
      }

      const float refl_s = refl_valid ? fabsf(average(refl_w)) : 0.0f;
      const float refr_s = refr_valid ? fabsf(average(refr_w)) : 0.0f;

      bool dom_valid = false;
      bool dom_is_transmit = false;
      float3 dom_wo = zero_float3();
      Spectrum dom_w = zero_spectrum();
      float dom_s = 0.0f;

      bool sec_valid = false;
      bool sec_is_transmit = false;
      float3 sec_wo = zero_float3();
      Spectrum sec_w = zero_spectrum();
      float sec_s = 0.0f;

      if (is_backfacing) {
        if (refr_valid && refr_s > 0.0f) {
          dom_valid = true;
          dom_is_transmit = true;
          dom_wo = refr_wo;
          dom_w = refr_w;
          dom_s = refr_s;
          if (refl_valid && refl_s > 0.0f) {
            sec_valid = true;
            sec_is_transmit = false;
            sec_wo = refl_wo;
            sec_w = refl_w;
            sec_s = refl_s;
          }
        }
        else if (refl_valid && refl_s > 0.0f) {
          dom_valid = true;
          dom_is_transmit = false;
          dom_wo = refl_wo;
          dom_w = refl_w;
          dom_s = refl_s;
        }
      }
      else {
        if (refr_valid && (!refl_valid || refr_s >= refl_s)) {
          dom_valid = true;
          dom_is_transmit = true;
          dom_wo = refr_wo;
          dom_w = refr_w;
          dom_s = refr_s;
          if (refl_valid && refl_s > 0.0f) {
            sec_valid = true;
            sec_is_transmit = false;
            sec_wo = refl_wo;
            sec_w = refl_w;
            sec_s = refl_s;
          }
        }
        else if (refl_valid && refl_s > 0.0f) {
          dom_valid = true;
          dom_is_transmit = false;
          dom_wo = refl_wo;
          dom_w = refl_w;
          dom_s = refl_s;
          if (refr_valid && refr_s > 0.0f) {
            sec_valid = true;
            sec_is_transmit = true;
            sec_wo = refr_wo;
            sec_w = refr_w;
            sec_s = refr_s;
          }
        }
      }

      if (dom_valid) {
        const uint8_t cur_flags = INTEGRATOR_STATE(state, path, aux_fork_flags);
        const int used_forks = int(cur_flags & 0x07u);
        const int cur_slot = int((cur_flags >> 3u) & 0x07u);
        const bool parent_is_secondary = (cur_flags & AUX_PATH_SECONDARY_BIT) != 0u;
        const float parent_rad_weight = INTEGRATOR_STATE(state, path, aux_radiance_weight);

        const bool can_fork = (kernel_data.integrator.aux_radiance_merge != 0) &&
                              (used_forks < kernel_data.integrator.aux_fork_depth) &&
                              sec_valid && (sec_s > 1e-4f) && (dom_s > 1e-6f);
        if (can_fork) {
          const int next_forks = used_forks + 1;
          const int sec_slot = cur_slot + (1 << (used_forks - 1));
          const float sec_ratio = clamp(sec_s / dom_s, 0.0f, 1.0f);
          const float child_rad_weight = parent_rad_weight * sec_ratio;
          if (child_rad_weight > 1e-5f) {
            IntegratorState to_state = integrator_state_aux_fork_split(kg, state, sec_slot);
            const float3 D_sec = normalize(sec_wo);
            INTEGRATOR_STATE_WRITE(to_state, ray, P) = integrate_surface_ray_offset(
                kg, sd, sd->P, D_sec);
            INTEGRATOR_STATE_WRITE(to_state, ray, D) = D_sec;
            INTEGRATOR_STATE_WRITE(to_state, ray, tmin) = 0.0f;
            INTEGRATOR_STATE_WRITE(to_state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
            INTEGRATOR_STATE_WRITE(to_state, ray, dP) = differential_make_compact(sd->dP);
            INTEGRATOR_STATE_WRITE(to_state, ray, dD) = bsdf_widen_dD(
                kg, INTEGRATOR_STATE(state, ray, dD), avg_roughness_sq);
#endif
            INTEGRATOR_STATE_WRITE(to_state, path, throughput) =
                INTEGRATOR_STATE(state, path, throughput) * (sec_w / pick_pdf);
            INTEGRATOR_STATE_WRITE(to_state, path, bounce) = bounce + 1;
            if (sec_is_transmit) {
              INTEGRATOR_STATE_WRITE(to_state, path, transmission_bounce) =
                  transmission_bounce + 1;
              INTEGRATOR_STATE_WRITE(to_state, path, visibility) = PATH_RAY_VISIBILITY_TRANSMIT;
            }
            else {
              INTEGRATOR_STATE_WRITE(to_state, path, glossy_bounce) = glossy_bounce + 1;
              INTEGRATOR_STATE_WRITE(to_state, path, visibility) = PATH_RAY_VISIBILITY_GLOSSY;
            }
            INTEGRATOR_STATE_WRITE(to_state, path, flag) =
                INTEGRATOR_STATE(state, path, flag) & ~PATH_RAY_TRANSPARENT_BACKGROUND;
            INTEGRATOR_STATE_WRITE(to_state, path, rng_offset) =
                INTEGRATOR_STATE(state, path, rng_offset) + PRNG_BOUNCE_NUM + 17;
            INTEGRATOR_STATE_WRITE(to_state, path, aux_fork_flags) = aux_path_pack_flags(
                next_forks, sec_slot, true);
            INTEGRATOR_STATE_WRITE(to_state, path, aux_radiance_weight) = child_rad_weight;
#ifdef __PATH_GUIDING__
            INTEGRATOR_STATE_WRITE(to_state, guiding, path_segment) = nullptr;
#endif
#ifdef __MNEE__
            INTEGRATOR_STATE_WRITE(to_state, path, mnee) = 0;
#endif
#ifdef __VOLUME__
            if (sec_is_transmit) {
              volume_stack_enter_exit<false>(kg, to_state, sd);
            }
#endif
            integrator_path_init(to_state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);

            INTEGRATOR_STATE_WRITE(state, path, aux_fork_flags) = aux_path_pack_flags(
                next_forks, cur_slot, parent_is_secondary);
          }
        }

        const float3 D_dom = normalize(dom_wo);
        INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(
            kg, sd, sd->P, D_dom);
        INTEGRATOR_STATE_WRITE(state, ray, D) = D_dom;
        INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
        INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
        INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
        INTEGRATOR_STATE_WRITE(state, ray, dD) = bsdf_widen_dD(
            kg, INTEGRATOR_STATE(state, ray, dD), avg_roughness_sq);
#endif
        const Spectrum step_w = dom_w / pick_pdf;
        INTEGRATOR_STATE_WRITE(state, path, throughput) *= step_w;
        if (parent_is_secondary) {
          INTEGRATOR_STATE_WRITE(state, path, aux_radiance_weight) =
              parent_rad_weight * clamp(fabsf(average(step_w)), 0.0f, 1.0f);
        }
        INTEGRATOR_STATE_WRITE(state, path, bounce) = bounce + 1;
        if (dom_is_transmit) {
          INTEGRATOR_STATE_WRITE(state, path, transmission_bounce) = transmission_bounce + 1;
          INTEGRATOR_STATE_WRITE(state, path, visibility) = PATH_RAY_VISIBILITY_TRANSMIT;
        }
        else {
          INTEGRATOR_STATE_WRITE(state, path, glossy_bounce) = glossy_bounce + 1;
          INTEGRATOR_STATE_WRITE(state, path, visibility) = PATH_RAY_VISIBILITY_GLOSSY;
        }
        INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_TRANSPARENT_BACKGROUND;
        INTEGRATOR_STATE_WRITE(state, path, rng_offset) += PRNG_BOUNCE_NUM;
#ifdef __VOLUME__
        if (dom_is_transmit) {
          volume_stack_enter_exit<false>(kg, state, sd);
        }
#endif
        return (dom_is_transmit ? LABEL_TRANSMIT : LABEL_REFLECT) |
               (is_singular ? LABEL_SINGULAR : LABEL_GLOSSY);
      }
    }
    else {
      const int continue_label = integrate_refraction_surface_bounce(kg, state, sd);
      if (continue_label != LABEL_NONE) {
#ifdef __VOLUME__
        if (continue_label & LABEL_TRANSMIT) {
          volume_stack_enter_exit<false>(kg, state, sd);
        }
#endif
        return continue_label;
      }
    }
  }

  /* 3. Smooth specular mirror chain (roughness <= 0.25 cutoff; enables Refract->Reflect too). */
  if (bounce < max_total_bounces && glossy_bounce < max_mirror_bounces &&
      surface_shader_is_specular_mirror(sd))
  {
    const int chain_label = integrate_reflection_surface_bounce(kg, state, sd);
    if (chain_label != LABEL_NONE) {
      return chain_label;
    }
  }

  /* 4. Terminate on diffuse / rough metal (>0.25) / opaque dielectric / bounce cap. */
  if (!aux_path_is_secondary(state)) {
    if (is_reflection_pass) {
      film_write_auxiliary_surface<true>(kg, state, sd, render_buffer);
#ifdef __PASSES__
      if (kernel_data.film.pass_reflection_direct != PASS_UNUSED ||
          kernel_data.film.pass_reflection_diffuse_direct != PASS_UNUSED ||
          kernel_data.film.pass_reflection_glossy_direct != PASS_UNUSED ||
          kernel_data.film.pass_reflection_transport != PASS_UNUSED)
      {
        RNGState rng_state;
        path_state_rng_load(state, &rng_state);
        INTEGRATOR_STATE_WRITE(state, path, bounce) = 0;
        integrate_surface_direct_light<node_feature_mask>(kg, state, sd, &rng_state);
      }
#endif
    }
    else {
      film_write_auxiliary_surface<false>(kg, state, sd, render_buffer);
#ifdef __PASSES__
      if (kernel_data.film.pass_refraction_direct != PASS_UNUSED ||
          kernel_data.film.pass_refraction_diffuse_direct != PASS_UNUSED ||
          kernel_data.film.pass_refraction_glossy_direct != PASS_UNUSED ||
          kernel_data.film.pass_refraction_transport != PASS_UNUSED)
      {
        RNGState rng_state;
        path_state_rng_load(state, &rng_state);
        INTEGRATOR_STATE_WRITE(state, path, bounce) = 0;
        integrate_surface_direct_light<node_feature_mask>(kg, state, sd, &rng_state);
      }
#endif
    }
  }
  else {
    const float rad_w = INTEGRATOR_STATE(state, path, aux_radiance_weight);
    film_write_aux_secondary_emission(
        kg, state, sd, render_buffer, is_reflection_pass, rad_w);
#ifdef __PASSES__
    const int direct_pass = is_reflection_pass ? kernel_data.film.pass_reflection_direct :
                                                 kernel_data.film.pass_refraction_direct;
    const int transport_pass = is_reflection_pass ? kernel_data.film.pass_reflection_transport :
                                                    kernel_data.film.pass_refraction_transport;
    if ((direct_pass != PASS_UNUSED || transport_pass != PASS_UNUSED) && rad_w > 1e-5f) {
      RNGState rng_state;
      path_state_rng_load(state, &rng_state);
      INTEGRATOR_STATE_WRITE(state, path, bounce) = 0;
      integrate_surface_direct_light<node_feature_mask>(kg, state, sd, &rng_state);
    }
#endif
  }

  return LABEL_NONE;
}

template<uint64_t node_feature_mask>
#if defined(__KERNEL_OPTIX__)
ccl_device_noinline
#else
ccl_device
#endif
    int integrate_reflection_surface(KernelGlobals kg,
                                     IntegratorState state,
                                     ccl_private ShaderData *sd,
                                     ccl_global float *ccl_restrict render_buffer)
{
  const int bounce = INTEGRATOR_STATE(state, path, bounce);
  const float prev_ray_tmin = INTEGRATOR_STATE(state, ray, tmin);
  if (bounce > 0) {
    const float segment_len = fmaxf(sd->ray_length - prev_ray_tmin, 0.0f);
    INTEGRATOR_STATE_WRITE(state, path, refraction_depth) += segment_len;
  }

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  /* Trace auxiliary passes cleanly at center Fraunhofer d-line (nominal IOR). */
  sd->shader_flag &= ~SD_REQUIRES_WAVELENGTH;

  surface_shader_eval<node_feature_mask>(
      kg, state, sd, render_buffer, path_visibility, path_flag);

  if (sd->runtime_flag & SR_CACHE_MISS) {
    if (bounce > 0) {
      const float segment_len = fmaxf(sd->ray_length - prev_ray_tmin, 0.0f);
      INTEGRATOR_STATE_WRITE(state, path, refraction_depth) -= segment_len;
    }
    return LABEL_CACHE_MISS;
  }

  if (bounce == 0) {
    return integrate_reflection_surface_bounce(kg, state, sd);
  }

  return integrate_aux_unified_continuation<node_feature_mask>(
      kg, state, sd, render_buffer, true);
}

template<uint64_t node_feature_mask>
ccl_device int integrate_surface(KernelGlobals kg,
                                 IntegratorState state,
                                 ccl_global float *ccl_restrict render_buffer)

{
  PROFILING_INIT_FOR_SHADER(kg, PROFILING_SHADE_SURFACE_SETUP);

  /* Setup shader data. */
  ShaderData sd;
  integrate_surface_shader_setup(kg, state, &sd);
  PROFILING_SHADER(sd.object, sd.shader);

  int continue_path_label = 0;

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  if (path_flag & PATH_RAY_REFRACTION_PASS) {
    return integrate_refraction_surface<node_feature_mask>(kg, state, &sd, render_buffer);
  }
  if (path_flag & PATH_RAY_REFLECTION_PASS) {
    return integrate_reflection_surface<node_feature_mask>(kg, state, &sd, render_buffer);
  }

  /* Skip most work for volume bounding surface. */
#ifdef __VOLUME__
  if (!(sd.shader_flag & SD_HAS_ONLY_VOLUME)) {
#endif
#ifdef __SUBSURFACE__
    /* Can skip shader evaluation for BSSRDF exit point without bump mapping. */
    if (!(path_flag & PATH_RAY_SUBSURFACE) || ((sd.shader_flag & SD_HAS_BSSRDF_BUMP)))
#endif
    {
      /* Evaluate shader. */
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_EVAL);
      surface_shader_eval<node_feature_mask>(
          kg, state, &sd, render_buffer, path_visibility, path_flag);
    }

    if (sd.runtime_flag & SR_CACHE_MISS) {
      return LABEL_CACHE_MISS;
    }

    /* A cutout must not spend either auxiliary split before the visible surface. */
    const bool skip_split = kernel_data.film.use_pass2path_materials && pass2path_is_cutout(&sd);
    if (kernel_data.integrator.has_refraction_passes && !skip_split &&
        (path_flag & PATH_RAY_TRANSPARENT_BACKGROUND) &&
        !(path_flag & (PATH_RAY_SHADOW_CATCHER_PASS | PATH_RAY_REFRACTION_PASS |
                       PATH_RAY_REFRACTION_SPLIT_DONE | PATH_RAY_SUBSURFACE)))
    {
      path_flag |= PATH_RAY_REFRACTION_SPLIT_DONE;
      INTEGRATOR_STATE_WRITE(state, path, flag) = path_flag;
      const bool is_full_holdout = ((sd.runtime_flag & SR_HOLDOUT) ||
                                    (sd.object_flag & SD_OBJECT_HOLDOUT_MASK)) &&
                                   !(sd.runtime_flag & (SR_BSDF | SR_BSSRDF | SR_TRANSPARENT));
      if (!is_full_holdout && surface_shader_has_refraction_or_transparency(&sd)) {
        integrator_split_refraction_pass(kg, state, &sd);
      }
    }

    if (kernel_data.integrator.has_reflection_passes && !skip_split &&
        (path_flag & PATH_RAY_TRANSPARENT_BACKGROUND) &&
        !(path_flag & (PATH_RAY_SHADOW_CATCHER_PASS | PATH_RAY_AUX_PASS |
                       PATH_RAY_REFLECTION_SPLIT_DONE | PATH_RAY_SUBSURFACE)))
    {
      path_flag |= PATH_RAY_REFLECTION_SPLIT_DONE;
      INTEGRATOR_STATE_WRITE(state, path, flag) = path_flag;
      const bool is_full_holdout = ((sd.runtime_flag & SR_HOLDOUT) ||
                                    (sd.object_flag & SD_OBJECT_HOLDOUT_MASK)) &&
                                   !(sd.runtime_flag & (SR_BSDF | SR_BSSRDF | SR_TRANSPARENT));
      if (!is_full_holdout && surface_shader_has_reflection(&sd)) {
        integrator_split_reflection_pass(kg, state, &sd);
      }
    }

#ifdef __SPECTRAL__
    /* Run dispersion throughput update AFTER auxiliary pass splits so Reflection/Refraction
     * auxiliary paths never inherit single-wavelength tinted throughput or PATH_RAY_SPECTRAL. */
    if (sd.runtime_flag & SR_BSDF_HAS_DISPERSION) {
      update_path_throughput_for_dispersion(kg, state, sd.rand_wavelength);
      path_flag = INTEGRATOR_STATE(state, path, flag);
    }
#endif

    /* After shader evaluation, in case of texture cache miss. */
    guiding_record_surface_segment(kg, state, &sd);

#ifdef __SUBSURFACE__
    if (path_flag & PATH_RAY_SUBSURFACE) {
      /* When coming from inside subsurface scattering, setup a diffuse
       * closure to perform lighting at the exit point. */
      subsurface_shader_data_setup(kg, &sd);
      INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_SUBSURFACE;
    }
    else
#endif
    {
      /* Filter closures. */
      surface_shader_prepare_closures(kg, state, &sd, path_visibility);

      /* Evaluate holdout. */
      if (!integrate_surface_holdout(kg, state, &sd, render_buffer)) {
        return LABEL_NONE;
      }

      /* Write emission. */
      if (sd.runtime_flag & SR_EMISSION) {
        integrate_surface_emission(kg, state, &sd, render_buffer);
      }

      /* Perform path termination. Most paths have already been terminated in
       * the intersect_closest kernel, this is just for emission and for dividing
       * throughput by the probability at the right moment.
       *
       * Also ensure we don't do it twice for SSS at both the entry and exit point. */
      if (integrate_surface_terminate(state, path_flag)) {
        return LABEL_NONE;
      }

      /* Write render passes. */
#ifdef __PASSES__
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_PASSES);
      film_write_data_passes(kg, state, path_flag, &sd, render_buffer);
#endif

#ifdef __DENOISING_FEATURES__
      film_write_denoising_features_surface(kg, state, path_flag, &sd, render_buffer);
#endif
    }

    /* Load random number state. */
    RNGState rng_state;
    path_state_rng_load(state, &rng_state);

#if defined(__PATH_GUIDING__) && PATH_GUIDING_LEVEL >= 4
    if (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) {
      surface_shader_prepare_guiding(kg, state, &sd, &rng_state);
      guiding_write_debug_passes(kg, state, &sd, render_buffer);
    }
#endif
    /* Direct light. */
    PROFILING_EVENT(PROFILING_SHADE_SURFACE_DIRECT_LIGHT);
    const ShaderEvalResult result = integrate_surface_direct_light<node_feature_mask>(
        kg, state, &sd, &rng_state);
    if (result == SHADER_EVAL_CACHE_MISS) {
      return LABEL_CACHE_MISS;
    }

#if defined(__AO__)
    /* Ambient occlusion pass. */
    if (kernel_data.kernel_features & KERNEL_FEATURE_AO) {
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_AO);
      integrate_surface_ao(kg, state, &sd, &rng_state);
    }
#endif

    PROFILING_EVENT(PROFILING_SHADE_SURFACE_INDIRECT_LIGHT);
    continue_path_label = integrate_surface_bsdf_bssrdf_bounce(kg, state, &sd, &rng_state);
#ifdef __VOLUME__
  }
  else {
    if (integrate_surface_terminate(state, path_flag)) {
      return LABEL_NONE;
    }

#  ifdef __DENOISING_FEATURES__
    film_write_denoising_features_surface_volume(kg, state, &sd, render_buffer);
#  endif

    PROFILING_EVENT(PROFILING_SHADE_SURFACE_INDIRECT_LIGHT);
    continue_path_label = integrate_surface_volume_only_bounce(state, &sd);
  }

  if (continue_path_label & LABEL_TRANSMIT) {
    /* Enter/Exit volume. */
    volume_stack_enter_exit<false>(kg, state, &sd);
  }
#endif

  return continue_path_label;
}

template<DeviceKernel current_kernel>
ccl_device_forceinline void integrator_shade_surface_next_kernel(IntegratorState state)
{
  if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SUBSURFACE) {
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE);
  }
  else {
    kernel_assert(INTEGRATOR_STATE(state, ray, tmax) != 0.0f);
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
  }
}

template<uint64_t node_feature_mask = KERNEL_FEATURE_NODE_MASK_SURFACE &
                                      ~KERNEL_FEATURE_NODE_RAYTRACE,
         DeviceKernel current_kernel = DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE>
ccl_device_forceinline void integrator_shade_surface(KernelGlobals kg,
                                                     IntegratorState state,
                                                     ccl_global float *ccl_restrict render_buffer)
{
  const int continue_path_label = integrate_surface<node_feature_mask>(kg, state, render_buffer);
  if (continue_path_label == LABEL_CACHE_MISS) {
    integrator_path_cache_miss_sorted(state, current_kernel);
    return;
  }

#ifdef __MNEE__
  /* Cleanup MNEE flag and shadow path if it was not reused for shadow trace. */
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    INTEGRATOR_STATE_WRITE(state, path, mnee) &= ~PATH_MNEE_SAMPLED;

    const IntegratorShadowState shadow_state = integrator_state_get_mnee_shadow_state(state);
    if (INTEGRATOR_STATE(shadow_state, shadow_path, queued_kernel) ==
        DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING)
    {
      integrator_shadow_path_terminate(shadow_state,
                                       DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING);
    }
  }
#endif

  if (continue_path_label == LABEL_NONE) {
    integrator_path_terminate(kg, state, render_buffer, current_kernel);
    return;
  }

#ifdef __SHADOW_LINKING__
  /* No need to cast shadow linking rays at a transparent bounce: the lights will be accumulated
   * via the main path in this case. BSSRDF bounces continue with intersect_subsurface. */
  if ((continue_path_label & (LABEL_TRANSPARENT | LABEL_SUBSURFACE_SCATTER)) == 0 &&
      !(INTEGRATOR_STATE(state, path, flag) & PATH_RAY_REFRACTION_PASS))
  {
    if (shadow_linking_schedule_intersection_kernel<current_kernel>(kg, state)) {
      return;
    }
  }
#endif

  integrator_shade_surface_next_kernel<current_kernel>(state);
}

ccl_device_forceinline void integrator_shade_surface_raytrace(
    KernelGlobals kg, IntegratorState state, ccl_global float *ccl_restrict render_buffer)
{
  integrator_shade_surface<KERNEL_FEATURE_NODE_MASK_SURFACE,
                           DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE>(
      kg, state, render_buffer);
}

CCL_NAMESPACE_END
