/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/camera/camera.h"
#include "kernel/closure/bsdf.h"
#include "kernel/closure/bsdf_microfacet.h"
#include "kernel/closure/bsdf_ray_portal.h"
#include "kernel/film/write.h"
#include "kernel/integrator/path_state.h"
#include "kernel/integrator/surface_shader.h"

CCL_NAMESPACE_BEGIN

ccl_device_forceinline bool is_refraction_pass_closure(const ClosureType type)
{
  return CLOSURE_IS_GLASS(type) || CLOSURE_IS_BSDF_TRANSMISSION(type) ||
         CLOSURE_IS_BSDF_TRANSPARENT(type) || CLOSURE_IS_RAY_PORTAL(type);
}

ccl_device_inline bool surface_shader_has_refraction_or_transparency(
    const ccl_private ShaderData *sd)
{
  if (sd->runtime_flag & (SR_BSDF_HAS_TRANSMISSION | SR_RAY_PORTAL)) {
    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];
      if (is_refraction_pass_closure(sc->type) && !is_zero(sc->weight)) {
        return true;
      }
    }
  }
  if ((sd->runtime_flag & SR_TRANSPARENT) && !is_zero(sd->closure_transparent_extinction)) {
    return true;
  }
  return false;
}

ccl_device_inline float refraction_closure_pick_weight(KernelGlobals kg,
                                                       const ccl_private ShaderData *sd,
                                                       const ccl_private ShaderClosure *sc,
                                                       const bool allow_tir)
{
  if (!is_refraction_pass_closure(sc->type) || is_zero(sc->weight)) {
    return 0.0f;
  }
  if (CLOSURE_IS_BSDF_TRANSPARENT(sc->type) || CLOSURE_IS_RAY_PORTAL(sc->type)) {
    return fabsf(average(sc->weight));
  }
  if (CLOSURE_IS_GLASS(sc->type) || CLOSURE_IS_REFRACTION(sc->type)) {
    const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
    const Spectrum trans_albedo = bsdf_microfacet_estimate_albedo(
        kg, sd->wi, bsdf, allow_tir, true);
    const float w = fabsf(average(sc->weight * trans_albedo));
    return (w > 1e-7f) ? w : fabsf(average(sc->weight)) * 1e-4f;
  }
  return fmaxf(sc->sample_weight, fabsf(average(sc->weight)));
}

/* Extract intrinsic PBR parameters (albedo, roughness, metallic) of an opaque hit surface.
 * Uses direct SVM node inputs accumulated in ShaderData when available (preserving metallic
 * base color and avoiding view-dependent coat/specular Fresnel darkening), with a closure
 * inspection fallback for OSL shaders. */
ccl_device_inline void surface_shader_refraction_pbr(KernelGlobals kg,
                                                     const ccl_private ShaderData *sd,
                                                     ccl_private Spectrum *r_albedo,
                                                     ccl_private float *r_roughness,
                                                     ccl_private float *r_metallic)
{
  if (sd->closure_pbr_weight > 0.0f) {
    const float inv_w = 1.0f / sd->closure_pbr_weight;
    *r_albedo = saturate(sd->closure_pbr_albedo * inv_w);
    *r_roughness = saturatef(sd->closure_pbr_roughness * inv_w);
    *r_metallic = saturatef(sd->closure_pbr_metallic * inv_w);
    return;
  }

  /* Fallback for OSL or custom closures without SVM PBR accumulation. */
  Spectrum sum_albedo = zero_spectrum();
  float sum_roughness = 0.0f;
  float sum_metallic = 0.0f;
  float sum_weight = 0.0f;

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      continue;
    }

    const float w = fabsf(average(sc->weight));
    if (w <= 0.0f) {
      continue;
    }

    if (CLOSURE_IS_BSSRDF(sc->type)) {
      const ccl_private Bssrdf *bssrdf = (const ccl_private Bssrdf *)sc;
      sum_albedo += sc->weight;
      sum_roughness += w * sqrtf(saturatef(bssrdf->alpha));
      sum_weight += w;
    }
    else if (CLOSURE_IS_BSDF_DIFFUSE(sc->type)) {
      sum_albedo += bsdf_albedo(kg, sd, sc, true, true);
      const float r_sq = bsdf_get_roughness_pass_squared(sc);
      sum_roughness += w * ((r_sq >= 0.0f) ? sqrtf(sqrtf(r_sq)) : 1.0f);
      sum_weight += w;
    }
    else if (CLOSURE_IS_BSDF_MICROFACET(sc->type)) {
      const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
      const float rough = sqrtf(sqrtf(saturatef(bsdf->alpha_x * bsdf->alpha_y)));
      if (bsdf->fresnel_type == MicrofacetFresnel::F82_TINT) {
        const ccl_private FresnelF82Tint *fresnel = (const ccl_private FresnelF82Tint *)
                                                        bsdf->fresnel;
        sum_albedo += sc->weight * fresnel->f0;
        sum_metallic += w;
        sum_roughness += w * rough;
        sum_weight += w;
      }
      else if (bsdf->fresnel_type == MicrofacetFresnel::CONDUCTOR) {
        const ccl_private FresnelConductor *fresnel = (const ccl_private FresnelConductor *)
                                                          bsdf->fresnel;
        sum_albedo += sc->weight * fresnel_conductor(1.0f, fresnel->ior);
        sum_metallic += w;
        sum_roughness += w * rough;
        sum_weight += w;
      }
      else if (bsdf->fresnel_type == MicrofacetFresnel::NONE) {
        sum_albedo += sc->weight;
        sum_metallic += w;
        sum_roughness += w * rough;
        sum_weight += w;
      }
    }
    else if (CLOSURE_IS_BSDF_GLOSSY(sc->type)) {
      sum_albedo += bsdf_albedo(kg, sd, sc, true, false);
      const float r_sq = bsdf_get_roughness_pass_squared(sc);
      sum_roughness += w * ((r_sq >= 0.0f) ? sqrtf(sqrtf(r_sq)) : 0.0f);
      sum_metallic += w;
      sum_weight += w;
    }
  }

  if (sum_weight > 0.0f) {
    const float inv_w = 1.0f / sum_weight;
    *r_albedo = saturate(sum_albedo);
    *r_roughness = saturatef(sum_roughness * inv_w);
    *r_metallic = saturatef(sum_metallic * inv_w);
  }
  else {
    *r_albedo = zero_spectrum();
    *r_roughness = (sd->runtime_flag & SR_BSDF) ? saturatef(surface_shader_average_roughness(sd)) : 0.0f;
    *r_metallic = 0.0f;
  }
}

ccl_device_inline void film_write_refraction_passes_surface(
    KernelGlobals kg,
    ConstIntegratorState state,
    const ccl_private ShaderData *sd,
    ccl_global float *ccl_restrict render_buffer)
{
#ifdef __PASSES__
  const int flag = kernel_data.film.refraction_pass_flag;
  if (!flag) {
    return;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  Spectrum albedo = zero_spectrum();
  float roughness = 0.0f;
  float metallic = 0.0f;
  if (flag &
      (PASSMASK(REFRACTION_ALBEDO) | PASSMASK(REFRACTION_ROUGHNESS) |
       PASSMASK(REFRACTION_METALLIC)))
  {
    surface_shader_refraction_pbr(kg, sd, &albedo, &roughness, &metallic);
  }

  if (flag & PASSMASK(REFRACTION_ALBEDO)) {
    film_write_pass_spectrum(buffer + kernel_data.film.pass_refraction_albedo, albedo);
  }
  if (flag & PASSMASK(REFRACTION_NORMAL)) {
    const float3 normal = surface_shader_average_normal(sd);
    film_write_pass_float3(buffer + kernel_data.film.pass_refraction_normal, normal);
  }
  if (flag & PASSMASK(REFRACTION_DEPTH)) {
    const float depth = fmaxf(INTEGRATOR_STATE(state, path, refraction_depth), 0.0f);
    film_write_pass_float(buffer + kernel_data.film.pass_refraction_depth, depth);
  }
  if (flag & PASSMASK(REFRACTION_ROUGHNESS)) {
    film_write_pass_float(buffer + kernel_data.film.pass_refraction_roughness, roughness);
  }
  if (flag & PASSMASK(REFRACTION_METALLIC)) {
    film_write_pass_float(buffer + kernel_data.film.pass_refraction_metallic, metallic);
  }
  if (flag & PASSMASK(REFRACTION_EMISSION)) {
    const Spectrum emission = max(surface_shader_emission(sd), zero_spectrum());
    film_write_pass_spectrum(buffer + kernel_data.film.pass_refraction_emission, emission);
  }
  if (flag & PASSMASK(REFRACTION_POSITION)) {
    film_write_pass_float3(buffer + kernel_data.film.pass_refraction_position, sd->P);
  }
  if (flag & PASSMASK(REFRACTION_THROUGHPUT)) {
    const Spectrum throughput = saturate(INTEGRATOR_STATE(state, path, throughput));
    film_write_pass_spectrum(buffer + kernel_data.film.pass_refraction_throughput, throughput);
  }
  if (flag & PASSMASK(REFRACTION_DIRECTION)) {
    const float3 direction = safe_normalize(INTEGRATOR_STATE(state, ray, D));
    film_write_pass_float3(buffer + kernel_data.film.pass_refraction_direction, direction);
  }
  if (flag & PASSMASK(REFRACTION_MASK)) {
    film_write_pass_float(buffer + kernel_data.film.pass_refraction_mask, 1.0f);
  }
#endif
}

ccl_device_inline void film_write_refraction_passes_background(
    KernelGlobals kg, ConstIntegratorState state, ccl_global float *ccl_restrict render_buffer)
{
#ifdef __PASSES__
  const int flag = kernel_data.film.refraction_pass_flag;
  if (!flag) {
    return;
  }

  /* When the refracted ray exits into nothing/sky, only throughput and direction are non-zero;
   * hidden surface properties (albedo, normal, depth, roughness, metallic, emission, mask)
   * remain 0. */
  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  if (flag & PASSMASK(REFRACTION_THROUGHPUT)) {
    const Spectrum throughput = saturate(INTEGRATOR_STATE(state, path, throughput));
    film_write_pass_spectrum(buffer + kernel_data.film.pass_refraction_throughput, throughput);
  }
  if (flag & PASSMASK(REFRACTION_DIRECTION)) {
    const float3 direction = safe_normalize(INTEGRATOR_STATE(state, ray, D));
    film_write_pass_float3(buffer + kernel_data.film.pass_refraction_direction, direction);
  }
#endif
}

/* Sample deterministic refraction (or internal TIR when inside dielectric) on a MicrofacetBsdf,
 * returning the physical transmitted (or internally reflected) energy fraction without dividing
 * by Fresnel lobe selection probability. */
template<MicrofacetType m_type>
ccl_device_inline int refraction_microfacet_sample(KernelGlobals kg,
                                                   const ccl_private ShaderData *sd,
                                                   const ccl_private MicrofacetBsdf *bsdf,
                                                   const float2 rand,
                                                   const bool allow_tir,
                                                   ccl_private Spectrum *r_throughput_weight,
                                                   ccl_private float3 *r_wo,
                                                   ccl_private float *r_avg_roughness_sq)
{
  const float3 N = bsdf->N;
  const float3 wi = sd->wi;
  const float cos_NI = dot(N, wi);
  if (cos_NI <= 0.0f) {
    return LABEL_NONE;
  }

  const float m_eta = bsdf->ior;
  const float m_inv_eta = safe_divide(1.0f, m_eta);
  const float alpha_x = bsdf->alpha_x;
  const float alpha_y = bsdf->alpha_y;
  bool m_singular = alpha_is_almost_specular(alpha_x, alpha_y);

  float3 H;
  float3 local_H = make_float3(0.0f, 0.0f, 1.0f);
  float3 local_I = make_float3(0.0f, 0.0f, cos_NI);
  if (m_singular) {
    H = N;
  }
  else {
    float3 X, Y;
    if (alpha_x == alpha_y) {
      make_orthonormals(N, &X, &Y);
    }
    else {
      make_orthonormals_tangent(N, bsdf->T, &X, &Y);
    }

    local_I = make_float3(dot(X, wi), dot(Y, wi), cos_NI);
    if (m_type == MicrofacetType::GGX) {
      local_H = microfacet_ggx_sample_vndf(local_I, alpha_x, alpha_y, rand);
    }
    else {
      local_H = microfacet_beckmann_sample_vndf(local_I, alpha_x, alpha_y, rand);
    }
    H = to_global(local_H, X, Y, N);
  }

  const float cos_HI = dot(H, wi);
  if (cos_HI <= 0.0f) {
    return LABEL_NONE;
  }

  float cos_HO = 0.0f;
  const FresnelCoeff coeff = microfacet_fresnel(kg, bsdf, cos_HI, &cos_HO);
  const Spectrum reflectance = coeff.reflectance;
  const Spectrum transmittance = coeff.transmittance;

  bool do_refract = !is_zero(transmittance);
  if (!do_refract) {
    if (allow_tir && !is_zero(reflectance)) {
      do_refract = false;
    }
    else {
      return LABEL_NONE;
    }
  }

  const float3 wo = do_refract ? refract_angle(wi, H, cos_HO, m_inv_eta) :
                                 (2.0f * cos_HI * H - wi);

  const float cos_NO = dot(N, wo);
  const float cos_NgO = dot(sd->Ng, wo);
  if ((cos_NgO < 0.0f) != do_refract || (cos_NO < 0.0f) != do_refract) {
    return LABEL_NONE;
  }

  Spectrum weight = do_refract ? transmittance : reflectance;
  if (do_refract) {
    m_singular = m_singular || (fabsf(m_eta - 1.0f) < 1e-4f);
  }

  if (!m_singular) {
    float lambdaI, lambdaO;
    if (alpha_x == alpha_y || do_refract) {
      const float alpha2 = alpha_x * alpha_y;
      lambdaO = bsdf_lambda<m_type>(alpha2, cos_NO);
      lambdaI = bsdf_lambda<m_type>(alpha2, cos_NI);
    }
    else {
      const float3 local_O = 2.0f * cos_HI * local_H - local_I;
      lambdaO = bsdf_aniso_lambda<m_type>(alpha_x, alpha_y, local_O);
      lambdaI = bsdf_aniso_lambda<m_type>(alpha_x, alpha_y, local_I);
    }
    weight *= safe_divide(1.0f + lambdaI, 1.0f + lambdaI + lambdaO);
  }

  if (m_type == MicrofacetType::GGX) {
    weight *= bsdf->energy_scale;
  }

  *r_throughput_weight = bsdf->weight * max(weight, zero_spectrum());
  *r_wo = wo;
  *r_avg_roughness_sq = alpha_x * alpha_y;

  return (do_refract ? LABEL_TRANSMIT : LABEL_REFLECT) |
         (m_singular ? LABEL_SINGULAR : LABEL_GLOSSY);
}

/* ---------------- 1-Bounce Reflection Auxiliary Passes (v6) ---------------- */

ccl_device_forceinline bool is_reflection_pass_closure(const ccl_private ShaderClosure *sc)
{
  if (is_zero(sc->weight)) {
    return false;
  }
  if (CLOSURE_IS_GLASS(sc->type)) {
    return true;
  }
  if (CLOSURE_IS_BSDF_MICROFACET(sc->type) && !CLOSURE_IS_REFRACTION(sc->type)) {
    const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
    /* Include all conductors/metals and smooth-to-medium glossy dielectrics (roughness <= ~0.63). */
    const bool is_metal = (bsdf->fresnel_type == MicrofacetFresnel::CONDUCTOR ||
                           bsdf->fresnel_type == MicrofacetFresnel::F82_TINT);
    return is_metal || (bsdf->alpha_x <= 0.4f || bsdf->alpha_y <= 0.4f);
  }
  return CLOSURE_IS_BSDF_GLOSSY(sc->type);
}

ccl_device_inline bool surface_shader_has_reflection(const ccl_private ShaderData *sd)
{
  if (!(sd->runtime_flag & SR_BSDF)) {
    return false;
  }
  for (int i = 0; i < sd->num_closure; i++) {
    if (is_reflection_pass_closure(&sd->closure[i])) {
      return true;
    }
  }
  return false;
}

ccl_device_inline float reflection_closure_pick_weight(KernelGlobals kg,
                                                       const ccl_private ShaderData *sd,
                                                       const ccl_private ShaderClosure *sc)
{
  if (!is_reflection_pass_closure(sc)) {
    return 0.0f;
  }
  if (CLOSURE_IS_BSDF_MICROFACET(sc->type)) {
    const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
    const Spectrum refl_albedo = bsdf_microfacet_estimate_albedo(kg, sd->wi, bsdf, true, false);
    const float w = fabsf(average(sc->weight * refl_albedo));
    return (w > 1e-7f) ? w : fabsf(average(sc->weight)) * 1e-4f;
  }
  return fmaxf(sc->sample_weight, fabsf(average(sc->weight)));
}

/* Sample deterministic/VNDF reflection lobe on a MicrofacetBsdf (including front-Fresnel of glass),
 * returning physical reflected energy fraction without dividing by Fresnel lobe pick probability. */
template<MicrofacetType m_type>
ccl_device_inline int reflection_microfacet_sample(KernelGlobals kg,
                                                   const ccl_private ShaderData *sd,
                                                   const ccl_private MicrofacetBsdf *bsdf,
                                                   const float2 rand,
                                                   ccl_private Spectrum *r_throughput_weight,
                                                   ccl_private float3 *r_wo,
                                                   ccl_private float *r_avg_roughness_sq)
{
  const float3 N = bsdf->N;
  const float3 wi = sd->wi;
  const float cos_NI = dot(N, wi);
  if (cos_NI <= 0.0f) {
    return LABEL_NONE;
  }

  const float alpha_x = bsdf->alpha_x;
  const float alpha_y = bsdf->alpha_y;
  const bool m_singular = alpha_is_almost_specular(alpha_x, alpha_y);

  float3 H;
  float3 local_H = make_float3(0.0f, 0.0f, 1.0f);
  float3 local_I = make_float3(0.0f, 0.0f, cos_NI);
  if (m_singular) {
    H = N;
  }
  else {
    float3 X, Y;
    if (alpha_x == alpha_y) {
      make_orthonormals(N, &X, &Y);
    }
    else {
      make_orthonormals_tangent(N, bsdf->T, &X, &Y);
    }
    local_I = make_float3(dot(X, wi), dot(Y, wi), cos_NI);
    if (m_type == MicrofacetType::GGX) {
      local_H = microfacet_ggx_sample_vndf(local_I, alpha_x, alpha_y, rand);
    }
    else {
      local_H = microfacet_beckmann_sample_vndf(local_I, alpha_x, alpha_y, rand);
    }
    H = to_global(local_H, X, Y, N);
  }

  const float cos_HI = dot(H, wi);
  if (cos_HI <= 0.0f) {
    return LABEL_NONE;
  }

  const float3 wo = 2.0f * cos_HI * H - wi;
  const float cos_NO = dot(N, wo);
  const float cos_NgO = dot(sd->Ng, wo);
  if (cos_NgO <= 0.0f || cos_NO <= 0.0f) {
    return LABEL_NONE;
  }

  float cos_HO = 0.0f;
  const FresnelCoeff coeff = microfacet_fresnel(kg, bsdf, cos_HI, &cos_HO);
  const Spectrum reflectance = coeff.reflectance;
  const Spectrum transmittance = coeff.transmittance;
  if (is_zero(reflectance)) {
    return LABEL_NONE;
  }

  Spectrum weight = reflectance;
  if (!m_singular) {
    float lambdaI, lambdaO;
    if (alpha_x == alpha_y) {
      const float alpha2 = alpha_x * alpha_y;
      lambdaO = bsdf_lambda<m_type>(alpha2, cos_NO);
      lambdaI = bsdf_lambda<m_type>(alpha2, cos_NI);
    }
    else {
      const float3 local_O = 2.0f * cos_HI * local_H - local_I;
      lambdaO = bsdf_aniso_lambda<m_type>(alpha_x, alpha_y, local_O);
      lambdaI = bsdf_aniso_lambda<m_type>(alpha_x, alpha_y, local_I);
    }
    weight *= safe_divide(1.0f + lambdaI, 1.0f + lambdaI + lambdaO);
  }

  if (m_type == MicrofacetType::GGX) {
    weight *= bsdf->energy_scale;
  }

  *r_throughput_weight = bsdf->weight * max(weight, zero_spectrum());
  *r_wo = wo;
  *r_avg_roughness_sq = alpha_x * alpha_y;

  return LABEL_REFLECT | (m_singular ? LABEL_SINGULAR : LABEL_GLOSSY);
}

ccl_device_inline void film_write_reflection_passes_surface(
    KernelGlobals kg,
    ConstIntegratorState state,
    const ccl_private ShaderData *sd,
    ccl_global float *ccl_restrict render_buffer)
{
#ifdef __PASSES__
  const int flag = kernel_data.film.reflection_pass_flag;
  if (!flag) {
    return;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  if (flag & PASSMASK(REFLECTION_ALBEDO)) {
    Spectrum albedo = zero_spectrum();
    float roughness = 0.0f;
    float metallic = 0.0f;
    surface_shader_refraction_pbr(kg, sd, &albedo, &roughness, &metallic);
    film_write_pass_spectrum(buffer + kernel_data.film.pass_reflection_albedo, albedo);
  }
  if (flag & PASSMASK(REFLECTION_NORMAL)) {
    const float3 normal = surface_shader_average_normal(sd);
    film_write_pass_float3(buffer + kernel_data.film.pass_reflection_normal, normal);
  }
  if (flag & PASSMASK(REFLECTION_DEPTH)) {
    const float depth = fmaxf(INTEGRATOR_STATE(state, path, refraction_depth), 0.0f);
    film_write_pass_float(buffer + kernel_data.film.pass_reflection_depth, depth);
  }
  if (flag & PASSMASK(REFLECTION_EMISSION)) {
    const Spectrum emission = max(surface_shader_emission(sd), zero_spectrum());
    film_write_pass_spectrum(buffer + kernel_data.film.pass_reflection_emission, emission);
  }
  if (flag & PASSMASK(REFLECTION_THROUGHPUT)) {
    const Spectrum throughput = saturate(INTEGRATOR_STATE(state, path, throughput));
    film_write_pass_spectrum(buffer + kernel_data.film.pass_reflection_throughput, throughput);
  }
  if (flag & PASSMASK(REFLECTION_DIRECTION)) {
    const float3 direction = safe_normalize(INTEGRATOR_STATE(state, ray, D));
    film_write_pass_float3(buffer + kernel_data.film.pass_reflection_direction, direction);
  }
  if (flag & PASSMASK(REFLECTION_MASK)) {
    film_write_pass_float(buffer + kernel_data.film.pass_reflection_mask, 1.0f);
  }
#endif
}

ccl_device_inline void film_write_reflection_passes_background(
    KernelGlobals kg, ConstIntegratorState state, ccl_global float *ccl_restrict render_buffer)
{
#ifdef __PASSES__
  const int flag = kernel_data.film.reflection_pass_flag;
  if (!flag) {
    return;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  if (flag & PASSMASK(REFLECTION_THROUGHPUT)) {
    const Spectrum throughput = saturate(INTEGRATOR_STATE(state, path, throughput));
    film_write_pass_spectrum(buffer + kernel_data.film.pass_reflection_throughput, throughput);
  }
  if (flag & PASSMASK(REFLECTION_DIRECTION)) {
    const float3 direction = safe_normalize(INTEGRATOR_STATE(state, ray, D));
    film_write_pass_float3(buffer + kernel_data.film.pass_reflection_direction, direction);
  }
#endif
}

CCL_NAMESPACE_END
