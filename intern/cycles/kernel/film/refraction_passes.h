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
    *r_albedo = sd->closure_pbr_albedo * inv_w;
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

/* One endpoint writer for both optical queries. Only the film offsets differ. */
#define AUX_OFFSET(field) \
  (reflection ? kernel_data.film.pass_reflection_##field : kernel_data.film.pass_refraction_##field)

template<bool reflection>
ccl_device_inline void film_write_auxiliary_ray(
    KernelGlobals kg, ConstIntegratorState state, ccl_global float *ccl_restrict render_buffer)
{
#ifdef __PASSES__
  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  if (AUX_OFFSET(throughput) != PASS_UNUSED) {
    const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
    film_write_pass_spectrum(buffer + AUX_OFFSET(throughput),
                             kernel_data.film.use_sdpb ? throughput : saturate(throughput));
  }
  if (AUX_OFFSET(direction) != PASS_UNUSED) {
    film_write_pass_float3(buffer + AUX_OFFSET(direction),
                           safe_normalize(INTEGRATOR_STATE(state, ray, D)));
  }
#endif
}

template<bool reflection>
ccl_device_inline void film_write_auxiliary_surface(KernelGlobals kg,
                                                    ConstIntegratorState state,
                                                    const ccl_private ShaderData *sd,
                                                    ccl_global float *ccl_restrict render_buffer)
{
#ifdef __PASSES__
  film_write_auxiliary_ray<reflection>(kg, state, render_buffer);
  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  film_write_principled_inputs<reflection ? 1 : 2>(kg, sd, buffer);
  Spectrum albedo = zero_spectrum();
  float roughness = 0.0f;
  float metallic = 0.0f;
  if (AUX_OFFSET(albedo) != PASS_UNUSED || AUX_OFFSET(roughness) != PASS_UNUSED ||
      AUX_OFFSET(metallic) != PASS_UNUSED)
  {
    surface_shader_refraction_pbr(kg, sd, &albedo, &roughness, &metallic);
  }
  const float inv = safe_divide(1.0f, sd->closure_pbr_weight);
  const Spectrum emission = max(surface_shader_emission(sd), zero_spectrum());
  const Spectrum beta = INTEGRATOR_STATE(state, path, throughput);

  if (AUX_OFFSET(albedo) != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + AUX_OFFSET(albedo), albedo);
  }
  if (AUX_OFFSET(normal) != PASS_UNUSED) {
    film_write_pass_float3(buffer + AUX_OFFSET(normal), surface_shader_average_normal(sd));
  }
  if (AUX_OFFSET(geo_normal) != PASS_UNUSED) {
    film_write_pass_float3(buffer + AUX_OFFSET(geo_normal), sd->Ng);
  }
  if (AUX_OFFSET(depth) != PASS_UNUSED) {
    film_write_pass_float(buffer + AUX_OFFSET(depth), fmaxf(INTEGRATOR_STATE(state, path, refraction_depth), 0.0f));
  }
  if (AUX_OFFSET(position) != PASS_UNUSED) {
    film_write_pass_float3(buffer + AUX_OFFSET(position), sd->P);
  }
  if (AUX_OFFSET(roughness) != PASS_UNUSED) {
    film_write_pass_float(buffer + AUX_OFFSET(roughness), roughness);
  }
  if (AUX_OFFSET(metallic) != PASS_UNUSED) {
    film_write_pass_float(buffer + AUX_OFFSET(metallic), metallic);
  }
  if (AUX_OFFSET(optics) != PASS_UNUSED) {
    film_write_pass_float3(buffer + AUX_OFFSET(optics), make_float3(0.0f, 1.5f, 0.5f) + inv * sd->closure_pbr_optics);
  }
  if (AUX_OFFSET(alpha) != PASS_UNUSED) {
    film_write_pass_float(buffer + AUX_OFFSET(alpha), 1.0f + inv * sd->closure_pbr_alpha);
  }
  if (AUX_OFFSET(bsdf) != PASS_UNUSED) {
    film_write_pass_float3(buffer + AUX_OFFSET(bsdf), make_float3(0.0f, 0.03f, 0.0f) + inv * sd->closure_pbr_bsdf);
  }
  if (AUX_OFFSET(anisotropic) != PASS_UNUSED) {
    film_write_pass_float(buffer + AUX_OFFSET(anisotropic), inv * sd->closure_pbr_anisotropic);
  }
  if (AUX_OFFSET(diffuse_color) != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + AUX_OFFSET(diffuse_color), surface_shader_diffuse(kg, sd));
  }
  if (AUX_OFFSET(glossy_color) != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + AUX_OFFSET(glossy_color), surface_shader_glossy(kg, sd));
  }
  if (AUX_OFFSET(transmission_color) != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + AUX_OFFSET(transmission_color), surface_shader_transmission(kg, sd));
  }
  if (AUX_OFFSET(emission) != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + AUX_OFFSET(emission), emission);
  }
  if (AUX_OFFSET(transport) != PASS_UNUSED) {
    film_write_pass_spectrum(buffer + AUX_OFFSET(transport), beta * emission);
  }
  if (AUX_OFFSET(mask) != PASS_UNUSED) {
    film_write_pass_float(buffer + AUX_OFFSET(mask), 1.0f);
  }
#endif
}
#undef AUX_OFFSET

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

/* True when all active closures are smooth mirror/metallic reflectors (no diffuse/glass/emission). */
ccl_device_inline bool surface_shader_is_specular_mirror(const ccl_private ShaderData *sd)
{
  if (!(sd->runtime_flag & SR_BSDF) ||
      (sd->runtime_flag & (SR_EMISSION | SR_BSSRDF | SR_TRANSPARENT)))
  {
    return false;
  }
  bool has_mirror = false;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (is_zero(sc->weight)) {
      continue;
    }
    if (CLOSURE_IS_BSDF_MICROFACET(sc->type) && !CLOSURE_IS_REFRACTION(sc->type) &&
        !CLOSURE_IS_GLASS(sc->type))
    {
      const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
      const bool is_mirror_fresnel = (bsdf->fresnel_type == MicrofacetFresnel::CONDUCTOR ||
                                      bsdf->fresnel_type == MicrofacetFresnel::F82_TINT ||
                                      bsdf->fresnel_type == MicrofacetFresnel::NONE);
      /* alpha = roughness^2 in Cycles; alpha <= 0.0625 corresponds to roughness <= 0.25. */
      if (is_mirror_fresnel && bsdf->alpha_x <= 0.0625f && bsdf->alpha_y <= 0.0625f) {
        has_mirror = true;
        continue;
      }
    }
    return false;
  }
  return has_mirror;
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

/* ---------------- Unified Bounce>=1 Fresnel Fork Helpers (v7 + v8 transport) ---------------- */

static constexpr uint8_t AUX_PATH_SECONDARY_BIT = 0x80u;

ccl_device_forceinline uint8_t aux_path_pack_flags(const int used_forks,
                                                   const int cpu_slot,
                                                   const bool is_secondary)
{
  return uint8_t((uint(used_forks) & 0x07u) | ((uint(cpu_slot) & 0x07u) << 3u) |
                 (is_secondary ? AUX_PATH_SECONDARY_BIT : 0u));
}

ccl_device_forceinline bool aux_path_is_secondary(ConstIntegratorState state)
{
  return (INTEGRATOR_STATE(state, path, aux_fork_flags) & AUX_PATH_SECONDARY_BIT) != 0u;
}

ccl_device_forceinline int aux_path_used_forks(ConstIntegratorState state)
{
  return int(INTEGRATOR_STATE(state, path, aux_fork_flags) & 0x07u);
}

ccl_device_forceinline int aux_path_cpu_slot(ConstIntegratorState state)
{
  return int((INTEGRATOR_STATE(state, path, aux_fork_flags) >> 3u) & 0x07u);
}

/* Secondary forked branch writes ONLY weighted Emission (and Direct via NEE) + exact beta-weighted
 * joint Transport; G-Buffer passes remain strictly on the dominant branch. */
ccl_device_inline void film_write_aux_secondary_emission(
    KernelGlobals kg,
    ConstIntegratorState state,
    const ccl_private ShaderData *sd,
    ccl_global float *ccl_restrict render_buffer,
    const bool is_reflection_pass,
    const float radiance_weight)
{
#ifdef __PASSES__
  if (radiance_weight <= 1e-5f) {
    return;
  }
  const Spectrum raw_emission = max(surface_shader_emission(sd), zero_spectrum());
  if (is_zero(raw_emission)) {
    return;
  }
  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
  const Spectrum emission = raw_emission * radiance_weight;
  const Spectrum transport_beta = max(INTEGRATOR_STATE(state, path, throughput), zero_spectrum());
  if (is_reflection_pass) {
    if (kernel_data.film.pass_reflection_emission != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_reflection_emission, emission);
    }
    if (kernel_data.film.pass_reflection_transport != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_reflection_transport,
                               raw_emission * transport_beta);
    }
  }
  else {
    if (kernel_data.film.pass_refraction_emission != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_refraction_emission, emission);
    }
    if (kernel_data.film.pass_refraction_transport != PASS_UNUSED) {
      film_write_pass_spectrum(buffer + kernel_data.film.pass_refraction_transport,
                               raw_emission * transport_beta);
    }
  }
#else
  (void)kg;
  (void)state;
  (void)sd;
  (void)render_buffer;
  (void)is_reflection_pass;
  (void)radiance_weight;
#endif
}

/* Sample a single microfacet normal H on a glass BSDF and evaluate BOTH its reflection
 * and refraction lobes simultaneously (used on bounce >= 1 for argmax(F, T) dominant choice
 * and optional 1->2 secondary Fresnel fork when D_f > 1). */
template<MicrofacetType m_type>
ccl_device_inline void aux_glass_microfacet_sample_dual(
    KernelGlobals kg,
    const ccl_private ShaderData *sd,
    const ccl_private MicrofacetBsdf *bsdf,
    const float2 rand,
    ccl_private bool *r_refl_valid,
    ccl_private float3 *r_refl_wo,
    ccl_private Spectrum *r_refl_weight,
    ccl_private bool *r_refr_valid,
    ccl_private float3 *r_refr_wo,
    ccl_private Spectrum *r_refr_weight,
    ccl_private float *r_avg_roughness_sq,
    ccl_private bool *r_is_singular)
{
  *r_refl_valid = false;
  *r_refr_valid = false;
  *r_refl_wo = zero_float3();
  *r_refr_wo = zero_float3();
  *r_refl_weight = zero_spectrum();
  *r_refr_weight = zero_spectrum();
  *r_avg_roughness_sq = 0.0f;
  *r_is_singular = true;

  const float3 N = bsdf->N;
  const float3 wi = sd->wi;
  const float cos_NI = dot(N, wi);
  if (cos_NI <= 0.0f) {
    return;
  }

  const float m_eta = bsdf->ior;
  const float m_inv_eta = safe_divide(1.0f, m_eta);
  const float alpha_x = bsdf->alpha_x;
  const float alpha_y = bsdf->alpha_y;
  const bool m_singular = alpha_is_almost_specular(alpha_x, alpha_y);
  *r_avg_roughness_sq = alpha_x * alpha_y;
  *r_is_singular = m_singular;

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
    return;
  }

  float cos_HO = 0.0f;
  const FresnelCoeff coeff = microfacet_fresnel(kg, bsdf, cos_HI, &cos_HO);
  const Spectrum reflectance = coeff.reflectance;
  const Spectrum transmittance = coeff.transmittance;

  /* Evaluate reflection lobe. */
  if (!is_zero(reflectance)) {
    const float3 wo_r = 2.0f * cos_HI * H - wi;
    const float cos_NO = dot(N, wo_r);
    const float cos_NgO = dot(sd->Ng, wo_r);
    if (cos_NgO > 0.0f && cos_NO > 0.0f) {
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
      weight = bsdf->weight * max(weight, zero_spectrum());
      if (!is_zero(weight)) {
        *r_refl_valid = true;
        *r_refl_wo = wo_r;
        *r_refl_weight = weight;
      }
    }
  }

  /* Evaluate refraction lobe. */
  if (!is_zero(transmittance)) {
    const float3 wo_t = refract_angle(wi, H, cos_HO, m_inv_eta);
    const float cos_NO = dot(N, wo_t);
    const float cos_NgO = dot(sd->Ng, wo_t);
    if (cos_NgO < 0.0f && cos_NO < 0.0f) {
      Spectrum weight = transmittance;
      const bool t_singular = m_singular || (fabsf(m_eta - 1.0f) < 1e-4f);
      if (!t_singular) {
        const float alpha2 = alpha_x * alpha_y;
        const float lambdaO = bsdf_lambda<m_type>(alpha2, cos_NO);
        const float lambdaI = bsdf_lambda<m_type>(alpha2, cos_NI);
        weight *= safe_divide(1.0f + lambdaI, 1.0f + lambdaI + lambdaO);
      }
      if (m_type == MicrofacetType::GGX) {
        weight *= bsdf->energy_scale;
      }
      weight = bsdf->weight * max(weight, zero_spectrum());
      if (!is_zero(weight)) {
        *r_refr_valid = true;
        *r_refr_wo = wo_t;
        *r_refr_weight = weight;
      }
    }
  }
}

CCL_NAMESPACE_END
