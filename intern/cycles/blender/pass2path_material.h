/* SPDX-FileCopyrightText: 2026 Pass2Path Team
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <vector>

#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

class Scene;
class ShaderGraph;

struct Pass2PathPass {
  const char *name;
  PassType type;
  int channels;
};

/* The same field table defines both the in-memory pass layout and material outputs.
 * Dataset renders select a subset of these fields via the view layer's AOVs. */
void pass2path_add_material_passes(std::vector<Pass2PathPass> &passes, bool full_bsdf);
bool pass2path_material_output(const char *name);
void pass2path_add_material_outputs(Scene *scene, ShaderGraph *graph);

CCL_NAMESPACE_END
