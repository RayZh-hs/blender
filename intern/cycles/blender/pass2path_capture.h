/* SPDX-FileCopyrightText: 2026 Pass2Path Team
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <Python.h>

#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* A comparison owns one render-evaluated scene until both jobs have finished. */
PyObject *pass2path_render_depsgraph_py(PyObject *self, PyObject *py_depsgraph);

/* Capture the requested Pass2Path render passes (including optional equirectangular World HDRI)
 * directly in-process using Cycles, without spawning a separate Blender instance or writing EXRs.
 * Returns a Python dict:
 *   {
 *     "passes": { name: (width, height, channels, bytes_float32), ... },
 *     "hdri": (hdri_w, hdri_h, 3, bytes_float32) or None,
 *   }
 */
PyObject *pass2path_capture_py(PyObject *self, PyObject *args);

/* Render a standard Cycles Combined linear float32 RGB beauty frame directly in-process.
 * Returns a Python tuple: (width, height, channels, bytes_float32).
 */
PyObject *pass2path_capture_cycles_py(PyObject *self, PyObject *args);

/* Persistent Cycles viewport session for fast camera-only Pass2Path viewport updates. */
PyObject *pass2path_vp_create_py(PyObject *self, PyObject *args);
PyObject *pass2path_vp_recalc_py(PyObject *self, PyObject *args);
PyObject *pass2path_vp_capture_py(PyObject *self, PyObject *args);
PyObject *pass2path_vp_destroy_py(PyObject *self, PyObject *args);

/* Non-blocking async Cycles & Pass2Path capture jobs for Compare UI. */
PyObject *pass2path_cycles_async_start_py(PyObject *self, PyObject *args);
PyObject *pass2path_passes_async_start_py(PyObject *self, PyObject *args);
PyObject *pass2path_async_status_py(PyObject *self, PyObject *args);
PyObject *pass2path_async_cancel_py(PyObject *self, PyObject *args);
PyObject *pass2path_async_collect_py(PyObject *self, PyObject *args);

CCL_NAMESPACE_END
