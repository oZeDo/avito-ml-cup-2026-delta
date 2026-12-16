"""Clean train-only position-bias modules registered in ``POS_BIASES``.

All ``PosBias`` modules are strictly separate from :class:`RankerModel` (never invoked
during ``eval()`` or ``Predictor``), execute strictly in FP32, store zero global mutable
state, and expose ``reg_loss()`` for :class:`CompositeLoss`.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from ..core.config import PosBiasConfig
from ..core.registry import POS_BIASES
from .layers import fp32_autocast_disabled

# Embedded Simpson-free monotone examination tables fitted on train rf==1 (de>=3).
# Guaranteed strictly monotone non-increasing: b[p+1] <= b[p] for all p in 0..299.
RF1_ANCHOR_GLOBAL_301: Tuple[float, ...] = (
    0.000000, -0.072016, -0.297786, -0.297786, -0.419721, -0.433146, -0.448707, -0.458309, -0.483723, -0.483723,
    -0.483723, -0.516218, -0.527574, -0.550287, -0.554465, -0.573887, -0.589834, -0.591845, -0.591845, -0.591845,
    -0.595955, -0.596138, -0.596138, -0.596138, -0.646598, -0.646598, -0.646598, -0.646598, -0.664510, -0.664510,
    -0.664510, -0.664510, -0.664510, -0.664510, -0.664510, -0.670169, -0.670169, -0.676863, -0.676863, -0.676863,
    -0.676863, -0.692790, -0.692790, -0.692790, -0.692790, -0.692790, -0.692790, -0.703307, -0.703307, -0.703808,
    -0.715250, -0.715250, -0.715250, -0.737047, -0.737047, -0.737047, -0.758505, -0.758505, -0.758505, -0.758505,
    -0.758505, -0.758505, -0.758505, -0.773465, -0.774693, -0.774693, -0.774693, -0.774693, -0.774693, -0.774693,
    -0.774693, -0.774693, -0.774693, -0.774693, -0.774693, -0.774693, -0.801346, -0.804387, -0.804387, -0.804387,
    -0.804387, -0.819258, -0.819258, -0.819258, -0.819258, -0.820889, -0.820889, -0.820889, -0.820889, -0.820889,
    -0.820889, -0.820889, -0.828074, -0.828074, -0.828074, -0.828074, -0.828074, -0.828074, -0.828074, -0.828074,
    -0.843448, -0.845023, -0.845023, -0.845023, -0.845023, -0.845023, -0.845023, -0.845023, -0.845023, -0.845023,
    -0.845023, -0.845023, -0.845023, -0.845023, -0.870153, -0.870153, -0.870153, -0.870153, -0.870153, -0.870153,
    -0.871845, -0.871845, -0.871845, -0.871845, -0.871845, -0.871845, -0.871845, -0.871845, -0.871845, -0.871845,
    -0.871845, -0.871845, -0.871845, -0.871845, -0.871845, -0.873458, -0.873458, -0.879735, -0.879735, -0.892452,
    -0.892452, -0.892452, -0.892452, -0.892452, -0.892452, -0.895214, -0.895214, -0.910531, -0.910531, -0.910531,
    -0.910531, -0.910531, -0.910531, -0.910531, -0.910531, -0.910531, -0.910531, -0.910531, -0.910531, -0.910531,
    -0.910531, -0.910531, -0.910531, -0.910531, -0.910531, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372,
    -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372,
    -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372, -0.915372,
    -0.915372, -0.915372, -0.915372, -0.919772, -0.919772, -0.919772, -0.919772, -0.919772, -0.919772, -0.919772,
    -0.919772, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339, -0.943339,
    -0.943339,
)

RF1_ANCHOR_M3_301: Tuple[Tuple[float, ...], ...] = (
    (
        0.000000, -0.083370, -0.324850, -0.324850, -0.449850, -0.452690, -0.487030, -0.499350, -0.522200, -0.522200,
        -0.542693, -0.558758, -0.570392, -0.587202, -0.609187, -0.623057, -0.628810, -0.634563, -0.638797, -0.641510,
        -0.644223, -0.646937, -0.649650, -0.657300, -0.664950, -0.672600, -0.680250, -0.687900, -0.687900, -0.687900,
        -0.687900, -0.687900, -0.687900, -0.687900, -0.687900, -0.690302, -0.695106, -0.699910, -0.704714, -0.709518,
        -0.714322, -0.719126, -0.723930, -0.728734, -0.733538, -0.736839, -0.738638, -0.740436, -0.742234, -0.744033,
        -0.745831, -0.747630, -0.749428, -0.751226, -0.753025, -0.754823, -0.756622, -0.758420, -0.761665, -0.764911,
        -0.768156, -0.771401, -0.774647, -0.777892, -0.781137, -0.784383, -0.787628, -0.790873, -0.794119, -0.797364,
        -0.800609, -0.803855, -0.807100, -0.807745, -0.808389, -0.809034, -0.809678, -0.810323, -0.810967, -0.811612,
        -0.812257, -0.812901, -0.813546, -0.814190, -0.814835, -0.815479, -0.816124, -0.816769, -0.817413, -0.818058,
        -0.819179, -0.820778, -0.822377, -0.823975, -0.825574, -0.827173, -0.828771, -0.830370, -0.831969, -0.833567,
        -0.835166, -0.836765, -0.838363, -0.839962, -0.841561, -0.843159, -0.844758, -0.846357, -0.847955, -0.849554,
        -0.851153, -0.852751, -0.854350, -0.855276, -0.856201, -0.857127, -0.858052, -0.858978, -0.859904, -0.860829,
        -0.861755, -0.862680, -0.863606, -0.864532, -0.865457, -0.866383, -0.867308, -0.868234, -0.869160, -0.870085,
        -0.871011, -0.871936, -0.872862, -0.873788, -0.874713, -0.875639, -0.876564, -0.877490, -0.878595, -0.879700,
        -0.880805, -0.881910, -0.883015, -0.884121, -0.885226, -0.886331, -0.887436, -0.888541, -0.889646, -0.890751,
        -0.891856, -0.892961, -0.894066, -0.895171, -0.896277, -0.897382, -0.898487, -0.899592, -0.900697, -0.901802,
        -0.902907, -0.904012, -0.905117, -0.906222, -0.907327, -0.908099, -0.908537, -0.908974, -0.909412, -0.909850,
        -0.910287, -0.910725, -0.911163, -0.911601, -0.912038, -0.912476, -0.912914, -0.913351, -0.913789, -0.914227,
        -0.914665, -0.915102, -0.915540, -0.915978, -0.916415, -0.916853, -0.917291, -0.917729, -0.918166, -0.918604,
        -0.919042, -0.919479, -0.919917, -0.920355, -0.920793, -0.921230, -0.921668, -0.922106, -0.922543, -0.922981,
        -0.923597, -0.924391, -0.925185, -0.925979, -0.926773, -0.927567, -0.928361, -0.929155, -0.929949, -0.930743,
        -0.931537, -0.932331, -0.933125, -0.933919, -0.934713, -0.935507, -0.936301, -0.937095, -0.937889, -0.938683,
        -0.939477, -0.940271, -0.941065, -0.941859, -0.942653, -0.943447, -0.944241, -0.945035, -0.945829, -0.946623,
        -0.947417, -0.948211, -0.949005, -0.949799, -0.950593, -0.951387, -0.952181, -0.952975, -0.953769, -0.954563,
        -0.955133, -0.955479, -0.955825, -0.956172, -0.956518, -0.956864, -0.957210, -0.957556, -0.957902, -0.958249,
        -0.958595, -0.958941, -0.959287, -0.959633, -0.959980, -0.960326, -0.960672, -0.961018, -0.961364, -0.961710,
        -0.962057, -0.962403, -0.962749, -0.963095, -0.963441, -0.963787, -0.964134, -0.964480, -0.964826, -0.965172,
        -0.965518, -0.965864, -0.966211, -0.966557, -0.966903, -0.967249, -0.967595, -0.967941, -0.968288, -0.968634,
        -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980,
        -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980, -0.968980,
        -0.968980,
    ),
    (
        0.000000, -0.036300, -0.267790, -0.267790, -0.393530, -0.404330, -0.404330, -0.438980, -0.444690, -0.444690,
        -0.444690, -0.456222, -0.479287, -0.500108, -0.518683, -0.530850, -0.536610, -0.542370, -0.547040, -0.550620,
        -0.554200, -0.557780, -0.561360, -0.571918, -0.582476, -0.593034, -0.603592, -0.614150, -0.616258, -0.618366,
        -0.620474, -0.622582, -0.624690, -0.626798, -0.628906, -0.631665, -0.635075, -0.638485, -0.641895, -0.645305,
        -0.648715, -0.652125, -0.655535, -0.658945, -0.662355, -0.665982, -0.669826, -0.673670, -0.677514, -0.681358,
        -0.685202, -0.689046, -0.692890, -0.696734, -0.700578, -0.704422, -0.708266, -0.712110, -0.714282, -0.716454,
        -0.718626, -0.720798, -0.722970, -0.725142, -0.727314, -0.729486, -0.731658, -0.733830, -0.736002, -0.738174,
        -0.740346, -0.742518, -0.744690, -0.747441, -0.750192, -0.752943, -0.755693, -0.758444, -0.761195, -0.763946,
        -0.766697, -0.769448, -0.772199, -0.774949, -0.777700, -0.780451, -0.783202, -0.785953, -0.788704, -0.791455,
        -0.793085, -0.793596, -0.794107, -0.794617, -0.795128, -0.795639, -0.796149, -0.796660, -0.797171, -0.797681,
        -0.798192, -0.798703, -0.799213, -0.799724, -0.800235, -0.800745, -0.801256, -0.801767, -0.802277, -0.802788,
        -0.803299, -0.803809, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320,
        -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320,
        -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.804320, -0.809036, -0.813753,
        -0.818469, -0.823185, -0.827902, -0.832618, -0.837335, -0.842051, -0.846767, -0.851484, -0.856200, -0.860916,
        -0.865633, -0.870349, -0.875065, -0.879782, -0.884498, -0.889215, -0.893931, -0.898647, -0.903364, -0.908080,
        -0.912796, -0.917513, -0.922229, -0.926945, -0.931662, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020,
        -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020,
        -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020,
        -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020, -0.934020,
        -0.934277, -0.934792, -0.935307, -0.935822, -0.936336, -0.936851, -0.937366, -0.937881, -0.938395, -0.938910,
        -0.939425, -0.939940, -0.940454, -0.940969, -0.941484, -0.941999, -0.942513, -0.943028, -0.943543, -0.944058,
        -0.944572, -0.945087, -0.945602, -0.946117, -0.946631, -0.947146, -0.947661, -0.948176, -0.948690, -0.949205,
        -0.949720, -0.950235, -0.950749, -0.951264, -0.951779, -0.952294, -0.952808, -0.953323, -0.953838, -0.954353,
        -0.954783, -0.955129, -0.955475, -0.955821, -0.956167, -0.956513, -0.956859, -0.957204, -0.957550, -0.957896,
        -0.958242, -0.958588, -0.958934, -0.959280, -0.959626, -0.959972, -0.960318, -0.960664, -0.961010, -0.961356,
        -0.961701, -0.962047, -0.962393, -0.962739, -0.963085, -0.963431, -0.963777, -0.964123, -0.964469, -0.964815,
        -0.965161, -0.965507, -0.965853, -0.966199, -0.966544, -0.966890, -0.967236, -0.967582, -0.967928, -0.968274,
        -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620,
        -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620, -0.968620,
        -0.968620,
    ),
    (
        0.000000, -0.078040, -0.251690, -0.251690, -0.379520, -0.379520, -0.390790, -0.390790, -0.433190, -0.433190,
        -0.433190, -0.445292, -0.469498, -0.481600, -0.481600, -0.490468, -0.508205, -0.525942, -0.537237, -0.542090,
        -0.546943, -0.551797, -0.556650, -0.568268, -0.579886, -0.591504, -0.603122, -0.614740, -0.614740, -0.614740,
        -0.614740, -0.614740, -0.614740, -0.614740, -0.614740, -0.614775, -0.614843, -0.614912, -0.614981, -0.615050,
        -0.615120, -0.615189, -0.615258, -0.615326, -0.615395, -0.618408, -0.624363, -0.630318, -0.636273, -0.642228,
        -0.648184, -0.654139, -0.660094, -0.666049, -0.672004, -0.677960, -0.683915, -0.689870, -0.691631, -0.693393,
        -0.695154, -0.696915, -0.698677, -0.700438, -0.702199, -0.703961, -0.705722, -0.707483, -0.709245, -0.711006,
        -0.712767, -0.714529, -0.716290, -0.718077, -0.719865, -0.721652, -0.723440, -0.725227, -0.727015, -0.728802,
        -0.730589, -0.732377, -0.734164, -0.735952, -0.737739, -0.739527, -0.741314, -0.743101, -0.744889, -0.746676,
        -0.748718, -0.751013, -0.753309, -0.755604, -0.757900, -0.760196, -0.762491, -0.764787, -0.767082, -0.769378,
        -0.771673, -0.773969, -0.776264, -0.778560, -0.780856, -0.783151, -0.785447, -0.787742, -0.790038, -0.792333,
        -0.794629, -0.796924, -0.799220, -0.800247, -0.801274, -0.802302, -0.803329, -0.804356, -0.805383, -0.806410,
        -0.807438, -0.808465, -0.809492, -0.810519, -0.811546, -0.812574, -0.813601, -0.814628, -0.815655, -0.816682,
        -0.817710, -0.818737, -0.819764, -0.820791, -0.821818, -0.822846, -0.823873, -0.824900, -0.825786, -0.826672,
        -0.827557, -0.828443, -0.829329, -0.830215, -0.831101, -0.831987, -0.832872, -0.833758, -0.834644, -0.835530,
        -0.836416, -0.837301, -0.838187, -0.839073, -0.839959, -0.840845, -0.841731, -0.842616, -0.843502, -0.844388,
        -0.845274, -0.846160, -0.847045, -0.847931, -0.848817, -0.849482, -0.849926, -0.850369, -0.850813, -0.851257,
        -0.851700, -0.852144, -0.852588, -0.853032, -0.853475, -0.853919, -0.854363, -0.854806, -0.855250, -0.855694,
        -0.856138, -0.856581, -0.857025, -0.857469, -0.857912, -0.858356, -0.858800, -0.859244, -0.859687, -0.860131,
        -0.860575, -0.861018, -0.861462, -0.861906, -0.862350, -0.862793, -0.863237, -0.863681, -0.864124, -0.864568,
        -0.865188, -0.865984, -0.866780, -0.867576, -0.868372, -0.869168, -0.869964, -0.870760, -0.871556, -0.872352,
        -0.873148, -0.873944, -0.874740, -0.875536, -0.876332, -0.877128, -0.877924, -0.878720, -0.879516, -0.880312,
        -0.881108, -0.881904, -0.882700, -0.883496, -0.884292, -0.885088, -0.885884, -0.886680, -0.887476, -0.888272,
        -0.889068, -0.889864, -0.890660, -0.891456, -0.892252, -0.893048, -0.893844, -0.894640, -0.895436, -0.896232,
        -0.896807, -0.897160, -0.897513, -0.897867, -0.898220, -0.898573, -0.898927, -0.899280, -0.899633, -0.899987,
        -0.900340, -0.900693, -0.901047, -0.901400, -0.901753, -0.902107, -0.902460, -0.902813, -0.903167, -0.903520,
        -0.903873, -0.904227, -0.904580, -0.904933, -0.905287, -0.905640, -0.905993, -0.906347, -0.906700, -0.907053,
        -0.907407, -0.907760, -0.908113, -0.908467, -0.908820, -0.909173, -0.909527, -0.909880, -0.910233, -0.910587,
        -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940,
        -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940, -0.910940,
        -0.910940,
    ),
)

RF1_M3_LOGM_KNOTS: Tuple[float, float, float] = (
    math.log1p(30.0),
    math.log1p(95.0),
    math.log1p(195.0),
)


def fit_pava_monotone_anchor(
    pos: np.ndarray,
    y: np.ndarray,
    rf: Optional[np.ndarray] = None,
    *,
    max_pos: int = 300,
    prior_strength: float = 1e-3,
) -> np.ndarray:
    """Fit a strictly non-increasing log-examination curve ``b[0..max_pos]`` via weighted PAVA.

    Guarantees ``b[0] == 0.0`` and ``b[p + 1] <= b[p]`` for all ``p in 0..max_pos - 1``.
    When ``rf`` is supplied, fits strictly on randomized (``rf != 0``) observations.
    """
    pos_arr = np.asarray(pos, dtype=np.int64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if pos_arr.shape != y_arr.shape:
        raise ValueError(f"pos shape {pos_arr.shape} != y shape {y_arr.shape}")

    if rf is not None:
        rf_arr = np.asarray(rf).ravel().astype(bool)
        if rf_arr.shape != pos_arr.shape:
            raise ValueError(f"rf shape {rf_arr.shape} != pos shape {pos_arr.shape}")
        mask = rf_arr & (pos_arr >= 0) & np.isfinite(y_arr)
    else:
        mask = (pos_arr >= 0) & np.isfinite(y_arr)

    n_bins = int(max_pos) + 1
    if not mask.any():
        base = np.asarray(RF1_ANCHOR_GLOBAL_301, dtype=np.float32)
        if len(base) >= n_bins:
            return base[:n_bins].copy()
        return np.pad(base, (0, n_bins - len(base)), mode="edge").astype(np.float32)

    p_sel = np.clip(pos_arr[mask], 0, int(max_pos))
    y_sel = np.clip(y_arr[mask], 0.0, 1.0)
    shows = np.bincount(p_sel, minlength=n_bins).astype(np.float64)
    clicks = np.bincount(p_sel, weights=y_sel, minlength=n_bins).astype(np.float64)

    base_rate = float(np.clip(clicks.sum() / max(shows.sum(), 1.0), 1e-5, 1.0 - 1e-5))
    active = np.flatnonzero(shows > 0.0)

    # Weighted Pool-Adjacent-Violators for non-increasing rates: rate[i+1] <= rate[i].
    # Each block is [sum_clicks, sum_shows, list_of_indices].
    blocks: list[list[Any]] = []
    for idx in active:
        c_val = float(clicks[idx]) + prior_strength * base_rate
        w_val = float(shows[idx]) + prior_strength
        blocks.append([c_val, w_val, [int(idx)]])
        while len(blocks) >= 2:
            prev_rate = blocks[-2][0] / blocks[-2][1]
            curr_rate = blocks[-1][0] / blocks[-1][1]
            if prev_rate < curr_rate:
                b_last = blocks.pop()
                blocks[-1][0] += b_last[0]
                blocks[-1][1] += b_last[1]
                blocks[-1][2].extend(b_last[2])
            else:
                break

    rates = np.full(n_bins, np.nan, dtype=np.float64)
    for c_sum, w_sum, idxs in blocks:
        r = max(c_sum / max(w_sum, 1e-12), 1e-9)
        for idx in idxs:
            rates[idx] = r

    # Fill unobserved positions preserving strict non-increasing monotonicity.
    first_obs = int(active[0])
    rates[:first_obs] = rates[first_obs]
    for p in range(first_obs + 1, n_bins):
        if np.isnan(rates[p]):
            rates[p] = rates[p - 1]

    log_e = np.log(np.maximum(rates, 1e-9))
    log_e = log_e - log_e[0]
    log_e = np.clip(log_e, -10.0, 0.0)
    log_e = np.minimum.accumulate(log_e)
    log_e[0] = 0.0
    return log_e.astype(np.float32)


def _lookup_monotone_anchor(
    anchor_global: Tensor,
    anchor_m3: Optional[Tensor],
    anchor_m_cond: bool,
    pos_i: Tensor,
    cm: Tensor,
) -> Tensor:
    if (not anchor_m_cond) or anchor_m3 is None:
        return anchor_global[pos_i]
    k0, k1, k2 = RF1_M3_LOGM_KNOTS
    logM = torch.log1p(cm.sum(dim=1, keepdim=True).float()).clamp(min=k0, max=k2)
    w0 = ((k1 - logM) / max(k1 - k0, 1e-6)).clamp(0.0, 1.0)
    w2 = ((logM - k1) / max(k2 - k1, 1e-6)).clamp(0.0, 1.0)
    w1 = (1.0 - w0 - w2).clamp(0.0, 1.0)
    return w0 * anchor_m3[0][pos_i] + w1 * anchor_m3[1][pos_i] + w2 * anchor_m3[2][pos_i]


class BasePosBias(nn.Module):
    """Abstract base class for train-only position bias modules."""

    def __init__(self, cfg: PosBiasConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = int(cfg.mode)
        self._last_reg_per_feed: Optional[Tensor] = None

    def reg_loss(self, per_feed: bool = False) -> Tensor:
        """Return FP32 regularization loss (scalar by default, or ``[B]`` if ``per_feed=True``)."""
        reg = self._last_reg_per_feed
        if reg is None:
            try:
                dev = next(self.parameters()).device
            except StopIteration:
                try:
                    dev = next(self.buffers()).device
                except StopIteration:
                    dev = torch.device("cpu")
            return torch.zeros((), dtype=torch.float32, device=dev)
        return reg.float() if per_feed else reg.float().mean()

    def __deepcopy__(self, memo: dict) -> "BasePosBias":
        saved = self._last_reg_per_feed
        self._last_reg_per_feed = None
        try:
            cls = self.__class__
            dup = cls.__new__(cls)
            memo[id(self)] = dup
            for k, v in self.__dict__.items():
                setattr(dup, k, copy.deepcopy(v, memo))
            dup._last_reg_per_feed = None
            return dup
        finally:
            self._last_reg_per_feed = saved

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        raise NotImplementedError


@POS_BIASES.register("none", overwrite=True)
class NonePosBias(BasePosBias):
    """Zero position bias (disabled)."""

    def __init__(self, cfg: PosBiasConfig, **kwargs: Any) -> None:
        super().__init__(cfg)

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        self._last_reg_per_feed = None
        cm = batch["cm"]
        return torch.zeros(cm.shape, dtype=torch.float32, device=cm.device)


@POS_BIASES.register("emb", overwrite=True)
class EmbPosBias(BasePosBias):
    """Discrete position embedding bias (``mode=1`` adds ``last`` bias; ``mode=2`` pos only)."""

    def __init__(self, cfg: PosBiasConfig, **kwargs: Any) -> None:
        super().__init__(cfg)
        self.pos_bias = nn.Embedding(301, 1)
        nn.init.zeros_(self.pos_bias.weight)
        self.last_bias = nn.Embedding(2, 1) if self.mode == 1 else None
        if self.last_bias is not None:
            nn.init.zeros_(self.last_bias.weight)

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        self._last_reg_per_feed = None
        cm = batch["cm"].bool()
        if self.mode == 0 or ("pos" not in batch):
            return torch.zeros(cm.shape, dtype=torch.float32, device=cm.device)
        with fp32_autocast_disabled(cm):
            pos_i = batch["pos"].long().clamp(0, 300)
            out = self.pos_bias(pos_i).squeeze(-1).float()
            if self.last_bias is not None and "last" in batch:
                out = out + self.last_bias(batch["last"].long().clamp(0, 1)).squeeze(-1).float()
            return out * cm.float()


@POS_BIASES.register("mlp", overwrite=True)
class MLPPosBias(BasePosBias):
    """Smooth ``MLP(log1p(pos) / 5.7)`` position bias."""

    def __init__(self, cfg: PosBiasConfig, **kwargs: Any) -> None:
        super().__init__(cfg)
        self.mlp = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        self._last_reg_per_feed = None
        cm = batch["cm"].bool()
        if self.mode == 0 or ("pos" not in batch):
            return torch.zeros(cm.shape, dtype=torch.float32, device=cm.device)
        with fp32_autocast_disabled(cm):
            x = (torch.log1p(batch["pos"].float().clamp(min=0.0)) / 5.7)[..., None]
            h = torch.tanh(nn.functional.linear(x, self.mlp[0].weight.float(), self.mlp[0].bias.float()))
            out = nn.functional.linear(h, self.mlp[2].weight.float(), self.mlp[2].bias.float()).squeeze(-1)
            return out * cm.float()


def _prepare_anchor_tensors(
    anchor_table: Optional[np.ndarray],
) -> Tuple[Tensor, Optional[Tensor]]:
    if anchor_table is None:
        return (
            torch.tensor(RF1_ANCHOR_GLOBAL_301, dtype=torch.float32),
            torch.tensor(RF1_ANCHOR_M3_301, dtype=torch.float32),
        )
    arr = np.asarray(anchor_table, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.minimum.accumulate(arr)
        return torch.tensor(arr, dtype=torch.float32), None
    if arr.ndim == 2 and arr.shape[0] == 3:
        arr = np.minimum.accumulate(arr, axis=1)
        g = np.minimum.accumulate(arr.mean(axis=0))
        return torch.tensor(g, dtype=torch.float32), torch.tensor(arr, dtype=torch.float32)
    raise ValueError(f"anchor_table must have shape (P,) or (3, P), got {arr.shape}")


@POS_BIASES.register("anchored_monotone", overwrite=True)
class AnchoredMonotonePosBias(BasePosBias):
    """Frozen strictly monotone ``log e_true(pos | M)`` examination anchor (``b[p+1] <= b[p]``)."""

    def __init__(
        self,
        cfg: PosBiasConfig,
        anchor_table: Optional[np.ndarray] = None,
        mask_de01_pen: float = -3.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(cfg)
        self.anchor_m_cond = bool(cfg.anchor_m_cond)
        self.mask_de01_pen = float(mask_de01_pen)
        g_t, m3_t = _prepare_anchor_tensors(anchor_table)
        self.register_buffer("anchor_global", g_t)
        if m3_t is not None:
            self.register_buffer("anchor_m3", m3_t)
        else:
            self.anchor_m3 = None
        self.max_pos = int(g_t.shape[0]) - 1

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        self._last_reg_per_feed = None
        cm = batch["cm"].bool()
        if self.mode == 0 or ("pos" not in batch):
            return torch.zeros(cm.shape, dtype=torch.float32, device=cm.device)
        with fp32_autocast_disabled(cm):
            cmf = cm.float()
            pos_raw = batch["pos"]
            pos_i = pos_raw.long().clamp(0, self.max_pos)
            pos_f = pos_raw.float().clamp(min=0.0) * cmf
            mx = pos_f.masked_fill(~cm, -1.0).max(dim=1, keepdim=True).values.clamp(min=0.0)
            de = (mx - pos_f).clamp(min=0.0) * cmf

            out = _lookup_monotone_anchor(self.anchor_global, self.anchor_m3, self.anchor_m_cond, pos_i, cm)
            m_lt30_buf = (mx <= 29.5) & (de < 1.5) & cm
            out = out + m_lt30_buf.float() * self.mask_de01_pen
            return out * cmf


class _PosBiasV5Tower(nn.Module):
    """25-feature ordered position & stopping-boundary tower."""

    N_FEAT: int = 25

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.lin = nn.Linear(self.N_FEAT, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)
        self.mlp = nn.Sequential(nn.Linear(self.N_FEAT, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    @staticmethod
    def build_features(pos_raw: Tensor, cm: Tensor) -> Tuple[Tensor, dict]:
        cmf = cm.float()
        B, M = cm.shape
        pos_f = pos_raw.float().clamp(min=0.0) * cmf
        mx = pos_f.masked_fill(~cm, -1.0).max(dim=1, keepdim=True).values.clamp(min=0.0)
        mx_e = mx.expand(B, M)
        de = (mx_e - pos_f).clamp(min=0.0) * cmf
        lp = (torch.log1p(pos_f) / 5.7) * cmf
        lmp = (torch.log1p(mx_e) / 5.7) * cmf
        lde = (torch.log1p(de) / 5.7) * cmf

        r_lt30 = (mx_e <= 29.5).float() * cmf
        r_eq30 = ((mx_e > 29.5) & (mx_e < 30.5)).float() * cmf
        r_gt30 = (mx_e >= 30.5).float() * cmf

        d0 = (de < 0.5).float() * cmf
        d1 = ((de >= 0.5) & (de < 1.5)).float() * cmf
        d2 = ((de >= 1.5) & (de < 2.5)).float() * cmf
        d3 = ((de >= 2.5) & (de < 3.5)).float() * cmf

        p0 = (pos_f < 0.5).float() * cmf
        p1 = ((pos_f >= 0.5) & (pos_f < 1.5)).float() * cmf
        p2 = ((pos_f >= 1.5) & (pos_f < 2.5)).float() * cmf
        odd = (pos_raw.long().clamp(min=0) & 1).float() * cmf

        feats = torch.stack(
            [
                r_lt30 * d0, r_lt30 * d1, r_lt30 * d2, r_lt30 * d3,
                r_eq30 * d0, r_eq30 * d1, r_eq30 * d2, r_eq30 * d3,
                r_gt30 * d0, r_gt30 * d1, r_gt30 * d2, r_gt30 * d3,
                r_lt30, r_eq30, r_gt30,
                p0, p1, p2, odd,
                odd * d1, odd * d2,
                lp, lmp, lp * lmp, lde,
            ],
            dim=-1,
        )
        aux = dict(
            pos_f=pos_f,
            mx_e=mx_e,
            de=de,
            lp=lp,
            lmp=lmp,
            lde=lde,
            r_lt30=r_lt30,
            r_eq30=r_eq30,
            r_gt30=r_gt30,
            d0=d0,
            d2=d2,
            odd=odd,
        )
        return feats, aux

    def forward(self, feats: Tensor) -> Tensor:
        return (self.lin(feats) + self.mlp(feats)).squeeze(-1)


@POS_BIASES.register("hybrid_v15", overwrite=True)
class HybridV15PosBias(BasePosBias):
    """PosBias v1.5 Hybrid: rich ordered bias + optional ``g_conf`` on ``rf==0``, frozen monotone anchor on ``rf==1``."""

    def __init__(
        self,
        cfg: PosBiasConfig,
        anchor_table: Optional[np.ndarray] = None,
        h_dim: int = 256,
        conf_h_proj: int = 32,
        conf_hidden: int = 64,
        conf_drop: float = 0.10,
        conf_clip: float = 4.0,
        mask_de01_pen: float = -3.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(cfg)
        self.h_dim = int(h_dim)
        self.conf_g = bool(cfg.conf_g)
        self.conf_detach_h = bool(cfg.conf_detach_h)
        self.conf_reg = float(cfg.conf_reg)
        self.anchor_m_cond = bool(cfg.anchor_m_cond)
        self.conf_h_proj = int(conf_h_proj)
        self.conf_hidden = int(conf_hidden)
        self.conf_drop = float(conf_drop)
        self.conf_clip = float(conf_clip)
        self.mask_de01_pen = float(mask_de01_pen)

        g_t, m3_t = _prepare_anchor_tensors(anchor_table)
        self.register_buffer("anchor_global", g_t)
        if m3_t is not None:
            self.register_buffer("anchor_m3", m3_t)
        else:
            self.anchor_m3 = None
        self.max_pos = int(g_t.shape[0]) - 1

        if self.mode == 0:
            self.v5_o = None
            self.cat_o = None
            self.h_proj = None
            self.g_conf = None
            return

        self.v5_o = _PosBiasV5Tower(hidden=32)
        self.cat_o = nn.Embedding(64, 3)
        nn.init.zeros_(self.cat_o.weight)

        if self.conf_g:
            self.h_proj = nn.Linear(self.h_dim, self.conf_h_proj, bias=False)
            nn.init.normal_(self.h_proj.weight, mean=0.0, std=1.0 / math.sqrt(max(self.h_dim, 1)))
            d_conf_in = self.conf_h_proj + 28
            self.g_conf = nn.Sequential(
                nn.LayerNorm(d_conf_in),
                nn.Linear(d_conf_in, self.conf_hidden),
                nn.GELU(),
                nn.Dropout(self.conf_drop),
                nn.Linear(self.conf_hidden, 1),
            )
            nn.init.zeros_(self.g_conf[4].weight)
            nn.init.zeros_(self.g_conf[4].bias)
        else:
            self.h_proj = None
            self.g_conf = None

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        self._last_reg_per_feed = None
        cm = batch["cm"].bool()
        if self.mode == 0 or ("pos" not in batch) or self.v5_o is None:
            return torch.zeros(cm.shape, dtype=torch.float32, device=cm.device)

        if h_cand is None:
            h_cand = batch.get("h_cand")

        B, M = cm.shape
        dev = cm.device
        cmf = cm.float()
        rf = batch["rf"].bool() if "rf" in batch else torch.zeros((B,), dtype=torch.bool, device=dev)

        with fp32_autocast_disabled(cm):
            v5_x, aux = _PosBiasV5Tower.build_features(batch["pos"], cm)

            # 1. Ordered feeds (rf == 0): PosBiasV5_O + cat_o + optional g_conf
            if (~rf).any():
                ord_mask = (~rf)[:, None] & cm
                ord_f = ord_mask.float()
                bo = self.v5_o(v5_x)
                if self.cat_o is not None and "cc" in batch:
                    co = self.cat_o(batch["cc"].long().clamp(0, 63)).float()
                    bo = bo + co[..., 0] * aux["lp"] + co[..., 1] * aux["d0"] + co[..., 2] * aux["d2"]

                if self.conf_g and self.h_proj is not None and self.g_conf is not None:
                    m_cnt = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
                    logM = (torch.log1p(m_cnt) / 5.7).expand(B, M) * cmf
                    if h_cand is not None and h_cand.shape[:2] == (B, M) and h_cand.shape[-1] == self.h_dim:
                        hc = h_cand.detach().float() if self.conf_detach_h else h_cand.float()
                        hc = torch.nan_to_num(hc, nan=0.0, posinf=0.0, neginf=0.0) * ord_f[..., None]
                        hp = self.h_proj(hc)
                    else:
                        hp = torch.zeros((B, M, self.conf_h_proj), dtype=torch.float32, device=dev)

                    if "f" in batch:
                        f_raw = torch.nan_to_num(batch["f"].float(), nan=0.0, posinf=0.0, neginf=0.0) * cmf[..., None]
                    else:
                        f_raw = torch.zeros((B, M, 5), dtype=torch.float32, device=dev)
                    f_mu = f_raw.sum(dim=1, keepdim=True) / m_cnt[..., None]
                    f_cen = (f_raw - f_mu) * cmf[..., None]
                    f_xlp = f_raw * aux["lp"][..., None]

                    pos_ctx = torch.stack(
                        [
                            aux["lp"],
                            aux["lmp"],
                            aux["lp"] * aux["lmp"],
                            logM,
                            aux["lde"],
                            aux["d0"],
                            aux["d2"],
                            aux["r_lt30"],
                            aux["r_eq30"],
                            aux["r_gt30"],
                            (aux["pos_f"] < 5.0).float() * cmf,
                            (aux["pos_f"] < 20.0).float() * cmf,
                            aux["odd"],
                        ],
                        dim=-1,
                    )
                    cin = torch.cat([hp, f_raw, f_cen, f_xlp, pos_ctx], dim=-1) * cmf[..., None]
                    gc = self.g_conf(cin).squeeze(-1)
                    if self.conf_clip > 0.0:
                        gc = gc.clamp(-self.conf_clip, self.conf_clip)
                    gc = gc * ord_f
                    bo = (bo + gc) * ord_f

                    if self.training and self.conf_reg > 0.0:
                        reg_pf = self.conf_reg * ((gc * gc) * cmf).sum(dim=1) / m_cnt.squeeze(1)
                        self._last_reg_per_feed = reg_pf * (~rf).float()
                else:
                    bo = bo * ord_f
            else:
                bo = torch.zeros((B, M), dtype=torch.float32, device=dev)

            # 2. Randomized feeds (rf == 1): frozen strictly monotone anchor + mask_de01
            if rf.any():
                pos_i = batch["pos"].long().clamp(0, self.max_pos)
                mx = aux["mx_e"]
                de = aux["de"]
                br = _lookup_monotone_anchor(self.anchor_global, self.anchor_m3, self.anchor_m_cond, pos_i, cm)
                m_lt30_buf = (mx <= 29.5) & (de < 1.5) & cm
                br = (br + m_lt30_buf.float() * self.mask_de01_pen) * (rf[:, None] & cm).float()
            else:
                br = torch.zeros((B, M), dtype=torch.float32, device=dev)

            return torch.where(rf[:, None], br, bo) * cmf


def build_pos_bias(
    cfg: PosBiasConfig,
    anchor_table: Optional[np.ndarray] = None,
    *,
    h_dim: int = 256,
) -> BasePosBias:
    """Instantiate a registered train-only position bias module from ``PosBiasConfig``."""
    return POS_BIASES.create(cfg.kind, cfg=cfg, anchor_table=anchor_table, h_dim=h_dim)


__all__ = [
    "RF1_ANCHOR_GLOBAL_301",
    "RF1_ANCHOR_M3_301",
    "RF1_M3_LOGM_KNOTS",
    "fit_pava_monotone_anchor",
    "BasePosBias",
    "NonePosBias",
    "EmbPosBias",
    "MLPPosBias",
    "AnchoredMonotonePosBias",
    "HybridV15PosBias",
    "build_pos_bias",
]
