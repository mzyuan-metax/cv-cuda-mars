/*
 * SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#ifndef NVCV_DETAIL_FWD_CUDA_H
#define NVCV_DETAIL_FWD_CUDA_H

// Port note: under the cu-bridge compatibility headers the CUDA handle types
// are macro-mapped onto the hc stack types (CUstream -> HCstream,
// cudaArray_t -> hcArray_t, ...). Forward-declaring them as plain structs
// here would desynchronize from the mapped types used once the bridge
// headers are active, so pull in the real (bridge) driver types instead.
#include <driver_types.h>

#endif // NVCV_DETAIL_FWD_CUDA_H
