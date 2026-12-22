/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Port note: CUDA image-processing kernels commonly compute linear thread
// coordinates with component-wise arithmetic on the built-in launch
// coordinates, e.g. `blockIdx * blockDim + threadIdx`. On CUDA this works
// because dim3 provides component-wise operator* / operator+. Under the
// cu-bridge/htcc toolchain the built-in coordinate variables are distinct
// struct types offering .x/.y/.z access and conversion to dim3/uint3, but
// neither they nor dim3 itself define component-wise arithmetic. This header
// restores the CUDA semantics with template operators that match any pair of
// coordinate-like operands and yield dim3 (the same intermediate type the
// CUDA operators produce, so downstream DropCast/StaticCast chains behave
// identically). The header is force-included into CUDA compilations and is
// inert on toolchains that are not cu-bridge/clang-based.

#ifndef NVCV_PORT_HTCC_COORD_COMPAT_H
#define NVCV_PORT_HTCC_COORD_COMPAT_H

#if defined(__CUDACC__) && defined(__clang__)

#include <type_traits>

namespace nvcv_port_detail
{

// A coordinate-like type exposes .x/.y/.z and converts to dim3.
template<typename T, typename = void>
struct IsCoordLike : std::false_type
{
};

template<typename T>
struct IsCoordLike<
    T,
    std::void_t<decltype(std::declval<const T &>().x),
                decltype(std::declval<const T &>().y),
                decltype(std::declval<const T &>().z),
                std::enable_if_t<std::is_convertible<const T &, dim3>::value, int>>> : std::true_type
{
};

template<typename T>
constexpr bool IsCoordLikeV = IsCoordLike<T>::value;

} // namespace nvcv_port_detail

// The operators carry the raw device attribute (the __device__ macro is not
// defined yet at force-include time); the dim3 constructors they call are
// __host__ __device__, and the built-in .x/.y/.z getters are device-side.
#define NVCV_PORT_COORD_BIN_OP(OPERATOR)                                                     \
    template<typename A, typename B,                                                         \
             typename = std::enable_if_t<nvcv_port_detail::IsCoordLikeV<A> &&                \
                                         nvcv_port_detail::IsCoordLikeV<B>>>                 \
    inline __attribute__((device)) dim3 operator OPERATOR(const A &a, const B &b)            \
    {                                                                                        \
        return dim3(a.x OPERATOR b.x, a.y OPERATOR b.y, a.z OPERATOR b.z);                  \
    }

NVCV_PORT_COORD_BIN_OP(*)
NVCV_PORT_COORD_BIN_OP(+)
NVCV_PORT_COORD_BIN_OP(-)

#undef NVCV_PORT_COORD_BIN_OP

namespace nvcv_port_detail
{

// Device-callable replacement for std::declval in unevaluated contexts.
// std::declval is host-only by default, and __device__-only functions that
// mention it inside decltype are rejected by the cu-bridge/htcc frontend;
// this helper carries both execution spaces and is declaration-only (it is
// never called, only named inside unevaluated operands).
template<typename T>
struct PortDeclval
{
    __attribute__((host)) __attribute__((device)) static T&& get() noexcept;
};

} // namespace nvcv_port_detail

#endif // defined(__CUDACC__) && defined(__clang__)

#endif // NVCV_PORT_HTCC_COORD_COMPAT_H
