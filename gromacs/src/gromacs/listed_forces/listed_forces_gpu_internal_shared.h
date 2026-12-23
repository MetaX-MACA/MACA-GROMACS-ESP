/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2022- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 *
 * \brief Implements generic GPU bonded functionality
 *
 * \author Andrey Alekseenko <al42and@gmail.com>
 * \author Jon Vincent <jvincent@nvidia.com>
 * \author Magnus Lundborg <lundborg.magnus@gmail.com>
 * \author Berk Hess <hess@kth.se>
 * \author Szilárd Páll <pall.szilard@gmail.com>
 * \author Alan Gray <alang@nvidia.com>
 * \author Mark Abraham <mark.j.abraham@gmail.com>
 *
 * \ingroup module_listed_forces
 */
#ifndef GMX_LISTED_FORCES_LISTED_FORCES_GPU_INTERNAL_SHARED_H
#define GMX_LISTED_FORCES_LISTED_FORCES_GPU_INTERNAL_SHARED_H

#include "config.h"

#include "gromacs/pbcutil/ishift.h"

#if GMX_GPU_CUDA
#    include "gromacs/gpu_utils/cuda_kernel_utils.cuh"
#    include "gromacs/pbcutil/pbc_aiuc_cuda.cuh"
#elif GMX_GPU_SYCL
#    include "gromacs/gpu_utils/sycl_kernel_utils.h"
#    include "gromacs/gpu_utils/vectype_ops_sycl.h"
#    include "gromacs/pbcutil/pbc_aiuc_sycl.h"
#elif GMX_GPU_HIP
#    include "gromacs/gpu_utils/hip_kernel_utils.h"
#    include "gromacs/gpu_utils/vectype_ops_hip.h"
#    include "gromacs/pbcutil/pbc_aiuc_hip.h"
#else
#    error Building GPU bonded for unsupported backend
#endif
#include "gromacs/gpu_utils/gputraits.h"
#include "gromacs/listed_forces/listed_forces_gpu.h"
#include "gromacs/math/units.h"

#include "listed_forces_gpu_impl.h"

#ifndef DOXYGEN

namespace gmx
{

static constexpr float c_deg2RadF = gmx::c_deg2Rad;
constexpr float        c_Pi       = M_PI;

/* Some SYCL targets have troubles optimizing the dynamic array
 * member access despite the fact that all the loops are unrolled.
 *
 * See https://developer.nvidia.com/blog/fast-dynamic-indexing-private-arrays-cuda/
 * for a details on why dynamic access is problematic.
 *
 * This seems to affect:
 * - hipSYCL 0.9.4 + Clang 14-15 for AMD (but not NVIDIA),
 * - IntelLLVM 2023-02 for NVIDIA and Arc (but to a much lesser extent PVC).
 *
 * This wrapper avoid dynamic accesses into the array, replacing them
 * with a `switch` instead.
 *
 * Based on the optimization by AMD/StreamHPC for their HIP port.
 */
template<typename T>
struct FTypeArray
{
    static_assert(gmx::numFTypesOnGpu == 14,
                  "Please update the member initializer list and the switch below");
    constexpr FTypeArray(const T in[gmx::numFTypesOnGpu]) :
        data{ in[0], in[1], in[2], in[3],  in[4],  in[5],  in[6],
              in[7], in[8], in[9], in[10], in[11], in[12], in[13] }
    {
    }
    GMX_DEVICE_FUNC_ATTRIBUTE constexpr T operator[](int idx) const
    {
        switch (idx)
        {
            case 0: return data[0];
            case 1: return data[1];
            case 2: return data[2];
            case 3: return data[3];
            case 4: return data[4];
            case 5: return data[5];
            case 6: return data[6];
            case 7: return data[7];
            case 8: return data[8];
            case 9: return data[9];
            case 10: return data[10];
            case 11: return data[11];
            case 12: return data[12];
            default: return data[13];
        }
    }
    T data[gmx::numFTypesOnGpu];
};

/* Harmonic */
template<bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void harmonic_gpu(const float             kA,
                                                          const float             xA,
                                                          const float             x,
                                                          DevicePrivatePtr<float> V,
                                                          DevicePrivatePtr<float> F)
{
    constexpr float half = 0.5F;
    float           dx   = x - xA;
    float           dx2  = dx * dx;

    *F = -kA * dx;
    if constexpr (calcEner)
    {
        *V = half * kA * dx2;
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void bonds_gpu(const int               i,
                                                       DevicePrivatePtr<float> vtot_loc,
                                                       const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                       const DeviceGlobalPtr<const t_iparams> gm_forceparams,
                                                       const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                       DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                       DeviceLocalPtr<DeviceFloat3>  sm_fShiftLoc,
                                                       const PbcAiuc&                pbcAiuc,
                                                       const int                     localId)
{
    const int type = gm_forceatoms[3 * i];
    const int ai   = gm_forceatoms[3 * i + 1];
    const int aj   = gm_forceatoms[3 * i + 2];

    /* dx = xi - xj, corrected for periodic boundary conditions. */
    DeviceFloat3 dx;
    int          ki = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[ai], gm_xq[aj], dx);

    float dr2 = gmxDeviceNorm2(dx);
    float dr  = gmxDeviceSqrt(dr2);

    float vbond;
    float fbond;
    harmonic_gpu<calcEner>(
            gm_forceparams[type].harmonic.krA, gm_forceparams[type].harmonic.rA, dr, &vbond, &fbond);

    if constexpr (calcEner)
    {
        *vtot_loc += vbond;
    }

    if (dr2 != 0.0F)
    {
        fbond *= gmxDeviceRSqrt(dr2);

        DeviceFloat3 fij = fbond * dx;
        staggeredAtomicAddForce(gm_f, fij, ai, localId);
        staggeredAtomicAddForce(gm_f, -fij, aj, localId);
        if constexpr (calcVir)
        {
            if (ki != gmx::c_centralShiftIndex)
            {
                atomicFetchAddLocal(sm_fShiftLoc, ki, fij);
                atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -fij);
            }
        }
    }
}

template<bool returnShift>
GMX_DEVICE_FUNC_ATTRIBUTE static inline float bond_angle_gpu(const DeviceFloat4             xi,
                                                             const DeviceFloat4             xj,
                                                             const DeviceFloat4             xk,
                                                             const PbcAiuc&                 pbcAiuc,
                                                             DevicePrivatePtr<DeviceFloat3> r_ij,
                                                             DevicePrivatePtr<DeviceFloat3> r_kj,
                                                             DevicePrivatePtr<float>        costh,
                                                             DevicePrivatePtr<int>          t1,
                                                             DevicePrivatePtr<int>          t2)
{
    *t1 = pbcDxAiucGpu<returnShift>(pbcAiuc, xi, xj, *r_ij);
    *t2 = pbcDxAiucGpu<returnShift>(pbcAiuc, xk, xj, *r_kj);

    *costh = gmxDeviceCosAngle(*r_ij, *r_kj);
    // Return value is the angle between the bonds i-j and j-k
    return gmxDeviceAcos(*costh);
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void angles_gpu(const int               i,
                                                        DevicePrivatePtr<float> vtot_loc,
                                                        const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                        const DeviceGlobalPtr<const t_iparams> gm_forceparams,
                                                        const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                        DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                        DeviceLocalPtr<DeviceFloat3>  sm_fShiftLoc,
                                                        const PbcAiuc&                pbcAiuc,
                                                        const int                     localId)
{
    DeviceInt4 angleData = loadInt4(gm_forceatoms, i);
    const int  type      = angleData[0];
    const int  ai        = angleData[1];
    const int  aj        = angleData[2];
    const int  ak        = angleData[3];

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    float        cos_theta;
    int          t1;
    int          t2;
    float        theta = bond_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], pbcAiuc, &r_ij, &r_kj, &cos_theta, &t1, &t2);

    float va;
    float dVdt;
    harmonic_gpu<calcEner>(
            gm_forceparams[type].harmonic.krA, gm_forceparams[type].harmonic.rA * c_deg2RadF, theta, &va, &dVdt);

    if constexpr (calcEner)
    {
        *vtot_loc += va;
    }

    float cos_theta2 = cos_theta * cos_theta;
    if (cos_theta2 < 1.0F)
    {
        float st    = dVdt * gmxDeviceRSqrt(1.0F - cos_theta2);
        float sth   = st * cos_theta;
        float nrij2 = gmxDeviceNorm2(r_ij);
        float nrkj2 = gmxDeviceNorm2(r_kj);

        float nrij_1 = gmxDeviceRSqrt(nrij2);
        float nrkj_1 = gmxDeviceRSqrt(nrkj2);

        float cik = st * nrij_1 * nrkj_1;
        float cii = sth * nrij_1 * nrij_1;
        float ckk = sth * nrkj_1 * nrkj_1;

        DeviceFloat3 f_i = cii * r_ij - cik * r_kj;
        DeviceFloat3 f_k = ckk * r_kj - cik * r_ij;
        DeviceFloat3 f_j = -f_i - f_k;

        staggeredAtomicAddForce(gm_f, f_i, ai, localId);
        staggeredAtomicAddForce(gm_f, f_j, aj, localId);
        staggeredAtomicAddForce(gm_f, f_k, ak, localId);

        if constexpr (calcVir)
        {
            atomicFetchAddLocal(sm_fShiftLoc, t1, f_i);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, f_j);
            atomicFetchAddLocal(sm_fShiftLoc, t2, f_k);
        }
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
urey_bradley_gpu(const int                                 i,
                 DevicePrivatePtr<float>                   vtot_loc,
                 const DeviceGlobalPtr<const t_iatom>      gm_forceatoms,
                 const DeviceGlobalPtr<const t_iparams>    gm_forceparams,
                 const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                 DeviceGlobalPtr<DeviceFloat3>             gm_f,
                 DeviceLocalPtr<DeviceFloat3>              sm_fShiftLoc,
                 const PbcAiuc&                            pbcAiuc,
                 const int                                 localId)
{
    DeviceInt4 ubData = loadInt4(gm_forceatoms, i);
    const int  type   = ubData[0];
    const int  ai     = ubData[1];
    const int  aj     = ubData[2];
    const int  ak     = ubData[3];

    const float th0A = gm_forceparams[type].u_b.thetaA * c_deg2RadF;
    const float kthA = gm_forceparams[type].u_b.kthetaA;
    const float r13A = gm_forceparams[type].u_b.r13A;
    const float kUBA = gm_forceparams[type].u_b.kUBA;

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    float        cos_theta;
    int          t1;
    int          t2;
    float        theta = bond_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], pbcAiuc, &r_ij, &r_kj, &cos_theta, &t1, &t2);

    float va;
    float dVdt;
    harmonic_gpu<calcEner>(kthA, th0A, theta, &va, &dVdt);

    if (calcEner)
    {
        *vtot_loc += va;
    }

    DeviceFloat3 r_ik;
    int          ki = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[ai], gm_xq[ak], r_ik);

    float dr2 = gmxDeviceNorm2(r_ik);
    float dr  = dr2 * gmxDeviceRSqrt(dr2);

    float vbond;
    float fbond;
    harmonic_gpu<calcEner>(kUBA, r13A, dr, &vbond, &fbond);

    float cos_theta2 = cos_theta * cos_theta;

    DeviceFloat3 f_i = { 0.0F, 0.0F, 0.0F };
    DeviceFloat3 f_j = { 0.0F, 0.0F, 0.0F };
    DeviceFloat3 f_k = { 0.0F, 0.0F, 0.0F };

    if (cos_theta2 < 1.0F)
    {
        float st  = dVdt * gmxDeviceRSqrt(1.0F - cos_theta2);
        float sth = st * cos_theta;

        float nrkj2 = gmxDeviceNorm2(r_kj);
        float nrij2 = gmxDeviceNorm2(r_ij);

        float cik = st * gmxDeviceRSqrt(nrkj2 * nrij2);
        float cii = sth / nrij2;
        float ckk = sth / nrkj2;

        f_i = cii * r_ij - cik * r_kj;
        f_k = ckk * r_kj - cik * r_ij;
        f_j = -f_i - f_k;

        if constexpr (calcVir)
        {
            atomicFetchAddLocal(sm_fShiftLoc, t1, f_i);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, f_j);
            atomicFetchAddLocal(sm_fShiftLoc, t2, f_k);
        }
    }

    /* Time for the bond calculations */
    if (dr2 != 0.0F)
    {
        if constexpr (calcEner)
        {
            *vtot_loc += vbond;
        }

        fbond *= gmxDeviceRSqrt(dr2);
        DeviceFloat3 fik = fbond * r_ik;
        f_i += fik;
        f_k -= fik;


        if constexpr (calcVir)
        {
            if (ki != gmx::c_centralShiftIndex)
            {
                atomicFetchAddLocal(sm_fShiftLoc, ki, fik);
                atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -fik);
            }
        }
    }

    if ((cos_theta2 < 1.0F) || (dr2 != 0.0F))
    {
        staggeredAtomicAddForce(gm_f, f_i, ai, localId);
        staggeredAtomicAddForce(gm_f, f_k, ak, localId);
    }

    if (cos_theta2 < 1.0F)
    {
        staggeredAtomicAddForce(gm_f, f_j, aj, localId);
    }
}

template<bool returnShift, typename T>
GMX_DEVICE_FUNC_ATTRIBUTE static inline float dih_angle_gpu(const T                        xi,
                                                            const T                        xj,
                                                            const T                        xk,
                                                            const T                        xl,
                                                            const PbcAiuc&                 pbcAiuc,
                                                            DevicePrivatePtr<DeviceFloat3> r_ij,
                                                            DevicePrivatePtr<DeviceFloat3> r_kj,
                                                            DevicePrivatePtr<DeviceFloat3> r_kl,
                                                            DevicePrivatePtr<DeviceFloat3> m,
                                                            DevicePrivatePtr<DeviceFloat3> n,
                                                            DevicePrivatePtr<int>          t1,
                                                            DevicePrivatePtr<int>          t2,
                                                            DevicePrivatePtr<int>          t3)
{
    *t1 = pbcDxAiucGpu<returnShift>(pbcAiuc, xi, xj, *r_ij);
    *t2 = pbcDxAiucGpu<returnShift>(pbcAiuc, xk, xj, *r_kj);
    *t3 = pbcDxAiucGpu<returnShift>(pbcAiuc, xk, xl, *r_kl);

    *m         = gmxDeviceCrossProd(*r_ij, *r_kj);
    *n         = gmxDeviceCrossProd(*r_kj, *r_kl);
    float phi  = gmxDeviceAngle(*m, *n);
    float ipr  = gmxDeviceInternalProd(*r_ij, *n);
    float sign = (ipr < 0.0F) ? -1.0F : 1.0F;
    phi        = sign * phi;

    return phi;
}

template<bool returnShift, typename T>
GMX_DEVICE_FUNC_ATTRIBUTE static inline float dih_angle_gpu_sincos(const T        xi,
                                                                   const T        xj,
                                                                   const T        xk,
                                                                   const T        xl,
                                                                   const PbcAiuc& pbcAiuc,
                                                                   DevicePrivatePtr<DeviceFloat3> r_ij,
                                                                   DevicePrivatePtr<DeviceFloat3> r_kj,
                                                                   DevicePrivatePtr<DeviceFloat3> r_kl,
                                                                   DevicePrivatePtr<DeviceFloat3> m,
                                                                   DevicePrivatePtr<DeviceFloat3> n,
                                                                   DevicePrivatePtr<int>   t1,
                                                                   DevicePrivatePtr<int>   t2,
                                                                   DevicePrivatePtr<float> cosval)
{
    *t1 = pbcDxAiucGpu<returnShift>(pbcAiuc, xi, xj, *r_ij);
    *t2 = pbcDxAiucGpu<returnShift>(pbcAiuc, xk, xj, *r_kj);
    pbcDxAiucGpu<returnShift>(pbcAiuc, xk, xl, *r_kl);

    *m = gmxDeviceCrossProd(*r_ij, *r_kj);
    *n = gmxDeviceCrossProd(*r_kj, *r_kl);

    DeviceFloat3 w = gmxDeviceCrossProd(*m, *n);

    float wlen = gmxDeviceSqrt(gmxDeviceNorm2(w));
    float s    = gmxDeviceInternalProd(*m, *n);

    float mLenSq = gmxDeviceNorm2(*m);
    float nLenSq = gmxDeviceNorm2(*n);
    float mnInv  = gmxDeviceRSqrt(mLenSq * nLenSq);

    *cosval      = s * mnInv;
    float sinval = wlen * mnInv;

    float ipr  = gmxDeviceInternalProd(*r_ij, *n);
    float sign = (ipr < 0.0F) ? -1.0F : 1.0F;

    return sign * sinval;
}

GMX_DEVICE_FUNC_ATTRIBUTE
static inline void dopdihs_gpu(const float             cpA,
                               const float             phiA,
                               const int               mult,
                               const float             phi,
                               DevicePrivatePtr<float> v,
                               DevicePrivatePtr<float> f)
{
    float mdphi = mult * phi - phiA * c_deg2RadF;
    float sdphi = gmxDeviceSin(mdphi);
    *v          = cpA * (1.0F + gmxDeviceCos(mdphi));
    *f          = -cpA * mult * sdphi;
}

template<bool calcVir>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void do_dih_fup_gpu(const int                     i,
                                                            const int                     j,
                                                            const int                     k,
                                                            const int                     l,
                                                            const float                   ddphi,
                                                            const DeviceFloat3            r_ij,
                                                            const DeviceFloat3            r_kj,
                                                            const DeviceFloat3            r_kl,
                                                            const DeviceFloat3            m,
                                                            const DeviceFloat3            n,
                                                            DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                            DeviceLocalPtr<DeviceFloat3> sm_fShiftLoc,
                                                            const PbcAiuc& pbcAiuc,
                                                            const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                            const int t1,
                                                            const int t2,
                                                            const int localId)
{
    float iprm  = gmxDeviceNorm2(m);
    float iprn  = gmxDeviceNorm2(n);
    float nrkj2 = gmxDeviceNorm2(r_kj);
    float toler = nrkj2 * GMX_REAL_EPS;
    if ((iprm > toler) && (iprn > toler))
    {
        float        nrkj_1 = gmxDeviceRSqrt(nrkj2);
        float        nrkj_2 = nrkj_1 * nrkj_1;
        float        nrkj   = nrkj2 * nrkj_1;
        float        a      = -ddphi * nrkj / iprm;
        DeviceFloat3 f_i    = a * m;
        float        b      = ddphi * nrkj / iprn;
        DeviceFloat3 f_l    = b * n;
        float        p      = gmxDeviceInternalProd(r_ij, r_kj);
        p *= nrkj_2;
        float q = gmxDeviceInternalProd(r_kl, r_kj);
        q *= nrkj_2;
        DeviceFloat3 uvec = p * f_i;
        DeviceFloat3 vvec = q * f_l;
        DeviceFloat3 svec = uvec - vvec;
        DeviceFloat3 f_j  = f_i - svec;
        DeviceFloat3 f_k  = f_l + svec;

        staggeredAtomicAddForce(gm_f, f_i, i, localId);
        staggeredAtomicAddForce(gm_f, -f_j, j, localId);
        staggeredAtomicAddForce(gm_f, -f_k, k, localId);
        staggeredAtomicAddForce(gm_f, f_l, l, localId);

        if constexpr (calcVir)
        {
            DeviceFloat3 dx_jl;
            int          t3 = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[l], gm_xq[j], dx_jl);

            atomicFetchAddLocal(sm_fShiftLoc, t1, f_i);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -f_j);
            atomicFetchAddLocal(sm_fShiftLoc, t2, -f_k);
            atomicFetchAddLocal(sm_fShiftLoc, t3, f_l);
        }
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void pdihs_gpu(const int               i,
                                                       DevicePrivatePtr<float> vtot_loc,
                                                       const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                       const DeviceGlobalPtr<const t_iparams> gm_forceparams,
                                                       const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                       DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                       DeviceLocalPtr<DeviceFloat3>  sm_fShiftLoc,
                                                       const PbcAiuc&                pbcAiuc,
                                                       const int                     localId)
{
    int type = gm_forceatoms[5 * i];
    int ai   = gm_forceatoms[5 * i + 1];
    int aj   = gm_forceatoms[5 * i + 2];
    int ak   = gm_forceatoms[5 * i + 3];
    int al   = gm_forceatoms[5 * i + 4];

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    DeviceFloat3 r_kl;
    DeviceFloat3 m;
    DeviceFloat3 n;
    int          t1;
    int          t2;
    int          t3;
    float        phi = dih_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], gm_xq[al], pbcAiuc, &r_ij, &r_kj, &r_kl, &m, &n, &t1, &t2, &t3);

    float vpd;
    float ddphi;
    dopdihs_gpu(gm_forceparams[type].pdihs.cpA,
                gm_forceparams[type].pdihs.phiA,
                gm_forceparams[type].pdihs.mult,
                phi,
                &vpd,
                &ddphi);

    if constexpr (calcEner)
    {
        *vtot_loc += vpd;
    }

    do_dih_fup_gpu<calcVir>(
            ai, aj, ak, al, ddphi, r_ij, r_kj, r_kl, m, n, gm_f, sm_fShiftLoc, pbcAiuc, gm_xq, t1, t2, localId);
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void rbdihs_gpu(const int               i,
                                                        DevicePrivatePtr<float> vtot_loc,
                                                        const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                        const DeviceGlobalPtr<const t_iparams> gm_forceparams,
                                                        const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                        DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                        DeviceLocalPtr<DeviceFloat3>  sm_fShiftLoc,
                                                        const PbcAiuc&                pbcAiuc,
                                                        const int                     localId)
{
    constexpr float c0 = 0.0F, c1 = 1.0F, c2 = 2.0F, c3 = 3.0F, c4 = 4.0F, c5 = 5.0F;

    {
        int type = gm_forceatoms[5 * i];
        int ai   = gm_forceatoms[5 * i + 1];
        int aj   = gm_forceatoms[5 * i + 2];
        int ak   = gm_forceatoms[5 * i + 3];
        int al   = gm_forceatoms[5 * i + 4];

        DeviceFloat3 r_ij;
        DeviceFloat3 r_kj;
        DeviceFloat3 r_kl;
        DeviceFloat3 m;
        DeviceFloat3 n;
        int          t1;
        int          t2;

        // Changing the sign of sin and cos to convert to polymer convention
        float       cos_phi;
        const float negative_sin_phi = dih_angle_gpu_sincos<calcVir>(
                gm_xq[ai], gm_xq[aj], gm_xq[ak], gm_xq[al], pbcAiuc, &r_ij, &r_kj, &r_kl, &m, &n, &t1, &t2, &cos_phi);
        cos_phi *= -1;

        float parm[NR_RBDIHS];
#    pragma unroll NR_RBDIHS
        for (int j = 0; j < NR_RBDIHS; j++)
        {
            parm[j] = gm_forceparams[type].rbdihs.rbcA[j];
        }
        /* Calculate cosine powers */
        /* Calculate the energy */
        /* Calculate the derivative */
        float v      = parm[0];
        float ddphi  = c0;
        float cosfac = c1;

        float rbp = parm[1];
        ddphi += rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
        }
        rbp = parm[2];
        ddphi += c2 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
        }
        rbp = parm[3];
        ddphi += c3 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
        }
        rbp = parm[4];
        ddphi += c4 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
        }
        rbp = parm[5];
        ddphi += c5 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
        }

        ddphi = ddphi * negative_sin_phi;

        do_dih_fup_gpu<calcVir>(
                ai, aj, ak, al, ddphi, r_ij, r_kj, r_kl, m, n, gm_f, sm_fShiftLoc, pbcAiuc, gm_xq, t1, t2, localId);
        if constexpr (calcEner)
        {
            *vtot_loc += v;
        }
    }
}

//! Wrap angle from range [-3*pi; 3*pi) to [-pi; pi)
GMX_DEVICE_FUNC_ATTRIBUTE
static constexpr float wrapAngle(float a)
{
    constexpr float c_twoPi = 2.0F * c_Pi;
    if (a >= c_Pi)
    {
        return a - c_twoPi;
    }
    else if (a < -c_Pi)
    {
        return a + c_twoPi;
    }
    else
    {
        return a;
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void idihs_gpu(const int               i,
                                                       DevicePrivatePtr<float> vtot_loc,
                                                       const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                       const DeviceGlobalPtr<const t_iparams> gm_forceparams,
                                                       const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                       DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                       DeviceLocalPtr<DeviceFloat3>  sm_fShiftLoc,
                                                       const PbcAiuc&                pbcAiuc,
                                                       const int                     localId)
{
    int type = gm_forceatoms[5 * i];
    int ai   = gm_forceatoms[5 * i + 1];
    int aj   = gm_forceatoms[5 * i + 2];
    int ak   = gm_forceatoms[5 * i + 3];
    int al   = gm_forceatoms[5 * i + 4];

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    DeviceFloat3 r_kl;
    DeviceFloat3 m;
    DeviceFloat3 n;
    int          t1;
    int          t2;
    int          t3;
    float        phi = dih_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], gm_xq[al], pbcAiuc, &r_ij, &r_kj, &r_kl, &m, &n, &t1, &t2, &t3);

    /* phi can jump if phi0 is close to Pi/-Pi, which will cause huge
     * force changes if we just apply a normal harmonic.
     * Instead, we first calculate phi-phi0 and take it modulo (-Pi,Pi).
     * This means we will never have the periodicity problem, unless
     * the dihedral is Pi away from phiO, which is very unlikely due to
     * the potential.
     */
    float kA = gm_forceparams[type].harmonic.krA;
    float pA = gm_forceparams[type].harmonic.rA;

    float phi0 = pA * c_deg2RadF;

    float dp = wrapAngle(phi - phi0);

    float ddphi = -kA * dp;

    do_dih_fup_gpu<calcVir>(
            ai, aj, ak, al, -ddphi, r_ij, r_kj, r_kl, m, n, gm_f, sm_fShiftLoc, pbcAiuc, gm_xq, t1, t2, localId);

    if constexpr (calcEner)
    {
        *vtot_loc += -0.5F * ddphi * dp;
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void pairs_gpu(const int i,
                                                       const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                       const DeviceGlobalPtr<const t_iparams> gm_iparams,
                                                       const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                       DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                       DeviceLocalPtr<DeviceFloat3>  sm_fShiftLoc,
                                                       const PbcAiuc&                pbcAiuc,
                                                       const float                   scale_factor,
                                                       DevicePrivatePtr<float>       vtot_loc,
                                                       DevicePrivatePtr<float>       vtotElec_loc,
                                                       const int                     localId,
                                                       const int                     pType)
{
    int type = gm_forceatoms[3 * i];
    int ai   = gm_forceatoms[3 * i + 1];
    int aj   = gm_forceatoms[3 * i + 2];

    float qq  = 0.0F;
    float c6  = 0.0F;
    float c12 = 0.0F;

    // F_LJ14
    if (pType == 0)
    {
        qq  = gm_xq[ai][3] * gm_xq[aj][3];
        c6  = gm_iparams[type].lj14.c6A;
        c12 = gm_iparams[type].lj14.c12A;
    }
    // F_LJC14_Q
    else if (pType == 1)
    {
        qq  = gm_iparams[type].ljc14.qi * gm_iparams[type].ljc14.qj * gm_iparams[type].ljc14.fqq;
        c6  = gm_iparams[type].ljc14.c6;
        c12 = gm_iparams[type].ljc14.c12;
    }
    // F_LJC_PAIRS_NB
    else if (pType == 2)
    {
        qq  = gm_iparams[type].ljcnb.qi * gm_iparams[type].ljcnb.qj;
        c6  = gm_iparams[type].ljcnb.c6;
        c12 = gm_iparams[type].ljcnb.c12;
    }

    /* Do we need to apply full periodic boundary conditions? */
    DeviceFloat3 dr;
    int          fshift_index = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[ai], gm_xq[aj], dr);

    float r2    = gmxDeviceNorm2(dr);
    float rinv  = gmxDeviceRSqrt(r2);
    float rinv2 = rinv * rinv;
    float rinv6 = rinv2 * rinv2 * rinv2;

    /* Calculate the Coulomb force * r */
    float velec = scale_factor * qq * rinv;

    /* Calculate the LJ force * r and add it to the Coulomb part */
    float fr = (12.0F * c12 * rinv6 - 6.0F * c6) * rinv6 + velec;

    float        finvr = fr * rinv2;
    DeviceFloat3 f     = finvr * dr;

    /* Add the forces */
    staggeredAtomicAddForce(gm_f, f, ai, localId);
    staggeredAtomicAddForce(gm_f, -f, aj, localId);
    if constexpr (calcVir)
    {
        if (fshift_index != gmx::c_centralShiftIndex)
        {
            atomicFetchAddLocal(sm_fShiftLoc, fshift_index, f);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -f);
        }
    }

    // The elec and vdW contributions to the energy are separated only for the pairs
    // code, and combined later on.
    if constexpr (calcEner)
    {
        *vtot_loc += (c12 * rinv6 - c6) * rinv6;
        *vtotElec_loc += velec;
    }
}

// FEP GPU kernels
template<bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline float harmonic_fep_gpu(const float             kA,
                                                               const float             kB,
                                                               const float             xA,
                                                               const float             xB,
                                                               const float             x,
                                                               const float             lambda,
                                                               DevicePrivatePtr<float> V,
                                                               DevicePrivatePtr<float> F)
{
    constexpr float half = 0.5F;
    float           L1, kk, x0, dx, dx2;
    float           dvdlambda = 0.0F;

    L1 = 1.0F - lambda;
    kk = L1 * kA + lambda * kB;
    x0 = L1 * xA + lambda * xB;

    dx  = x - x0;
    dx2 = dx * dx;

    *F = -kk * dx;
    if constexpr (calcEner)
    {
        *V = half * kk * dx2;
    }

    if ((kA != kB) || (xA != xB))
        dvdlambda = half * (kB - kA) * dx2 + (xA - xB) * kk * dx;

    return dvdlambda;
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
bonds_fep_gpu(const int                                        i,
              DevicePrivatePtr<float>                          vtot_loc,
              DevicePrivatePtr<float>                          dvdltot_loc,
              const DeviceGlobalPtr<const t_iatom>             gm_forceatoms,
              const DeviceGlobalPtr<const t_iparams>           gm_forceparams,
              const DeviceGlobalPtr<const BondedFepParameters> gm_fepparams,
              const DeviceGlobalPtr<const DeviceFloat4>        gm_xq,
              DeviceGlobalPtr<DeviceFloat3>                    gm_f,
              DeviceLocalPtr<DeviceFloat3>                     sm_fShiftLoc,
              const PbcAiuc&                                   pbcAiuc,
              const int                                        localId)
{
    const int type = gm_forceatoms[3 * i];
    const int ai   = gm_forceatoms[3 * i + 1];
    const int aj   = gm_forceatoms[3 * i + 2];

    /* dx = xi - xj, corrected for periodic boundary conditions. */
    DeviceFloat3 dx;
    int          ki = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[ai], gm_xq[aj], dx);

    float dr2 = gmxDeviceNorm2(dx);
    float dr  = gmxDeviceSqrt(dr2);

    float vbond;
    float fbond;

    float dvdlLambda = harmonic_fep_gpu<calcEner>(gm_forceparams[type].harmonic.krA,
                                                  gm_forceparams[type].harmonic.krB,
                                                  gm_forceparams[type].harmonic.rA,
                                                  gm_forceparams[type].harmonic.rB,
                                                  dr,
                                                  gm_fepparams->lambdaBonded,
                                                  &vbond,
                                                  &fbond);

    if constexpr (calcEner)
    {
        *vtot_loc += vbond;
        *dvdltot_loc += dvdlLambda;
    }

    if (dr2 != 0.0F)
    {
        fbond *= gmxDeviceRSqrt(dr2);

        DeviceFloat3 fij = fbond * dx;
        staggeredAtomicAddForce(gm_f, fij, ai, localId);
        staggeredAtomicAddForce(gm_f, -fij, aj, localId);
        if constexpr (calcVir)
        {
            if (ki != gmx::c_centralShiftIndex)
            {
                atomicFetchAddLocal(sm_fShiftLoc, ki, fij);
                atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -fij);
            }
        }
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
angles_fep_gpu(const int                                        i,
               DevicePrivatePtr<float>                          vtot_loc,
               DevicePrivatePtr<float>                          dvdltot_loc,
               const DeviceGlobalPtr<const t_iatom>             gm_forceatoms,
               const DeviceGlobalPtr<const t_iparams>           gm_forceparams,
               const DeviceGlobalPtr<const BondedFepParameters> gm_fepparams,
               const DeviceGlobalPtr<const DeviceFloat4>        gm_xq,
               DeviceGlobalPtr<DeviceFloat3>                    gm_f,
               DeviceLocalPtr<DeviceFloat3>                     sm_fShiftLoc,
               const PbcAiuc&                                   pbcAiuc,
               const int                                        localId)
{
    DeviceInt4 angleData = loadInt4(gm_forceatoms, i);
    const int  type      = angleData[0];
    const int  ai        = angleData[1];
    const int  aj        = angleData[2];
    const int  ak        = angleData[3];

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    float        cos_theta;
    int          t1;
    int          t2;
    float        theta = bond_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], pbcAiuc, &r_ij, &r_kj, &cos_theta, &t1, &t2);

    float va;
    float dVdt;

    float dvdlLambda = harmonic_fep_gpu<calcEner>(gm_forceparams[type].harmonic.krA,
                                                  gm_forceparams[type].harmonic.krB,
                                                  gm_forceparams[type].harmonic.rA * c_deg2RadF,
                                                  gm_forceparams[type].harmonic.rB * c_deg2RadF,
                                                  theta,
                                                  gm_fepparams->lambdaBonded,
                                                  &va,
                                                  &dVdt);

    if constexpr (calcEner)
    {
        *vtot_loc += va;
        *dvdltot_loc += dvdlLambda;
    }

    float cos_theta2 = cos_theta * cos_theta;
    if (cos_theta2 < 1.0F)
    {
        float st    = dVdt * gmxDeviceRSqrt(1.0F - cos_theta2);
        float sth   = st * cos_theta;
        float nrij2 = gmxDeviceNorm2(r_ij);
        float nrkj2 = gmxDeviceNorm2(r_kj);

        float nrij_1 = gmxDeviceRSqrt(nrij2);
        float nrkj_1 = gmxDeviceRSqrt(nrkj2);

        float cik = st * nrij_1 * nrkj_1;
        float cii = sth * nrij_1 * nrij_1;
        float ckk = sth * nrkj_1 * nrkj_1;

        DeviceFloat3 f_i = cii * r_ij - cik * r_kj;
        DeviceFloat3 f_k = ckk * r_kj - cik * r_ij;
        DeviceFloat3 f_j = -f_i - f_k;

        staggeredAtomicAddForce(gm_f, f_i, ai, localId);
        staggeredAtomicAddForce(gm_f, f_j, aj, localId);
        staggeredAtomicAddForce(gm_f, f_k, ak, localId);

        if constexpr (calcVir)
        {
            atomicFetchAddLocal(sm_fShiftLoc, t1, f_i);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, f_j);
            atomicFetchAddLocal(sm_fShiftLoc, t2, f_k);
        }
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
urey_bradley_fep_gpu(const int                                        i,
                     DevicePrivatePtr<float>                          vtot_loc,
                     DevicePrivatePtr<float>                          dvdltot_loc,
                     const DeviceGlobalPtr<const t_iatom>             gm_forceatoms,
                     const DeviceGlobalPtr<const t_iparams>           gm_forceparams,
                     const DeviceGlobalPtr<const BondedFepParameters> gm_fepparams,
                     const DeviceGlobalPtr<const DeviceFloat4>        gm_xq,
                     DeviceGlobalPtr<DeviceFloat3>                    gm_f,
                     DeviceLocalPtr<DeviceFloat3>                     sm_fShiftLoc,
                     const PbcAiuc&                                   pbcAiuc,
                     const int                                        localId)
{
    DeviceInt4 ubData = loadInt4(gm_forceatoms, i);
    const int  type   = ubData[0];
    const int  ai     = ubData[1];
    const int  aj     = ubData[2];
    const int  ak     = ubData[3];

    const float th0A = gm_forceparams[type].u_b.thetaA * c_deg2RadF;
    const float kthA = gm_forceparams[type].u_b.kthetaA;
    const float r13A = gm_forceparams[type].u_b.r13A;
    const float kUBA = gm_forceparams[type].u_b.kUBA;

    const float th0B = gm_forceparams[type].u_b.thetaB * c_deg2RadF;
    const float kthB = gm_forceparams[type].u_b.kthetaB;
    const float r13B = gm_forceparams[type].u_b.r13B;
    const float kUBB = gm_forceparams[type].u_b.kUBB;

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    float        cos_theta;
    int          t1;
    int          t2;
    float        theta = bond_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], pbcAiuc, &r_ij, &r_kj, &cos_theta, &t1, &t2);

    float va;
    float dVdt;

    float dvdlLambda = harmonic_fep_gpu<calcEner>(
            kthA, kthB, th0A, th0B, theta, gm_fepparams->lambdaBonded, &va, &dVdt);

    if (calcEner)
    {
        *vtot_loc += va;
        *dvdltot_loc += dvdlLambda;
    }

    DeviceFloat3 r_ik;
    int          ki = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[ai], gm_xq[ak], r_ik);

    float dr2 = gmxDeviceNorm2(r_ik);
    float dr  = dr2 * gmxDeviceRSqrt(dr2);

    float vbond;
    float fbond;
    dvdlLambda = harmonic_fep_gpu<calcEner>(
            kUBA, kUBB, r13A, r13B, dr, gm_fepparams->lambdaBonded, &vbond, &fbond);

    float cos_theta2 = cos_theta * cos_theta;

    DeviceFloat3 f_i = { 0.0F, 0.0F, 0.0F };
    DeviceFloat3 f_j = { 0.0F, 0.0F, 0.0F };
    DeviceFloat3 f_k = { 0.0F, 0.0F, 0.0F };

    if (cos_theta2 < 1.0F)
    {
        float st  = dVdt * gmxDeviceRSqrt(1.0F - cos_theta2);
        float sth = st * cos_theta;

        float nrkj2 = gmxDeviceNorm2(r_kj);
        float nrij2 = gmxDeviceNorm2(r_ij);

        float cik = st * gmxDeviceRSqrt(nrkj2 * nrij2);
        float cii = sth / nrij2;
        float ckk = sth / nrkj2;

        f_i = cii * r_ij - cik * r_kj;
        f_k = ckk * r_kj - cik * r_ij;
        f_j = -f_i - f_k;

        if constexpr (calcVir)
        {
            atomicFetchAddLocal(sm_fShiftLoc, t1, f_i);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, f_j);
            atomicFetchAddLocal(sm_fShiftLoc, t2, f_k);
        }
    }

    /* Time for the bond calculations */
    if (dr2 != 0.0F)
    {
        if constexpr (calcEner)
        {
            *vtot_loc += vbond;
            *dvdltot_loc += dvdlLambda;
        }

        fbond *= gmxDeviceRSqrt(dr2);
        DeviceFloat3 fik = fbond * r_ik;
        f_i += fik;
        f_k -= fik;


        if constexpr (calcVir)
        {
            if (ki != gmx::c_centralShiftIndex)
            {
                atomicFetchAddLocal(sm_fShiftLoc, ki, fik);
                atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -fik);
            }
        }
    }

    if ((cos_theta2 < 1.0F) || (dr2 != 0.0F))
    {
        staggeredAtomicAddForce(gm_f, f_i, ai, localId);
        staggeredAtomicAddForce(gm_f, f_k, ak, localId);
    }

    if (cos_theta2 < 1.0F)
    {
        staggeredAtomicAddForce(gm_f, f_j, aj, localId);
    }
}

template<bool returnShift, typename T>
GMX_DEVICE_FUNC_ATTRIBUTE static inline float dih_angle_fep_gpu(const T        xi,
                                                                const T        xj,
                                                                const T        xk,
                                                                const T        xl,
                                                                const PbcAiuc& pbcAiuc,
                                                                DevicePrivatePtr<DeviceFloat3> r_ij,
                                                                DevicePrivatePtr<DeviceFloat3> r_kj,
                                                                DevicePrivatePtr<DeviceFloat3> r_kl,
                                                                DevicePrivatePtr<DeviceFloat3> m,
                                                                DevicePrivatePtr<DeviceFloat3> n,
                                                                DevicePrivatePtr<int>          t1,
                                                                DevicePrivatePtr<int>          t2,
                                                                DevicePrivatePtr<int>          t3)
{
    *t1 = pbcDxAiucGpu<returnShift>(pbcAiuc, xi, xj, *r_ij);
    *t2 = pbcDxAiucGpu<returnShift>(pbcAiuc, xk, xj, *r_kj);
    *t3 = pbcDxAiucGpu<returnShift>(pbcAiuc, xk, xl, *r_kl);

    *m         = gmxDeviceCrossProd(*r_ij, *r_kj);
    *n         = gmxDeviceCrossProd(*r_kj, *r_kl);
    float phi  = gmxDeviceAngle(*m, *n);
    float ipr  = gmxDeviceInternalProd(*r_ij, *n);
    float sign = (ipr < 0.0F) ? -1.0F : 1.0F;
    phi        = sign * phi;

    return phi;
}

GMX_DEVICE_FUNC_ATTRIBUTE
static inline float dopdihs_fep_gpu(const float             cpA,
                                    const float             cpB,
                                    const float             phiA,
                                    const float             phiB,
                                    const int               mult,
                                    const float             phi,
                                    const float             lambda,
                                    DevicePrivatePtr<float> v,
                                    DevicePrivatePtr<float> f)
{
    float mdphi, v1, sdphi, ddphi;
    float dvdlLambda = 0.0F;
    float L1         = 1.0F - lambda;
    float phi0       = (L1 * phiA + lambda * phiB) * c_deg2RadF;
    float dph0       = (phiB - phiA) * c_deg2RadF;
    float cp         = L1 * cpA + lambda * cpB;

    mdphi = mult * phi - phi0;
    sdphi = sinf(mdphi);
    ddphi = -cp * mult * sdphi;
    v1    = 1.0F + cosf(mdphi);

    if ((cpA != cpB) || (phiA != phiB))
    {
        dvdlLambda = (cpB - cpA) * v1 + cp * dph0 * sdphi;
    }

    *v = cp * v1;
    *f = ddphi;

    return dvdlLambda;
}

GMX_DEVICE_FUNC_ATTRIBUTE
static inline float dopdihs_min_fep_gpu(const float             cpA,
                                        const float             cpB,
                                        const float             phiA,
                                        const float             phiB,
                                        const int               mult,
                                        const float             phi,
                                        const float             lambda,
                                        DevicePrivatePtr<float> v,
                                        DevicePrivatePtr<float> f)
{
    float mdphi, v1, sdphi, ddphi;
    float dvdlLambda = 0.0F;
    float L1         = 1.0F - lambda;
    float phi0       = (L1 * phiA + lambda * phiB) * c_deg2RadF;
    float dph0       = (phiB - phiA) * c_deg2RadF;
    float cp         = L1 * cpA + lambda * cpB;

    mdphi = mult * (phi - phi0);
    sdphi = gmxDeviceSin(mdphi);
    ddphi = cp * mult * sdphi;
    v1    = 1.0F - gmxDeviceCos(mdphi);

    dvdlLambda = (cpB - cpA) * v1 + cp * dph0 * sdphi;

    *v = cp * v1;
    *f = ddphi;

    return dvdlLambda;
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
pdihs_fep_gpu(const int                                        i,
              DevicePrivatePtr<float>                          vtot_loc,
              DevicePrivatePtr<float>                          dvdltot_loc,
              const DeviceGlobalPtr<const t_iatom>             gm_forceatoms,
              const DeviceGlobalPtr<const t_iparams>           gm_forceparams,
              const DeviceGlobalPtr<const BondedFepParameters> gm_fepparams,
              const DeviceGlobalPtr<const DeviceFloat4>        gm_xq,
              DeviceGlobalPtr<DeviceFloat3>                    gm_f,
              DeviceLocalPtr<DeviceFloat3>                     sm_fShiftLoc,
              const PbcAiuc&                                   pbcAiuc,
              const int                                        localId)
{
    int type = gm_forceatoms[5 * i];
    int ai   = gm_forceatoms[5 * i + 1];
    int aj   = gm_forceatoms[5 * i + 2];
    int ak   = gm_forceatoms[5 * i + 3];
    int al   = gm_forceatoms[5 * i + 4];

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    DeviceFloat3 r_kl;
    DeviceFloat3 m;
    DeviceFloat3 n;
    int          t1;
    int          t2;
    int          t3;
    float        phi = dih_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], gm_xq[al], pbcAiuc, &r_ij, &r_kj, &r_kl, &m, &n, &t1, &t2, &t3);

    float vpd;
    float ddphi;
    float dvdlLambda = dopdihs_fep_gpu(gm_forceparams[type].pdihs.cpA,
                                       gm_forceparams[type].pdihs.cpB,
                                       gm_forceparams[type].pdihs.phiA,
                                       gm_forceparams[type].pdihs.phiB,
                                       gm_forceparams[type].pdihs.mult,
                                       phi,
                                       gm_fepparams->lambdaBonded,
                                       &vpd,
                                       &ddphi);

    if constexpr (calcEner)
    {
        *vtot_loc += vpd;
        *dvdltot_loc += dvdlLambda;
    }

    do_dih_fup_gpu<calcVir>(
            ai, aj, ak, al, ddphi, r_ij, r_kj, r_kl, m, n, gm_f, sm_fShiftLoc, pbcAiuc, gm_xq, t1, t2, localId);
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
rbdihs_fep_gpu(const int                                        i,
               DevicePrivatePtr<float>                          vtot_loc,
               DevicePrivatePtr<float>                          dvdltot_loc,
               const DeviceGlobalPtr<const t_iatom>             gm_forceatoms,
               const DeviceGlobalPtr<const t_iparams>           gm_forceparams,
               const DeviceGlobalPtr<const BondedFepParameters> gm_fepparams,
               const DeviceGlobalPtr<const DeviceFloat4>        gm_xq,
               DeviceGlobalPtr<DeviceFloat3>                    gm_f,
               DeviceLocalPtr<DeviceFloat3>                     sm_fShiftLoc,
               const PbcAiuc&                                   pbcAiuc,
               const int                                        localId)
{
    constexpr float c0 = 0.0F, c1 = 1.0F, c2 = 2.0F, c3 = 3.0F, c4 = 4.0F, c5 = 5.0F;

    {
        int type = gm_forceatoms[5 * i];
        int ai   = gm_forceatoms[5 * i + 1];
        int aj   = gm_forceatoms[5 * i + 2];
        int ak   = gm_forceatoms[5 * i + 3];
        int al   = gm_forceatoms[5 * i + 4];

        DeviceFloat3 r_ij;
        DeviceFloat3 r_kj;
        DeviceFloat3 r_kl;
        DeviceFloat3 m;
        DeviceFloat3 n;
        int          t1;
        int          t2;
        float        dvdlLambda = 0.0F;

        // Changing the sign of sin and cos to convert to polymer convention
        float       cos_phi;
        const float negative_sin_phi = dih_angle_gpu_sincos<calcVir>(
                gm_xq[ai], gm_xq[aj], gm_xq[ak], gm_xq[al], pbcAiuc, &r_ij, &r_kj, &r_kl, &m, &n, &t1, &t2, &cos_phi);
        cos_phi *= -1;

        float parmA[NR_RBDIHS];
        float parmB[NR_RBDIHS];
        float parm[NR_RBDIHS];
        float lambda = gm_fepparams->lambdaBonded;
#    pragma unroll NR_RBDIHS
        for (int j = 0; j < NR_RBDIHS; j++)
        {
            parmA[j] = gm_forceparams[type].rbdihs.rbcA[j];
            parmB[j] = gm_forceparams[type].rbdihs.rbcB[j];
            parm[j]  = (1 - lambda) * parmA[j] + lambda * parmB[j];
        }
        /* Calculate cosine powers */
        /* Calculate the energy */
        /* Calculate the derivative */
        float v = parm[0];
        if (parmA[0] != parmB[0])
        {
            dvdlLambda += (parmB[0] - parmA[0]);
        }
        float ddphi  = c0;
        float cosfac = c1;

        float rbp = parm[1];
        ddphi += rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
            if (parmA[1] != parmB[1])
            {
                dvdlLambda += cosfac * (parmB[1] - parmA[1]);
            }
        }
        rbp = parm[2];
        ddphi += c2 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
            if (parmA[2] != parmB[2])
            {
                dvdlLambda += cosfac * (parmB[2] - parmA[2]);
            }
        }
        rbp = parm[3];
        ddphi += c3 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
            if (parmA[3] != parmB[3])
            {
                dvdlLambda += cosfac * (parmB[3] - parmA[3]);
            }
        }
        rbp = parm[4];
        ddphi += c4 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
            if (parmA[4] != parmB[4])
            {
                dvdlLambda += cosfac * (parmB[4] - parmA[4]);
            }
        }
        rbp = parm[5];
        ddphi += c5 * rbp * cosfac;
        cosfac *= cos_phi;
        if constexpr (calcEner)
        {
            v += cosfac * rbp;
            if (parmA[5] != parmB[5])
            {
                dvdlLambda += cosfac * (parmB[5] - parmA[5]);
            }
        }

        ddphi = ddphi * negative_sin_phi;

        do_dih_fup_gpu<calcVir>(
                ai, aj, ak, al, ddphi, r_ij, r_kj, r_kl, m, n, gm_f, sm_fShiftLoc, pbcAiuc, gm_xq, t1, t2, localId);
        if constexpr (calcEner)
        {
            *vtot_loc += v;
            *dvdltot_loc += dvdlLambda;
        }
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
idihs_fep_gpu(const int                                        i,
              DevicePrivatePtr<float>                          vtot_loc,
              DevicePrivatePtr<float>                          dvdltot_loc,
              const DeviceGlobalPtr<const t_iatom>             gm_forceatoms,
              const DeviceGlobalPtr<const t_iparams>           gm_forceparams,
              const DeviceGlobalPtr<const BondedFepParameters> gm_fepparams,
              const DeviceGlobalPtr<const DeviceFloat4>        gm_xq,
              DeviceGlobalPtr<DeviceFloat3>                    gm_f,
              DeviceLocalPtr<DeviceFloat3>                     sm_fShiftLoc,
              const PbcAiuc&                                   pbcAiuc,
              const int                                        localId)
{
    int type = gm_forceatoms[5 * i];
    int ai   = gm_forceatoms[5 * i + 1];
    int aj   = gm_forceatoms[5 * i + 2];
    int ak   = gm_forceatoms[5 * i + 3];
    int al   = gm_forceatoms[5 * i + 4];

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    DeviceFloat3 r_kl;
    DeviceFloat3 m;
    DeviceFloat3 n;
    int          t1;
    int          t2;
    int          t3;
    float        phi = dih_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], gm_xq[al], pbcAiuc, &r_ij, &r_kj, &r_kl, &m, &n, &t1, &t2, &t3);

    float dvdlLambda = 0.0F;
    float lambda     = gm_fepparams->lambdaBonded;
    float L1         = 1.0F - lambda;

    /* phi can jump if phi0 is close to Pi/-Pi, which will cause huge
     * force changes if we just apply a normal harmonic.
     * Instead, we first calculate phi-phi0 and take it modulo (-Pi,Pi).
     * This means we will never have the periodicity problem, unless
     * the dihedral is Pi away from phiO, which is very unlikely due to
     * the potential.
     */
    float kA = gm_forceparams[type].harmonic.krA;
    float pA = gm_forceparams[type].harmonic.rA;
    float kB = gm_forceparams[type].harmonic.krB;
    float pB = gm_forceparams[type].harmonic.rB;

    float kk    = L1 * kA + lambda * kB;
    float phi0  = pA * c_deg2RadF;
    float dphi0 = (pB - pA) * c_deg2RadF;

    float dp  = wrapAngle(phi - phi0);
    float dp2 = dp * dp;

    float ddphi = -kk * dp;
    if ((kB != kA) || (pA != pB))
    {
        dvdlLambda += 0.5F * (kB - kA) * dp2 - kk * dphi0 * dp;
    }

    do_dih_fup_gpu<calcVir>(
            ai, aj, ak, al, -ddphi, r_ij, r_kj, r_kl, m, n, gm_f, sm_fShiftLoc, pbcAiuc, gm_xq, t1, t2, localId);

    if constexpr (calcEner)
    {
        *vtot_loc += -0.5F * ddphi * dp;
        *dvdltot_loc += dvdlLambda;
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
pairs_fep_gpu(const int                                        i,
              const DeviceGlobalPtr<const t_iatom>             gm_forceatoms,
              const DeviceGlobalPtr<const t_iparams>           gm_iparams,
              const DeviceGlobalPtr<const BondedFepParameters> gm_fepparams,
              const DeviceGlobalPtr<const DeviceFloat4>        gm_xq,
              const DeviceGlobalPtr<const DeviceFloat4>        gm_q4,
              DeviceGlobalPtr<DeviceFloat3>                    gm_f,
              DeviceLocalPtr<DeviceFloat3>                     sm_fShiftLoc,
              const PbcAiuc&                                   pbcAiuc,
              const float                                      scale_factor,
              DevicePrivatePtr<float>                          vtotVdw_loc,
              DevicePrivatePtr<float>                          vtotElec_loc,
              DevicePrivatePtr<float>                          dvdltotVdw_loc,
              DevicePrivatePtr<float>                          dvdltotElec_loc,
              const int                                        localId)
{
    bool        bFepPair;
    const float alphaCoulomb           = gm_fepparams->alphaCoul;
    const float alphaVdw               = gm_fepparams->alphaVdw;
    float       alphaCoulombEff        = alphaCoulomb;
    float       alphaVdwEff            = alphaVdw;
    const bool  useSoftCore            = (alphaVdw != 0.0F);
    const float sigma6WithInvalidSigma = gm_fepparams->sigma6WithInvalidSigma;
    const float sigma6Minimum          = gm_fepparams->sigma6Minimum;
    const float lambdaCoul             = gm_fepparams->lambdaCoul;
    const float oneMinusLambdaCoul     = 1.0F - lambdaCoul;
    const float lambdaVdw              = gm_fepparams->lambdaVdw;
    const float oneMinusLambdaVdw      = 1.0F - lambdaVdw;
    const int   lambdaPower            = gm_fepparams->lambdaPower;

    float lambdaFactorCoul[2]         = { oneMinusLambdaCoul, lambdaCoul };
    float lambdaFactorVdw[2]          = { oneMinusLambdaVdw, lambdaVdw };
    float softcoreLambdaFactorCoul[2] = { lambdaCoul, oneMinusLambdaCoul };
    float softcoreLambdaFactorVdw[2]  = { lambdaVdw, oneMinusLambdaVdw };

    float dLambdaFactor[2];
    float softcoreDlFactorCoul[2];
    float softcoreDlFactorVdw[2];

    if constexpr (calcEner)
    {

        /*derivative of the lambda factor for state A and B */
        dLambdaFactor[0] = -1.0F;
        dLambdaFactor[1] = 1.0F;

        constexpr float softcoreRPower = 6.0F;

        for (int k = 0; k < 2; k++)
        {
            softcoreLambdaFactorCoul[k] =
                    (lambdaPower == 2 ? (1.0F - lambdaFactorCoul[k]) * (1.0F - lambdaFactorCoul[k])
                                      : (1.0F - lambdaFactorCoul[k]));
            softcoreDlFactorCoul[k] = dLambdaFactor[k] * lambdaPower / softcoreRPower
                                      * (lambdaPower == 2 ? (1.0F - lambdaFactorCoul[k]) : 1.0F);
            softcoreLambdaFactorVdw[k] =
                    (lambdaPower == 2 ? (1.0F - lambdaFactorVdw[k]) * (1.0F - lambdaFactorVdw[k])
                                      : (1.0F - lambdaFactorVdw[k]));
            softcoreDlFactorVdw[k] = dLambdaFactor[k] * lambdaPower / softcoreRPower
                                     * (lambdaPower == 2 ? (1.0F - lambdaFactorVdw[k]) : 1.0F);
        }
    }

    float scalarForcePerDistanceCoul[2], scalarForcePerDistanceVdw[2];
    float vCoul[2], vVdw[2];
    float rinvC, r2C, rpinvC, rpinvV;
    float qq[2], c6AB[2], c12AB[2];

    int type = gm_forceatoms[3 * i];
    int ai   = gm_forceatoms[3 * i + 1];
    int aj   = gm_forceatoms[3 * i + 2];

    DeviceFloat4 q4Iatom = gm_q4[ai];
    DeviceFloat4 q4Jatom = gm_q4[aj];

    qq[0] = q4Iatom[0] * q4Jatom[0];
    qq[1] = q4Iatom[1] * q4Jatom[1];

    c6AB[0]  = gm_iparams[type].lj14.c6A;
    c6AB[1]  = gm_iparams[type].lj14.c6B;
    c12AB[0] = gm_iparams[type].lj14.c12A;
    c12AB[1] = gm_iparams[type].lj14.c12B;

    float sigma6[2];
    float velec     = 0.0F;
    float vlj       = 0.0F;
    float finvr     = 0.0F;
    float dvdl_elec = 0.0F;
    float dvdl_lj   = 0.0F;

    if (qq[0] == qq[1] && c6AB[0] == c6AB[1] && c12AB[0] == c12AB[1])
    {
        bFepPair = false;
    }
    else
    {
        bFepPair = true;
    }

    /* Do we need to apply full periodic boundary conditions? */
    DeviceFloat3 dr;
    int          fshift_index = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[ai], gm_xq[aj], dr);

    float r2    = gmxDeviceNorm2(dr);
    float rpm2  = r2 * r2;
    float rp    = rpm2 * r2;
    float rinv  = gmxDeviceRSqrt(r2);
    float rinv2 = rinv * rinv;
    float rinv6 = rinv2 * rinv2 * rinv2;

    if (bFepPair)
    {
        if (useSoftCore)
        {
            if ((c12AB[0] > 0.0F) && (c12AB[1] > 0.0F))
            {
                alphaVdwEff     = 0.0F;
                alphaCoulombEff = 0.0F;
            }
            else
            {
                alphaVdwEff     = alphaVdw;
                alphaCoulombEff = alphaCoulomb;
            }
        }

        for (int k = 0; k < 2; k++)
        {
            scalarForcePerDistanceCoul[k] = 0.0F;
            scalarForcePerDistanceVdw[k]  = 0.0F;
            if constexpr (calcEner)
            {
                vCoul[k] = 0.0F;
                vVdw[k]  = 0.0F;
            }

            if ((qq[k] != 0.0F) || (c6AB[k] != 0.0F) || (c12AB[k] != 0.0F))
            {
                if ((c12AB[0] == 0.0F || c12AB[1] == 0.0F) && (useSoftCore))
                {
                    if (c6AB[k] == 0.0F)
                        sigma6[k] = 0.0F;
                    else
                        sigma6[k] = c12AB[k] / c6AB[k];

                    if (sigma6[k] == 0.0F)
                        sigma6[k] = sigma6WithInvalidSigma;
                    if (sigma6[k] < sigma6Minimum)
                        sigma6[k] = sigma6Minimum;

                    rpinvC = 1.0F / (alphaCoulombEff * softcoreLambdaFactorCoul[k] * sigma6[k] + rp);
                    r2C   = rcbrt(rpinvC);
                    rinvC = rsqrt(r2C);

                    if ((alphaCoulombEff != alphaVdwEff)
                        || (softcoreLambdaFactorVdw[k] != softcoreLambdaFactorCoul[k]))
                    {
                        rpinvV = 1.0F / (alphaVdwEff * softcoreLambdaFactorVdw[k] * sigma6[k] + rp);
                    }
                    else
                    {
                        /* We can avoid one expensive pow and one / operation */
                        rpinvV = rpinvC;
                    }
                }
                else
                {
                    rpinvC = rinv6;
                    rinvC  = rinv;
                    rpinvV = rinv6;
                }

                if (c6AB[k] != 0.0F || c12AB[k] != 0.0F)
                {
                    float vVdw6                  = c6AB[k] * rpinvV;
                    float vVdw12                 = c12AB[k] * rpinvV * rpinvV;
                    scalarForcePerDistanceVdw[k] = 12.0F * vVdw12 - 6.0F * vVdw6;
                    if constexpr (calcEner)
                    {
                        vVdw[k] = vVdw12 - vVdw6;
                    }
                }

                if (qq[k] != 0.0F)
                {
                    scalarForcePerDistanceCoul[k] = scale_factor * qq[k] * rinvC;
                    vCoul[k]                      = scalarForcePerDistanceCoul[k];
                }
                scalarForcePerDistanceCoul[k] *= rpinvC;
                scalarForcePerDistanceVdw[k] *= rpinvV;
            }
        }
        for (int k = 0; k < 2; k++)
        {
            if constexpr (calcEner)
            {
                velec += lambdaFactorCoul[k] * vCoul[k];
                vlj += lambdaFactorVdw[k] * vVdw[k];
                dvdl_elec += vCoul[k] * dLambdaFactor[k];
                dvdl_lj += vVdw[k] * dLambdaFactor[k];
                if (useSoftCore)
                {
                    dvdl_elec += lambdaFactorCoul[k] * alphaCoulombEff * softcoreDlFactorCoul[k]
                                 * scalarForcePerDistanceCoul[k] * sigma6[k];
                    dvdl_lj += lambdaFactorVdw[k] * alphaVdwEff * softcoreDlFactorVdw[k]
                               * scalarForcePerDistanceVdw[k] * sigma6[k];
                }
            }
            finvr += lambdaFactorCoul[k] * scalarForcePerDistanceCoul[k] * rpm2;
            finvr += lambdaFactorVdw[k] * scalarForcePerDistanceVdw[k] * rpm2;
        }
    }
    else
    {
        /* Calculate the Coulomb force * r */
        velec = scale_factor * qq[0] * rinv;
        vlj   = (c12AB[0] * rinv6 - c6AB[0]) * rinv6;

        /* Calculate the LJ force * r and add it to the Coulomb part */
        float fr = (12.0F * c12AB[0] * rinv6 - 6.0F * c6AB[0]) * rinv6 + velec;
        finvr    = fr * rinv2;
    }

    float3 f = finvr * dr;

    /* Add the forces */
    staggeredAtomicAddForce(gm_f, f, ai, localId);
    staggeredAtomicAddForce(gm_f, -f, aj, localId);
    if constexpr (calcVir)
    {
        if (fshift_index != gmx::c_centralShiftIndex)
        {
            atomicFetchAddLocal(sm_fShiftLoc, fshift_index, f);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -f);
        }
    }

    if constexpr (calcEner)
    {
        *vtotVdw_loc += vlj;
        *vtotElec_loc += velec;
        *dvdltotVdw_loc += dvdl_lj;
        *dvdltotElec_loc += dvdl_elec;
    }
}

// Restrict gpu kernels
template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void
restraint_bonds_gpu(const int                                 i,
                    DevicePrivatePtr<float>                   vtot_loc,
                    DevicePrivatePtr<float>                   dvdltot_loc,
                    const DeviceGlobalPtr<const t_iatom>      gm_forceatoms,
                    const DeviceGlobalPtr<const t_iparams>    gm_forceparams,
                    const float                               lambdaRestr,
                    const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                    DeviceGlobalPtr<DeviceFloat3>             gm_f,
                    DeviceLocalPtr<DeviceFloat3>              sm_fShiftLoc,
                    const PbcAiuc&                            pbcAiuc,
                    const int                                 localId)
{
    const int type = gm_forceatoms[3 * i];
    const int ai   = gm_forceatoms[3 * i + 1];
    const int aj   = gm_forceatoms[3 * i + 2];

    float L1 = 1.0F - lambdaRestr;

    /* dx = xi - xj, corrected for periodic boundary conditions. */
    DeviceFloat3 dx;
    int          ki = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[ai], gm_xq[aj], dx);

    float dr2 = gmxDeviceNorm2(dx);
    float dr  = gmxDeviceSqrt(dr2);

    float fbond, vbond, dvdlLambda;
    float drh, drh2;

    float low = L1 * gm_forceparams[type].restraint.lowA
                + lambdaRestr * gm_forceparams[type].restraint.lowB;
    float dlow = -gm_forceparams[type].restraint.lowA + gm_forceparams[type].restraint.lowB;
    float up1  = L1 * gm_forceparams[type].restraint.up1A
                + lambdaRestr * gm_forceparams[type].restraint.up1B;
    float dup1 = -gm_forceparams[type].restraint.up1A + gm_forceparams[type].restraint.up1B;
    float up2  = L1 * gm_forceparams[type].restraint.up2A
                + lambdaRestr * gm_forceparams[type].restraint.up2B;
    float dup2 = -gm_forceparams[type].restraint.up2A + gm_forceparams[type].restraint.up2B;
    float k = L1 * gm_forceparams[type].restraint.kA + lambdaRestr * gm_forceparams[type].restraint.kB;
    float dk = -gm_forceparams[type].restraint.kA + gm_forceparams[type].restraint.kB;

    if (dr < low)
    {
        drh        = dr - low;
        drh2       = drh * drh;
        vbond      = 0.5F * k * drh2;
        fbond      = -k * drh;
        dvdlLambda = 0.5F * dk * drh2 - k * dlow * drh;
    }
    else if (dr <= up1)
    {
        vbond = 0.0F;
        fbond = 0.0F;
    }
    else if (dr <= up2)
    {
        drh        = dr - up1;
        drh2       = drh * drh;
        vbond      = 0.5F * k * drh2;
        fbond      = -k * drh;
        dvdlLambda = 0.5F * dk * drh2 - k * dup1 * drh;
    }
    else
    {
        drh        = dr - up2;
        vbond      = k * (up2 - up1) * (0.5F * (up2 - up1) + drh);
        fbond      = -k * (up2 - up1);
        dvdlLambda = dk * (up2 - up1) * (0.5F * (up2 - up1) + drh)
                     + k * (dup2 - dup1) * (up2 - up1 + drh) - k * (up2 - up1) * dup2;
    }

    if constexpr (calcEner)
    {
        *vtot_loc += vbond;
        *dvdltot_loc += dvdlLambda;
    }

    if (dr2 != 0.0F)
    {
        fbond *= gmxDeviceRSqrt(dr2);

        DeviceFloat3 fij = fbond * dx;
        staggeredAtomicAddForce(gm_f, fij, ai, localId);
        staggeredAtomicAddForce(gm_f, -fij, aj, localId);
        if constexpr (calcVir)
        {
            if (ki != gmx::c_centralShiftIndex)
            {
                atomicFetchAddLocal(sm_fShiftLoc, ki, fij);
                atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -fij);
            }
        }
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void angleres_gpu(const int               i,
                                                          DevicePrivatePtr<float> vtot_loc,
                                                          DevicePrivatePtr<float> dvdltot_loc,
                                                          const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                          const DeviceGlobalPtr<const t_iparams> gm_forceparams,
                                                          const float lambdaRestr,
                                                          const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                          DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                          DeviceLocalPtr<DeviceFloat3> sm_fShiftLoc,
                                                          const PbcAiuc&               pbcAiuc,
                                                          const int                    localId)
{
    int type = gm_forceatoms[5 * i];
    int ai   = gm_forceatoms[5 * i + 1];
    int aj   = gm_forceatoms[5 * i + 2];
    int ak   = gm_forceatoms[5 * i + 3];
    int al   = gm_forceatoms[5 * i + 4];

    DeviceFloat3 r_ij;
    DeviceFloat3 r_kl;

    int t1 = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[aj], gm_xq[ai], r_ij);
    int t2 = pbcDxAiucGpu<calcVir>(pbcAiuc, gm_xq[al], gm_xq[ak], r_kl);

    float cos_phi = gmxDeviceCosAngle(r_ij, r_kl);
    float phi     = acosf(cos_phi);
    float vid, dVdphi;
    float st, sth, nrij2, nrkl2, c, cij, ckl;

    float dvdlLambda = dopdihs_min_fep_gpu(gm_forceparams[type].pdihs.cpA,
                                           gm_forceparams[type].pdihs.cpB,
                                           gm_forceparams[type].pdihs.phiA,
                                           gm_forceparams[type].pdihs.phiB,
                                           gm_forceparams[type].pdihs.mult,
                                           phi,
                                           lambdaRestr,
                                           &vid,
                                           &dVdphi);

    if constexpr (calcEner)
    {
        *vtot_loc += vid;
        *dvdltot_loc += dvdlLambda;
    }

    float cos_phi2 = cos_phi * cos_phi;
    if (cos_phi2 < 1.0F)
    {
        float st    = -dVdphi * gmxDeviceRSqrt(1.0F - cos_phi2);
        float sth   = st * cos_phi;
        float nrij2 = gmxDeviceNorm2(r_ij);
        float nrkl2 = gmxDeviceNorm2(r_kl);

        float nrij_1 = gmxDeviceRSqrt(nrij2);
        float nrkl_1 = gmxDeviceRSqrt(nrkl2);

        float c   = st * nrij_1 * nrkl_1;
        float cij = sth * nrij_1 * nrij_1;
        float ckl = sth * nrkl_1 * nrkl_1;

        float3 f_i = c * r_kl - cij * r_ij;
        float3 f_k = c * r_ij - ckl * r_kl;

        staggeredAtomicAddForce(gm_f, f_i, ai, localId);
        staggeredAtomicAddForce(gm_f, -f_i, aj, localId);
        staggeredAtomicAddForce(gm_f, f_k, ak, localId);
        staggeredAtomicAddForce(gm_f, -f_k, al, localId);

        if constexpr (calcVir)
        {
            atomicFetchAddLocal(sm_fShiftLoc, t1, f_i);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -f_i);
            atomicFetchAddLocal(sm_fShiftLoc, t2, f_k);
            atomicFetchAddLocal(sm_fShiftLoc, gmx::c_centralShiftIndex, -f_k);
        }
    }
}

template<bool calcVir, bool calcEner>
GMX_DEVICE_FUNC_ATTRIBUTE static inline void dihres_gpu(const int               i,
                                                        DevicePrivatePtr<float> vtot_loc,
                                                        DevicePrivatePtr<float> dvdltot_loc,
                                                        const DeviceGlobalPtr<const t_iatom> gm_forceatoms,
                                                        const DeviceGlobalPtr<const t_iparams> gm_forceparams,
                                                        const float lambdaRestr,
                                                        const DeviceGlobalPtr<const DeviceFloat4> gm_xq,
                                                        DeviceGlobalPtr<DeviceFloat3> gm_f,
                                                        DeviceLocalPtr<DeviceFloat3>  sm_fShiftLoc,
                                                        const PbcAiuc&                pbcAiuc,
                                                        const int                     localId)
{
    int type = gm_forceatoms[5 * i];
    int ai   = gm_forceatoms[5 * i + 1];
    int aj   = gm_forceatoms[5 * i + 2];
    int ak   = gm_forceatoms[5 * i + 3];
    int al   = gm_forceatoms[5 * i + 4];

    float        L1 = 1.0F - lambdaRestr;
    DeviceFloat3 r_ij;
    DeviceFloat3 r_kj;
    DeviceFloat3 r_kl;
    DeviceFloat3 m;
    DeviceFloat3 n;
    int          t1;
    int          t2;
    int          t3;

    float phi0A = gm_forceparams[type].dihres.phiA * c_deg2RadF;
    float dphiA = gm_forceparams[type].dihres.dphiA * c_deg2RadF;
    float kfacA = gm_forceparams[type].dihres.kfacA;

    float phi0B = gm_forceparams[type].dihres.phiB * c_deg2RadF;
    float dphiB = gm_forceparams[type].dihres.dphiB * c_deg2RadF;
    float kfacB = gm_forceparams[type].dihres.kfacB;

    float phi0 = L1 * phi0A + lambdaRestr * phi0B;
    float dphi = L1 * dphiA + lambdaRestr * dphiB;
    float kfac = L1 * kfacA + lambdaRestr * kfacB;

    float phi = dih_angle_gpu<calcVir>(
            gm_xq[ai], gm_xq[aj], gm_xq[ak], gm_xq[al], pbcAiuc, &r_ij, &r_kj, &r_kl, &m, &n, &t1, &t2, &t3);

    float dp = wrapAngle(phi - phi0);

    float dvdlLambda = 0.0F;
    float ddp;

    if (dp > dphi)
    {
        ddp = dp - dphi;
    }
    else if (dp < -dphi)
    {
        ddp = dp + dphi;
    }
    else
    {
        ddp = 0.0F;
    }


    float ddp2  = ddp * ddp;
    float vpd   = 0.5F * kfac * ddp2;
    float ddphi = kfac * ddp;

    dvdlLambda += 0.5F * (kfacB - kfacA) * ddp2;
    /* lambda dependence from changing restraint distances */
    if (ddp > 0.0F)
    {
        dvdlLambda -= kfac * ddp * ((dphiB - dphiA) + (phi0B - phi0A));
    }
    else if (ddp < 0.0F)
    {
        dvdlLambda += kfac * ddp * ((dphiB - dphiA) - (phi0B - phi0A));
    }

    if constexpr (calcEner)
    {
        *vtot_loc += vpd;
        *dvdltot_loc += dvdlLambda;
    }

    do_dih_fup_gpu<calcVir>(
            ai, aj, ak, al, ddphi, r_ij, r_kj, r_kl, m, n, gm_f, sm_fShiftLoc, pbcAiuc, gm_xq, t1, t2, localId);
}

} // namespace gmx

#endif

#endif
