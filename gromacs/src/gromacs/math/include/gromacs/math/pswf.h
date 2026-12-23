/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
 *
 * Declarations for PSWF (prolate spheroidal wave function) evaluation
 * used by the ESP (Ewald Summation with Prolates) electrostatics.
 * Derived from the reference GROMACS-ESP implementation
 * (https://github.com/lu1and10/Ewald-Splitting-with-Prolates, esp_dev
 * branch) by Jiuyang Liang, Libin Lu, Alex Barnett, Leslie Greengard
 * and Shidong Jiang (Flatiron Institute, Simons Foundation),
 * licensed under LGPL-2.1-or-later, with modifications.
 *
 * GROMACS is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published
 * by the Free Software Foundation; either version 2.1 of the License, or
 * (at your option) any later version.
 */

/*! \internal \file
 * \brief
 * Declarations for PSWF (prolate spheroidal wave function) evaluation used by
 * ESP electrostatics.
 *
 * \author Yiqi Chen <yiqi.echo.chen@gmail.com>
 * \ingroup module_math
 */

#ifndef GMX_MATH_PSWF_H
#define GMX_MATH_PSWF_H

#include "gromacs/utility/alignedallocator.h"
#include "gromacs/utility/real.h"

#include <iostream>
#include <unordered_map>
#include <vector>

#define Long int64_t
#define MAX_CHEB_ORDER 30
#define MAX_MONO_ORDER 20

template<typename T>
using AlignedVector = std::vector<T, gmx::AlignedAllocator<T>>;

// blas, lapack math functions used
extern "C" {
void dgesvd_(char* jobu, char* jobvt, int* m, int* n, double* a, int* lda, double* s, double* u,
             int* ldu, double* vt, int* ldvt, double* work, int* lwork, int* info);
void dgesdd_(char* jobz, int* m, int* n, double* a, int* lda, double* s, double* u,
             int* ldu, double* vt, int* ldvt, double* work, int* lwork, int* iwork, int* info);
void dgemm_(char* TransA, char* TransB, int* M, int* N, int* K, double* alpha, double* A, int* lda,
            double* B, int* ldb, double* beta, double* C, int* ldc);
}

// legendre function
void gaussian_quadrature(int n, double* nodes, double* weights);

// chebyshev functions
void cheb_nodes_1d(int order, AlignedVector<double>& nodes, double a = 0, double b = 1);
void cheb_interp_1d(int order, AlignedVector<double>& fn_v, AlignedVector<double>& coeff);
// , double a = 0, double b = 1);

void cheb2mono(int order, int dof, AlignedVector<double>& cheb_coeff, AlignedVector<double>& mono_coeff,
               double a = 0, double b = 1);
double mono_eval(int order, const double* mono_coeff, double x);
//double cheb_eval(int order, const AlignedVector<double>& cheb_coeff, double x, double a = 0, double b = 1);
double cheb_eval(int order, const double* cheb_coeff, double x, double a = 0, double b = 1);

// prolate functions
double get_prolate_c(double tol);
void prolc180_der3(double eps, double& der3);
// prolate0 functor
struct Prolate0Fun;

double prolate0_eval_derivative(double c, double x);
/*
evaluate prolate0c at x, i.e., \psi_0^c(x)
*/
double prolate0_eval(double c, double x);

/*
evaluate prolate0c function integral of \int_0^r \psi_0^c(x) dx
*/
double prolate0_int_eval(double c, double r);

// approximation functions
// 1. spread window and derivative real space, tol, P, tol_coeff, domain [0.0, 1.0]
void spread_window_real_space_der_mono(int P, double tol, double tol_coeff, AlignedVector<real>& coeffs, double& c);
void spread_window_real_space_der_cheb(int P, double tol, double tol_coeff, AlignedVector<double>& coeffs, double& c);
void spread_window_real_space_mono(int P, double tol, double tol_coeff, AlignedVector<real>& coeffs, double& c);
void spread_window_real_space_cheb(int P, double tol, double tol_coeff, AlignedVector<double>& coeffs, double& c);
void spread_window_real_space(int P, double tol, double tol_coeff, AlignedVector<double>& coeffs, double& c);
// 2. spread window fourier space, tol, tol_coeff, domain [0.0, 1.0]
void spread_window_fourier_space(double tol, double tol_coeff, AlignedVector<real>& coeffs);
// 3. long range energy, tol, tol_coeff, domain [0.0, 1.0]
void long_range_real_energy_cheb(double tol, double tol_coeff, AlignedVector<real>& coeffs, double& c, double& c0);
void long_range_real_energy_mono(double tol, double tol_coeff, AlignedVector<real>& coeffs, double& c, double& c0);
void long_range_real_energy(double tol, double tol_coeff, AlignedVector<double>& coeffs, double& c, double& c0);
// 4. long range force, tol, tol_coeff, domain [0.0, 1.0]
void long_range_real_force_cheb(double tol, double tol_coeff, AlignedVector<real>& coeffs);
void long_range_real_force_mono(double tol, double tol_coeff, AlignedVector<real>& coeffs);
void long_range_real_force(double tol, double tol_coeff, AlignedVector<double>& coeffs);
// 5. splitting function fourier space, tol, tol_coeff, domain [0.0, 1.0]
void splitting_function_fourier_space_cheb(double tol, double tol_coeff, AlignedVector<real>& coeffs, double& lambda);
void splitting_function_fourier_space_der_cheb(double tol, double tol_coeff, AlignedVector<real>& coeffs, double& lambda);
void splitting_function_fourier_space(double tol, double tol_coeff, AlignedVector<double>& coeffs, double& lambda);
// 6. splitting function real space, tol, tol_coeff, domain [0.0, 1.0]
void splitting_function_cheb(double tol, double tol_coeff, AlignedVector<real>& coeffs, double& c, double& c0, double& psi0);
void splitting_function(double tol, double tol_coeff, AlignedVector<double>& coeffs, double& c, double& c0, double& psi0);

double spread_window_ref(double c, int P, int i, double x);
double spread_window_der_ref(double c, int P, int i, double x);
double spread_window_fourier_ref(double c, double x);
double splitting_function_fourier_space_ref(double c, double c0, double lambda, double x);
double splitting_function_fourier_space_der_ref(double c, double c0, double lambda, double x);
double splitting_function_real_space_ref(double c, double c0, double x);

/*! \brief Derivatives of the ESP real-space pair potential at the cut-off.
 *
 * The ESP real-space pair potential is (1-S(r/rc))/r with S(x) the normalized
 * PSWF splitting function integral. Returns the derivative values scaled by
 * the cut-off: md1 = -V'(rc)*rc^2 and d2 = V''(rc)*rc^3, for the bandwidth
 * parameter c selected by \p rtol (the Ewald rtol). Used by the Verlet buffer
 * size estimate, where the erfc-based PME estimate would overestimate the
 * buffer because the ESP potential decays faster at the cut-off.
 */
void esp_real_space_cutoff_derivatives(double rtol, double& md1, double& d2);

//! Segment polynomial degree used by the piecewise ESP approximations on the GPU
constexpr int c_pswfPiecewiseSegmentDegree = 4;

/*! \brief Tightening factor for the piecewise GPU ESP fit tolerances.
 *
 * The piecewise fits are evaluated in single precision on the GPU; fitting them
 * only to ewald_rtol makes the approximation layer, not the requested Ewald
 * tolerance, the accuracy floor of the GPU path (measured around 1-3e-5
 * relative RMS force error, system dependent). Fitting a factor 10 tighter
 * pushes that floor to around 1e-5. The CPU path uses the full monomial fits
 * and is unaffected. */
constexpr double c_espGpuPiecewiseFitTolFactor = 0.1;

// 7. piecewise (segmented) monomial approximations, used by the GPU ESP kernels.
// A high-degree monomial over the whole [0,1] domain is both expensive to evaluate
// and ill-conditioned in single precision. Instead, [0,1] is split into uniform
// segments and each segment is fitted with a low-degree polynomial in the local
// segment coordinate. All output coefficient arrays are laid out
// [polynomial][segment][segDegree + 1] (for the long-range functions there is a
// single polynomial), with coefficients in descending powers of the local
// coordinate, suitable for Horner evaluation.
/*! \brief Piecewise approximation of the ESP spread window and its derivative.
 *
 * Fits spread_window_ref() / spread_window_der_ref() for each of the P grid-point
 * offsets, in the same coefficient order as spread_window_real_space_mono().
 * All polynomials share the returned number of segments per dimension of the domain.
 *
 * \returns the number of segments per polynomial
 */
int spread_window_real_space_piecewise(int P, double c, double tol, int segDegree,
                                       AlignedVector<real>& thetaCoeffs,
                                       AlignedVector<real>& dthetaCoeffs);
/*! \brief Piecewise approximation of the ESP long-range force and energy corrections.
 *
 * Fits the same target functions as long_range_real_force_mono() and
 * long_range_real_energy_mono(), with a common number of segments.
 *
 * \returns the number of segments
 */
int long_range_real_piecewise(double c, double c0, double tol, int segDegree,
                              AlignedVector<real>& forceCoeffs, AlignedVector<real>& energyCoeffs);
#endif  // GMX_MATH_PSWF_H